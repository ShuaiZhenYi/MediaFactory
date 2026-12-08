"""多任务并发队列调度引擎。

模仿格式工厂核心批处理模式：
- 支持图片任务（多核/OpenCL 高并发池）与视频任务（NVENC/QSV 独立并发池）互不阻塞
- 实时进度、耗时、吞吐速度、硬件引擎状态推送
- 支持单个/全部开始、停止取消、移除已完成/失败任务、重试
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

from .enhance_ops import EnhanceParams, process_image_enhance, process_video_enhance
from .hardware import HardwareSettings, detect_hardware
from .image_ops import ImageProcessOptions, process_image_file
from .media_info import MediaInfo, probe_media
from .tracker_crop import TrackCropParams, crop_single_image_subject, process_video_track_crop
from .video_ops import VideoProcessOptions, process_video_file


@dataclass
class MediaTask:
    task_id: str
    input_path: str
    output_path: str
    media_type: str  # "image" | "video"
    operation_label: str
    config_summary: str
    options: Union[ImageProcessOptions, VideoProcessOptions, TrackCropParams, EnhanceParams]
    media_info: Optional[MediaInfo] = None
    status: str = "等待中"  # 等待中 / 处理中 / 已完成 / 失败 / 已取消
    progress: float = 0.0
    status_detail: str = "就绪"
    engine_used: str = ""
    elapsed_sec: float = 0.0
    error_message: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)


TaskUpdateCallback = Callable[[MediaTask], None]
QueueDoneCallback = Callable[[int, int], None]


def build_unique_output_path(
    input_path: str,
    output_dir: str,
    target_ext: str,
    suffix: str = "",
) -> str:
    """生成不覆盖已有文件的安全输出路径。"""
    p = Path(input_path)
    out_folder = Path(output_dir) if output_dir else p.parent / "MediaFactory_Output"
    out_folder.mkdir(parents=True, exist_ok=True)

    ext = target_ext if target_ext.startswith(".") else f".{target_ext}"
    stem = f"{p.stem}{suffix}"
    candidate = out_folder / f"{stem}{ext}"
    idx = 1
    while candidate.exists() or candidate.resolve() == p.resolve():
        candidate = out_folder / f"{stem}_{idx}{ext}"
        idx += 1
    return str(candidate)


class TaskManager:
    """双线程池任务调度器（图片池 + 视频池），兼顾 CPU 多核吞吐与 GPU NVENC 并发上限。"""

    def __init__(self, hw_settings: Optional[HardwareSettings] = None) -> None:
        caps = detect_hardware()
        self.hw_settings = hw_settings or HardwareSettings(
            preferred_backend="auto",
            use_opencl=caps.opencl_available,
            image_workers=caps.recommended_image_workers,
            video_workers=caps.recommended_video_workers,
        )
        self._tasks: List[MediaTask] = []
        self._task_map: Dict[str, MediaTask] = {}
        self._lock = threading.Lock()
        self._running = False
        self._futures: List[Future] = []
        self._img_pool: Optional[ThreadPoolExecutor] = None
        self._vid_pool: Optional[ThreadPoolExecutor] = None
        self.on_task_updated: Optional[TaskUpdateCallback] = None
        self.on_all_finished: Optional[QueueDoneCallback] = None

    @property
    def tasks(self) -> List[MediaTask]:
        with self._lock:
            return list(self._tasks)

    @property
    def is_running(self) -> bool:
        return self._running

    def add_task(
        self,
        input_path: str,
        output_dir: str,
        operation_label: str,
        config_summary: str,
        options: Union[ImageProcessOptions, VideoProcessOptions, TrackCropParams, EnhanceParams],
        file_suffix: str = "",
        media_info: Optional[MediaInfo] = None,
    ) -> MediaTask:
        info = media_info or probe_media(input_path)
        if isinstance(options, ImageProcessOptions):
            mtype = "image"
        elif isinstance(options, VideoProcessOptions):
            mtype = "video"
        else:
            mtype = "image" if info.media_type == "image" else "video"
        out_ext = options.output_format
        output_path = build_unique_output_path(input_path, output_dir, out_ext, suffix=file_suffix)

        task = MediaTask(
            task_id=uuid.uuid4().hex[:10],
            input_path=input_path,
            output_path=output_path,
            media_type=mtype,
            operation_label=operation_label,
            config_summary=config_summary,
            options=options,
            media_info=info,
        )
        with self._lock:
            self._tasks.append(task)
            self._task_map[task.task_id] = task
        self._notify(task)
        return task

    def remove_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._task_map.get(task_id)
            if not task or task.status == "处理中":
                return False
            self._tasks = [t for t in self._tasks if t.task_id != task_id]
            self._task_map.pop(task_id, None)
            return True

    def clear_finished_or_all(self, only_finished: bool = False) -> None:
        with self._lock:
            kept: List[MediaTask] = []
            for t in self._tasks:
                if t.status == "处理中":
                    kept.append(t)
                elif only_finished and t.status not in ("已完成", "已取消"):
                    kept.append(t)
            self._tasks = kept
            self._task_map = {t.task_id: t for t in kept}

    def start_pending_tasks(self) -> int:
        """启动队列中所有处于「等待中 / 失败 / 已取消」状态的任务。"""
        with self._lock:
            pending = [t for t in self._tasks if t.status in ("等待中", "失败", "已取消")]
            if not pending:
                return 0
            self._running = True

        self._img_pool = ThreadPoolExecutor(
            max_workers=max(1, self.hw_settings.image_workers),
            thread_name_prefix="mf-img",
        )
        self._vid_pool = ThreadPoolExecutor(
            max_workers=max(1, self.hw_settings.video_workers),
            thread_name_prefix="mf-vid",
        )
        self._futures = []

        for task in pending:
            task.cancel_event.clear()
            task.status = "等待中"
            task.progress = 0.0
            task.error_message = ""
            task.status_detail = "排队等待硬件资源..."
            self._notify(task)
            pool = self._img_pool if task.media_type == "image" else self._vid_pool
            fut = pool.submit(self._run_single_task, task)
            self._futures.append(fut)

        threading.Thread(target=self._watch_completion, args=(list(self._futures), list(pending)), daemon=True).start()
        return len(pending)

    def stop_all(self) -> None:
        with self._lock:
            for t in self._tasks:
                if t.status in ("等待中", "处理中"):
                    t.cancel_event.set()
                    if t.status == "等待中":
                        t.status = "已取消"
                        t.status_detail = "已取消"
                        self._notify(t)

    def _run_single_task(self, task: MediaTask) -> None:
        if task.cancel_event.is_set():
            task.status = "已取消"
            task.status_detail = "已取消"
            self._notify(task)
            return

        task.status = "处理中"
        task.progress = 1.0
        task.status_detail = "初始化处理引擎..."
        self._notify(task)

        t0 = time.perf_counter()

        def _on_progress(pct: float, detail: str) -> None:
            task.progress = pct
            task.status_detail = detail
            self._notify(task)

        try:
            if isinstance(task.options, ImageProcessOptions):
                engine = process_image_file(
                    task.input_path,
                    task.output_path,
                    task.options,
                    self.hw_settings,
                    progress_cb=_on_progress,
                    cancel_event=task.cancel_event,
                )
            elif isinstance(task.options, TrackCropParams):
                if task.media_type == "image":
                    engine = crop_single_image_subject(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=task.cancel_event,
                    )
                else:
                    engine = process_video_track_crop(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=task.cancel_event,
                    )
            elif isinstance(task.options, EnhanceParams):
                if task.media_type == "image":
                    engine = process_image_enhance(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=task.cancel_event,
                    )
                else:
                    engine = process_video_enhance(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=task.cancel_event,
                    )
            else:
                engine = process_video_file(
                    task.input_path,
                    task.output_path,
                    task.options,
                    self.hw_settings,
                    progress_cb=_on_progress,
                    cancel_event=task.cancel_event,
                )
            task.elapsed_sec = time.perf_counter() - t0
            task.engine_used = engine
            task.progress = 100.0
            task.status = "已完成"
            self._notify(task)
        except InterruptedError:
            task.elapsed_sec = time.perf_counter() - t0
            task.status = "已取消"
            task.status_detail = "用户已中止"
            self._notify(task)
        except Exception as exc:
            task.elapsed_sec = time.perf_counter() - t0
            task.status = "失败"
            task.error_message = str(exc)
            task.status_detail = f"错误: {str(exc).splitlines()[0][:65]}"
            self._notify(task)

    def _watch_completion(self, futures: List[Future], batch: List[MediaTask]) -> None:
        for fut in futures:
            try:
                fut.result()
            except Exception:
                pass
        self._running = False
        if self._img_pool:
            self._img_pool.shutdown(wait=False)
            self._img_pool = None
        if self._vid_pool:
            self._vid_pool.shutdown(wait=False)
            self._vid_pool = None

        ok_cnt = sum(1 for t in batch if t.status == "已完成")
        fail_cnt = sum(1 for t in batch if t.status == "失败")
        if self.on_all_finished:
            self.on_all_finished(ok_cnt, fail_cnt)

    def _notify(self, task: MediaTask) -> None:
        if self.on_task_updated:
            try:
                self.on_task_updated(task)
            except Exception:
                pass
