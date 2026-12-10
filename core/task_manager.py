"""多任务并发队列调度引擎。

核心特性：
- 图片池与视频池独立并发，互不阻塞
- 每个启动批次持有独立的线程池与完成监听，彻底消除运行中重入覆盖与误关新批次线程池
- 入队时在锁内独占预留输出路径，彻底消除不同目录同名素材覆盖成品
- 移除/清空等待任务时同步取消已提交 Future，避免已删除任务仍写出文件
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Collection, Dict, List, Optional, Set, Union

from .atomic_io import (
    claim_unique_output_path,
    normalize_path_key,
    release_output_path,
    reserve_output_path,
)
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
    submitted: bool = field(default=False, repr=False)
    generation: int = field(default=0, repr=False)


@dataclass
class _ExecutionBatch:
    batch_id: str
    img_pool: ThreadPoolExecutor
    vid_pool: ThreadPoolExecutor
    futures: List[Future] = field(default_factory=list)
    tasks: List[MediaTask] = field(default_factory=list)


TaskUpdateCallback = Callable[[MediaTask], None]
QueueDoneCallback = Callable[[int, int], None]


def build_unique_output_path(
    input_path: str,
    output_dir: str,
    target_ext: str,
    suffix: str = "",
    reserved_paths: Optional[Collection[str]] = None,
) -> str:
    """生成不覆盖已有文件、也不与进程内其它排队/任务链路径冲突的独占安全输出路径并占坑。"""
    return claim_unique_output_path(
        input_path=input_path,
        output_dir=output_dir,
        target_ext=target_ext,
        suffix=suffix,
        reserved_paths=reserved_paths,
    )


class TaskManager:
    """双线程池任务调度器（图片池 + 视频池），支持批次隔离、安全取消与路径独占预留。"""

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
        self._task_futures: Dict[str, Future] = {}
        self._active_batches: Dict[str, _ExecutionBatch] = {}
        self._probe_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mf-probe")
        self._lock = threading.Lock()
        self._running = False
        self.on_task_updated: Optional[TaskUpdateCallback] = None
        self.on_all_finished: Optional[QueueDoneCallback] = None

    @property
    def tasks(self) -> List[MediaTask]:
        with self._lock:
            return list(self._tasks)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._active_batches) or self._running

    def add_task(
        self,
        input_path: str,
        output_dir: str,
        operation_label: str,
        config_summary: str,
        options: Union[ImageProcessOptions, VideoProcessOptions, TrackCropParams, EnhanceParams],
        file_suffix: str = "",
        media_info: Optional[MediaInfo] = None,
        lazy_probe: bool = False,
    ) -> MediaTask:
        if media_info is not None:
            info = media_info
        elif lazy_probe:
            from .media_info import classify_media

            p = Path(input_path)
            sz = p.stat().st_size if p.exists() else 0
            info = MediaInfo(path=str(p), media_type=classify_media(input_path), file_size_bytes=sz)
        else:
            info = probe_media(input_path)
        if isinstance(options, ImageProcessOptions):
            mtype = "image"
        elif isinstance(options, VideoProcessOptions):
            mtype = "video"
        else:
            mtype = "image" if info.media_type == "image" else "video"
        out_ext = options.output_format

        with self._lock:
            reserved = {normalize_path_key(t.output_path) for t in self._tasks}
            output_path = build_unique_output_path(
                input_path,
                output_dir,
                out_ext,
                suffix=file_suffix,
                reserved_paths=reserved,
            )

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
            self._tasks.append(task)
            self._task_map[task.task_id] = task
        self._notify(task)
        if lazy_probe and media_info is None:
            def _bg_probe(t: MediaTask = task) -> None:
                try:
                    t.media_info = probe_media(t.input_path)
                    self._notify(t)
                except Exception:
                    pass

            self._probe_pool.submit(_bg_probe)
        return task

    def _cancel_task_if_pending_locked(self, task: MediaTask) -> bool:
        """在锁内尝试取消未运行任务；若任务正在执行返回 False。"""
        if task.status == "处理中":
            return False
        fut = self._task_futures.get(task.task_id)
        task.cancel_event.set()
        if fut is not None and not fut.done():
            # 若 Future 已开始运行且尚未进入处理中状态，也允许通过 cancel_event 拦住，
            # 但已在运行的线程不可立即删除；仅当成功取消或未在跑时允许移除。
            cancelled = fut.cancel()
            if not cancelled and task.status == "处理中":
                return False
        task.submitted = False
        self._task_futures.pop(task.task_id, None)
        return True

    def remove_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._task_map.get(task_id)
            if not task or not self._cancel_task_if_pending_locked(task):
                return False
            self._tasks = [t for t in self._tasks if t.task_id != task_id]
            self._task_map.pop(task_id, None)
            release_output_path(task.output_path)
            return True

    def clear_finished_or_all(self, only_finished: bool = False) -> None:
        with self._lock:
            kept: List[MediaTask] = []
            for t in self._tasks:
                if t.status == "处理中":
                    kept.append(t)
                elif only_finished and t.status not in ("已完成", "已取消"):
                    kept.append(t)
                else:
                    if not self._cancel_task_if_pending_locked(t):
                        kept.append(t)
                    else:
                        release_output_path(t.output_path)
            self._tasks = kept
            self._task_map = {t.task_id: t for t in kept}

    def start_pending_tasks(self) -> int:
        """启动队列中所有尚未提交的「等待中 / 失败 / 已取消」任务（批次独立，彻底防止重入覆盖）。"""
        to_notify: List[MediaTask] = []
        with self._lock:
            pending = [
                t
                for t in self._tasks
                if t.status in ("等待中", "失败", "已取消") and not t.submitted
            ]
            if not pending:
                return 0

            batch_id = uuid.uuid4().hex[:8]
            img_pool = ThreadPoolExecutor(
                max_workers=max(1, self.hw_settings.image_workers),
                thread_name_prefix=f"mf-img-{batch_id}",
            )
            vid_pool = ThreadPoolExecutor(
                max_workers=max(1, self.hw_settings.video_workers),
                thread_name_prefix=f"mf-vid-{batch_id}",
            )
            batch = _ExecutionBatch(
                batch_id=batch_id,
                img_pool=img_pool,
                vid_pool=vid_pool,
                tasks=list(pending),
            )
            self._active_batches[batch_id] = batch
            self._running = True

            for task in pending:
                task.generation += 1
                gen = task.generation
                run_cancel = threading.Event()
                task.cancel_event = run_cancel
                task.submitted = True
                task.status = "等待中"
                task.progress = 0.0
                task.error_message = ""
                task.status_detail = "排队等待硬件资源..."
                pool = img_pool if task.media_type == "image" else vid_pool
                fut = pool.submit(self._run_single_task, task, gen, run_cancel)
                batch.futures.append(fut)
                self._task_futures[task.task_id] = fut
                to_notify.append(task)

        for task in to_notify:
            self._notify(task)

        threading.Thread(target=self._watch_completion, args=(batch,), daemon=True).start()
        return len(pending)

    def stop_all(self) -> None:
        to_notify: List[MediaTask] = []
        with self._lock:
            for t in self._tasks:
                if t.status in ("等待中", "处理中") or t.submitted:
                    t.cancel_event.set()
                    fut = self._task_futures.get(t.task_id)
                    if fut is not None and not fut.done() and fut.cancel():
                        t.submitted = False
                        self._task_futures.pop(t.task_id, None)
                        if t.status in ("等待中", "处理中"):
                            t.status = "已取消"
                            t.status_detail = "已取消"
                            to_notify.append(t)
                    elif fut is None and t.status == "等待中":
                        t.status = "已取消"
                        t.status_detail = "已取消"
                        t.submitted = False
                        to_notify.append(t)
        for t in to_notify:
            self._notify(t)

    def _run_single_task(
        self,
        task: MediaTask,
        gen: int,
        run_cancel: threading.Event,
    ) -> None:
        notify_early: Optional[MediaTask] = None
        with self._lock:
            if task.generation != gen or task.task_id not in self._task_map or run_cancel.is_set():
                if task.generation == gen:
                    task.submitted = False
                    self._task_futures.pop(task.task_id, None)
                    if task.task_id in self._task_map:
                        task.status = "已取消"
                        task.status_detail = "已取消"
                        notify_early = task
                return_early = True
            else:
                task.status = "处理中"
                task.progress = 1.0
                task.status_detail = "初始化处理引擎..."
                return_early = False
        if return_early:
            if notify_early is not None:
                self._notify(notify_early)
            return
        self._notify(task)

        t0 = time.perf_counter()

        def _on_progress(pct: float, detail: str) -> None:
            if task.generation != gen:
                return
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
                    cancel_event=run_cancel,
                )
            elif isinstance(task.options, TrackCropParams):
                if task.media_type == "image":
                    engine = crop_single_image_subject(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=run_cancel,
                    )
                else:
                    engine = process_video_track_crop(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=run_cancel,
                    )
            elif isinstance(task.options, EnhanceParams):
                if task.media_type == "image":
                    engine = process_image_enhance(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=run_cancel,
                    )
                else:
                    engine = process_video_enhance(
                        task.input_path,
                        task.output_path,
                        task.options,
                        self.hw_settings,
                        progress_cb=_on_progress,
                        cancel_event=run_cancel,
                    )
            else:
                engine = process_video_file(
                    task.input_path,
                    task.output_path,
                    task.options,
                    self.hw_settings,
                    progress_cb=_on_progress,
                    cancel_event=run_cancel,
                )
            should_notify = False
            with self._lock:
                if task.generation == gen:
                    task.elapsed_sec = time.perf_counter() - t0
                    task.engine_used = engine
                    task.progress = 100.0
                    task.status = "已完成"
                    task.submitted = False
                    self._task_futures.pop(task.task_id, None)
                    should_notify = True
            if should_notify:
                release_output_path(task.output_path)
                self._notify(task)
        except InterruptedError:
            should_notify = False
            with self._lock:
                if task.generation == gen:
                    task.elapsed_sec = time.perf_counter() - t0
                    task.status = "已取消"
                    task.status_detail = "用户已中止"
                    task.submitted = False
                    self._task_futures.pop(task.task_id, None)
                    should_notify = True
            if should_notify:
                self._notify(task)
        except Exception as exc:
            should_notify = False
            with self._lock:
                if task.generation == gen:
                    task.elapsed_sec = time.perf_counter() - t0
                    task.status = "失败"
                    task.error_message = str(exc)
                    task.status_detail = f"错误: {str(exc).splitlines()[0][:65]}"
                    task.submitted = False
                    self._task_futures.pop(task.task_id, None)
                    should_notify = True
            if should_notify:
                self._notify(task)

    def _watch_completion(self, batch: _ExecutionBatch) -> None:
        for fut in batch.futures:
            try:
                fut.result()
            except Exception:
                pass

        # 仅关闭本批次自己的线程池，绝不影响并存的其它批次
        batch.img_pool.shutdown(wait=False)
        batch.vid_pool.shutdown(wait=False)

        all_done = False
        with self._lock:
            self._active_batches.pop(batch.batch_id, None)
            if not self._active_batches:
                self._running = False
                all_done = True

        ok_cnt = sum(1 for t in batch.tasks if t.status == "已完成")
        fail_cnt = sum(1 for t in batch.tasks if t.status == "失败")
        if all_done and self.on_all_finished:
            self.on_all_finished(ok_cnt, fail_cnt)

    def _notify(self, task: MediaTask) -> None:
        if self.on_task_updated:
            try:
                self.on_task_updated(task)
            except Exception:
                pass
