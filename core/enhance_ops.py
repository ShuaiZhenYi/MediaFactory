"""真正的 GPU AI 神经网络画质与分辨率增强引擎（Real-ESRGAN NCNN Vulkan + ONNX 扩展）。

核心特性：
1. 主力内置腾讯 ARC 官方 Real-ESRGAN NCNN Vulkan GPU 引擎（原生调用独立显卡 Vulkan FP16 硬件加速）：
   - realesrgan-x4plus：真实世界照片/物体/风景/文字顶级 AI 纹理重建（不糊淡低对比度细节、不制造脏噪点）
   - realesr-animevideov3：2x / 3x / 4x 极速视频 AI 超分神经网络
   - realesrgan-x4plus-anime：插画 / PPT / 板书 / 清晰线条专用 AI 模型
2. 支持 1.0x 原分辨率 AI 超采样修复（4x/2x AI 神经网络重建细节后再高质量重采样回原分辨率，堪比 SSAA！）以及 2x / 3x / 4x 超分辨率放大
3. 视频 AI 超分采用「分批 GPU 批处理推理 (-j 2:4:2) -> 流式 FFmpeg NVENC 硬编 + 原音轨直通」，兼顾极速吞吐与低磁盘占用
4. 保留本地 .onnx 自定义 AI 超分模型扩展接口；若引擎文件缺失则平滑兜底 Lanczos4
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .hardware import (
    CREATE_NO_WINDOW,
    HardwareSettings,
    detect_hardware,
    resolve_video_encoder,
)
from .media_info import imread_unicode, imwrite_unicode, probe_media

ProgressCallback = Callable[[float, str], None]

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engines" / "realesrgan"
REALESRGAN_EXE = ENGINE_DIR / "realesrgan-ncnn-vulkan.exe"
REALESRGAN_MODELS_DIR = ENGINE_DIR / "models"


AI_MODELS: Dict[str, Dict[str, object]] = {
    "realesrgan-x4plus": {
        "label": "🌟 通用真实照片/实景重塑 (Real-ESRGAN x4plus)",
        "desc": "真实拍摄照片、纹理材质、文字清晰化效果最强，低对比度细节不发淡",
        "native_scales": [4],
        "default_scale": 4,
    },
    "realesr-animevideov3": {
        "label": "⚡ 极速视频 / 轻量化通用超分 (Real-ESRGAN Video v3)",
        "desc": "推理速度极快，原生支持 2x / 3x / 4x，推荐用于视频批量 AI 超分",
        "native_scales": [2, 3, 4],
        "default_scale": 2,
    },
    "realesrgan-x4plus-anime": {
        "label": "📝 动漫 / 插画 / PPT / 清晰线条 (x4plus-anime)",
        "desc": "专为线条、文字、板书、动漫画面优化，边缘极度干净锐利",
        "native_scales": [4],
        "default_scale": 4,
    },
}


def is_realesrgan_available() -> bool:
    return REALESRGAN_EXE.is_file() and REALESRGAN_MODELS_DIR.is_dir()


@dataclass
class EnhanceParams:
    """AI 神经网络画质与分辨率增强参数。"""

    # AI 模型名: "realesrgan-x4plus" | "realesr-animevideov3" | "realesrgan-x4plus-anime"
    model_name: str = "realesrgan-x4plus"
    # 目标输出倍率: 1.0 (AI 超采样原尺寸画质修复) | 2.0 | 3.0 | 4.0
    scale_factor: float = 2.0
    # AI 细节融合强度: 0.3 ~ 1.0（1.0 = 纯 AI 重建输出；0.75~0.9 可保留更多原始胶片感）
    ai_blend: float = 1.0
    # Vulkan GPU 编号（0 = 首选独立显卡；-1 = auto）
    gpu_id: int = 0
    # 可选：导入自定义本地 .onnx 超分模型
    onnx_model_path: str = ""
    # 兼容旧任务链字段（preset 不再触发脏滤镜，仅映射至对应 AI 模型）
    preset: str = "balanced"
    denoise_strength: float = 0.0
    sharpen_strength: float = 0.0
    sharpen_threshold: int = 16
    clarity_strength: float = 0.0
    vibrance: float = 1.0
    # 输出配置
    output_format: str = "png"
    image_quality: int = 95
    video_codec: str = "h264"
    quality_crf: int = 18
    audio_mode: str = "copy"


# 兼容旧引用
ENHANCE_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {"scale_factor": 2.0, "ai_blend": 1.0},
    "document": {"scale_factor": 2.0, "ai_blend": 1.0},
    "denoise_video": {"scale_factor": 2.0, "ai_blend": 1.0},
    "portrait": {"scale_factor": 2.0, "ai_blend": 0.9},
}


class OnnxSuperResRunner:
    """通用本地 ONNX 超分模型分块推理器（自动羽化拼接防缝）。"""

    def __init__(self, model_path: str) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in providers]
        self.session = ort.InferenceSession(model_path, providers=preferred or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        dummy = np.zeros((1, 3, 16, 16), dtype=np.float32)
        out = self.session.run([self.output_name], {self.input_name: dummy})[0]
        self.model_scale = max(1, int(round(out.shape[-1] / 16.0)))

    def upscale(self, img_bgr: np.ndarray, tile_size: int = 256, overlap: int = 16) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        sc = self.model_scale
        out_h, out_w = h * sc, w * sc
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w, 1), dtype=np.float32)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        step = max(32, tile_size - overlap * 2)

        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                x1 = min(w, x0 + tile_size)
                y1 = min(h, y0 + tile_size)
                x0_eff = max(0, x1 - tile_size)
                y0_eff = max(0, y1 - tile_size)

                tile = rgb[y0_eff:y1, x0_eff:x1]
                inp = np.transpose(tile, (2, 0, 1))[None, :, :, :].astype(np.float32)
                pred = self.session.run([self.output_name], {self.input_name: inp})[0][0]
                pred = np.clip(np.transpose(pred, (1, 2, 0)), 0.0, 1.0)

                th, tw = pred.shape[:2]
                wy = np.hanning(th + 2)[1:-1] if th > 4 else np.ones(th)
                wx = np.hanning(tw + 2)[1:-1] if tw > 4 else np.ones(tw)
                w2d = (np.outer(wy, wx) + 0.05).astype(np.float32)[:, :, None]

                oy0, ox0 = y0_eff * sc, x0_eff * sc
                acc[oy0 : oy0 + th, ox0 : ox0 + tw] += pred * w2d
                weight[oy0 : oy0 + th, ox0 : ox0 + tw] += w2d

        res = np.clip(acc / np.maximum(weight, 1e-6), 0.0, 1.0)
        return cv2.cvtColor((res * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _resolve_ncnn_model_and_scale(params: EnhanceParams) -> tuple[str, int]:
    """根据所选模型与目标倍率决定 NCNN 原生推理倍数。"""
    model = params.model_name if params.model_name in AI_MODELS else "realesrgan-x4plus"
    if model == "realesr-animevideov3":
        if params.scale_factor <= 2.1:
            return model, 2
        if params.scale_factor <= 3.1:
            return model, 3
        return model, 4
    # x4plus / x4plus-anime 均为原生 4x 权重（目标为 1x/2x/3x 时先 4x AI 重建再高精度重采样落回目标分辨率！）
    return model, 4


def _run_realesrgan_cli(
    in_path: str,
    out_path: str,
    model_name: str,
    native_scale: int,
    gpu_id: int = 0,
    batch_threads: str = "4:6:4",
    out_format: str = "png",
    tile_size: int = 0,
    frame_done_cb: Optional[Callable[[int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """调用本地 Real-ESRGAN Vulkan GPU 可执行文件（彻底避免 PIPE 缓冲区死锁并支持逐帧实时进度回调）。"""
    cmd = [
        str(REALESRGAN_EXE),
        "-i", in_path,
        "-o", out_path,
        "-m", str(REALESRGAN_MODELS_DIR),
        "-n", model_name,
        "-s", str(native_scale),
        "-t", str(tile_size),
        "-g", "auto" if gpu_id < 0 else str(gpu_id),
        "-j", batch_threads,
        "-f", out_format,
    ]
    # 关键修复：stdout 丢弃至 DEVNULL，stderr 用独立读线程实时排空，100% 杜绝 Windows 4KB 管道写满死锁！
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )
    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                txt = raw.decode("utf-8", errors="ignore").strip()
                if txt:
                    stderr_lines.append(txt)
                    if len(stderr_lines) > 40:
                        stderr_lines.pop(0)
        except Exception:
            pass

    drain_t = threading.Thread(target=_drain_stderr, daemon=True)
    drain_t.start()

    out_dir_path = Path(out_path)
    is_dir_mode = out_dir_path.is_dir()
    last_count = -1

    try:
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                raise InterruptedError("任务已取消")

            # 目录批处理模式下，实时统计已落盘完成的帧数，驱动 UI 进度条流畅推进
            if is_dir_mode and frame_done_cb is not None:
                try:
                    done_cnt = sum(1 for _ in out_dir_path.iterdir())
                    if done_cnt != last_count:
                        last_count = done_cnt
                        frame_done_cb(done_cnt)
                except OSError:
                    pass
            time.sleep(0.08)

        drain_t.join(timeout=2.0)
        if proc.returncode != 0:
            err = "\n".join(stderr_lines[-12:])
            if gpu_id >= 0:
                _run_realesrgan_cli(
                    in_path, out_path, model_name, native_scale,
                    gpu_id=-1, batch_threads=batch_threads, out_format=out_format,
                    tile_size=0, frame_done_cb=frame_done_cb, cancel_event=cancel_event,
                )
                return
            raise RuntimeError(f"Real-ESRGAN Vulkan GPU 推理失败 (code={proc.returncode}): {err[-300:]}")
    finally:
        if proc.poll() is None:
            proc.kill()


def _finalize_scale_and_blend(
    orig_bgr: np.ndarray,
    ai_bgr: np.ndarray,
    scale_factor: float,
    ai_blend: float,
    ensure_even_size: bool = False,
) -> np.ndarray:
    """将 AI 超分重建图精准重采样至目标倍率，并按 ai_blend 与原图自然融合。"""
    h, w = orig_bgr.shape[:2]
    target_w = max(2, int(round(w * max(1.0, min(4.0, float(scale_factor))))))
    target_h = max(2, int(round(h * max(1.0, min(4.0, float(scale_factor))))))
    if ensure_even_size:
        target_w -= target_w % 2
        target_h -= target_h % 2

    if ai_bgr.shape[1] != target_w or ai_bgr.shape[0] != target_h:
        interp = cv2.INTER_AREA if (target_w < ai_bgr.shape[1]) else cv2.INTER_LANCZOS4
        ai_out = cv2.resize(ai_bgr, (target_w, target_h), interpolation=interp)
    else:
        ai_out = ai_bgr

    blend = max(0.0, min(1.0, float(ai_blend)))
    if blend < 0.995:
        base_up = cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        ai_out = cv2.addWeighted(ai_out, blend, base_up, 1.0 - blend, 0)

    return ai_out


def enhance_frame(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    use_opencl: bool = True,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> np.ndarray:
    """对单张图像/单帧执行真正的 GPU AI 神经网络超分与画质重建。"""
    if onnx_runner is not None:
        ai_raw = onnx_runner.upscale(img_bgr)
        return _finalize_scale_and_blend(img_bgr, ai_raw, params.scale_factor, params.ai_blend, ensure_even_size)

    if is_realesrgan_available():
        model_name, native_scale = _resolve_ncnn_model_and_scale(params)
        tmp_dir = Path(tempfile.mkdtemp(prefix="mf_esr_"))
        try:
            in_p = str(tmp_dir / "in.png")
            out_p = str(tmp_dir / "out.png")
            cv2.imwrite(in_p, img_bgr)
            _run_realesrgan_cli(
                in_p, out_p, model_name, native_scale,
                gpu_id=params.gpu_id, batch_threads="1:2:1", cancel_event=cancel_event,
            )
            ai_raw = cv2.imread(out_p, cv2.IMREAD_COLOR)
            if ai_raw is None:
                raise RuntimeError("AI 超分引擎未产出有效图像")
            return _finalize_scale_and_blend(img_bgr, ai_raw, params.scale_factor, params.ai_blend, ensure_even_size)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 极端兜底（仅在本地 Real-ESRGAN 引擎被用户删除时触发）
    h, w = img_bgr.shape[:2]
    tw = max(2, int(round(w * params.scale_factor)))
    th = max(2, int(round(h * params.scale_factor)))
    if ensure_even_size:
        tw -= tw % 2
        th -= th % 2
    return cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LANCZOS4)


def process_image_enhance(
    input_path: str,
    output_path: str,
    params: EnhanceParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """图片真实 AI 超分与画质重建完整入口。"""
    t0 = time.perf_counter()
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    if progress_cb:
        progress_cb(12.0, "读取原图...")
    img = imread_unicode(input_path)

    onnx_runner = None
    if params.onnx_model_path and Path(params.onnx_model_path).is_file():
        if progress_cb:
            progress_cb(25.0, "加载本地 ONNX AI 超分模型...")
        onnx_runner = OnnxSuperResRunner(params.onnx_model_path)
        engine_label = f"ONNX AI x{onnx_runner.model_scale}"
    elif is_realesrgan_available():
        model_name, native_sc = _resolve_ncnn_model_and_scale(params)
        engine_label = f"Real-ESRGAN Vulkan GPU ({model_name})"
    else:
        engine_label = "Lanczos4 兜底"

    if progress_cb:
        progress_cb(38.0, f"RTX GPU 神经网络重建中 ({engine_label})...")
    out_img = enhance_frame(img, params, onnx_runner=onnx_runner, ensure_even_size=False, cancel_event=cancel_event)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    if progress_cb:
        progress_cb(88.0, "保存 AI 超清图像...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(output_path, out_img, quality=params.image_quality)

    dt = max(0.01, time.perf_counter() - t0)
    oh, ow = out_img.shape[:2]
    if progress_cb:
        progress_cb(100.0, f"完成 ({ow}×{oh} · {dt:.2f}s · {engine_label})")
    return engine_label


def process_video_enhance(
    input_path: str,
    output_path: str,
    params: EnhanceParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """视频 AI 神经网络超分管线（分批 Vulkan GPU 并行推帧 + FFmpeg NVENC 硬编 + 原音轨直通）。"""
    caps = detect_hardware()
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    info = probe_media(input_path)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {input_path}")

    onnx_runner = None
    if params.onnx_model_path and Path(params.onnx_model_path).is_file():
        onnx_runner = OnnxSuperResRunner(params.onnx_model_path)

    use_realesrgan = onnx_runner is None and is_realesrgan_available()
    model_name, native_scale = _resolve_ncnn_model_and_scale(params)

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or info.width)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or info.height)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or info.fps or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or info.frame_count or 0)

        scale = max(1.0, min(4.0, float(params.scale_factor)))
        out_w = max(2, int(round(src_w * scale)))
        out_h = max(2, int(round(src_h * scale)))
        out_w -= out_w % 2
        out_h -= out_h % 2

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        enc = resolve_video_encoder(params.video_codec, caps, hw_settings, quality_crf=params.quality_crf)

        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", f"{fps:.4f}",
            "-i", "-",
        ]
        has_audio = info.has_audio and params.audio_mode != "mute"
        if has_audio:
            cmd += ["-i", input_path, "-map", "0:v:0", "-map", "1:a:0?"]
        cmd += list(enc["args"])
        if has_audio:
            cmd += ["-c:a", "copy", "-shortest"]
        else:
            cmd += ["-an"]
        if params.output_format.lower() in ("mp4", "mov"):
            cmd += ["-movflags", "+faststart"]
        cmd.append(output_path)

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=16 * 1024 * 1024,
            creationflags=CREATE_NO_WINDOW,
        )

        engine_tag = (
            f"ONNX AI + {enc['label']}"
            if onnx_runner
            else (f"Real-ESRGAN Vulkan ({model_name}) + {enc['label']}" if use_realesrgan else f"Lanczos4 + {enc['label']}")
        )
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix="mf_vid_esr_"))

        # 三阶段全异步流水线：
        # Stage 1 (8核并行预取拆帧写盘) -> ready_q -> Stage 2 (Vulkan GPU 连续满载推理)
        # -> encode_q -> Stage 3 (8核并行读图 + 零拷贝喂给 FFmpeg NVENC + 即时清理临时批次)
        # 彻底消除 GPU 等待 CPU 写盘/读盘/启停造成的 100%<->0% 锯齿波！
        batch_size = 150
        need_orig_for_blend = float(params.ai_blend) < 0.995
        io_workers = max(4, min(10, (caps.cpu_logical_cores // 3) or 6))

        stop_event = threading.Event()
        worker_err: List[BaseException] = []
        ready_q: "queue.Queue[Optional[Tuple[int, Path, int, Optional[List[np.ndarray]]]]]" = queue.Queue(maxsize=2)
        encode_q: "queue.Queue[Optional[Tuple[int, Path, Path, int, Optional[List[np.ndarray]]]]]" = queue.Queue(maxsize=2)
        encoded_count = [0]

        def _is_aborted() -> bool:
            return stop_event.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _stage1_decoder_writer() -> None:
            b_idx = 0
            try:
                with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                    while not _is_aborted():
                        frames: List[np.ndarray] = []
                        for _ in range(batch_size):
                            if _is_aborted():
                                break
                            ok, fr = cap.read()
                            if not ok or fr is None:
                                break
                            frames.append(fr)
                        if not frames or _is_aborted():
                            break

                        in_dir = tmp_root / f"b{b_idx:04d}_in"
                        in_dir.mkdir(parents=True, exist_ok=True)
                        if use_realesrgan:
                            def _write_one(args: Tuple[int, np.ndarray]) -> None:
                                i_f, arr = args
                                cv2.imwrite(str(in_dir / f"{i_f:05d}.jpg"), arr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            list(io_pool.map(_write_one, enumerate(frames)))

                        kept = frames if (need_orig_for_blend or not use_realesrgan) else None
                        ready_q.put((b_idx, in_dir, len(frames), kept))
                        b_idx += 1
            except BaseException as exc:
                worker_err.append(exc)
                stop_event.set()
            finally:
                ready_q.put(None)

        def _stage3_reader_encoder() -> None:
            assert proc.stdin is not None
            try:
                with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                    while True:
                        item = encode_q.get()
                        if item is None:
                            break
                        _, in_dir, out_dir, count, orig_frames = item
                        try:
                            if _is_aborted():
                                break

                            if use_realesrgan:
                                def _load_one(bi: int) -> Optional[np.ndarray]:
                                    ai_fr = cv2.imread(str(out_dir / f"{bi:05d}.jpg"), cv2.IMREAD_COLOR)
                                    if ai_fr is None:
                                        return orig_frames[bi] if orig_frames is not None else None
                                    if orig_frames is not None and need_orig_for_blend:
                                        return _finalize_scale_and_blend(
                                            orig_frames[bi], ai_fr, scale, params.ai_blend, ensure_even_size=True
                                        )
                                    if ai_fr.shape[1] != out_w or ai_fr.shape[0] != out_h:
                                        interp = cv2.INTER_AREA if out_w < ai_fr.shape[1] else cv2.INTER_LANCZOS4
                                        ai_fr = cv2.resize(ai_fr, (out_w, out_h), interpolation=interp)
                                    return ai_fr

                                # 并行解码 2K JPG，严格按原帧顺序写入 NVENC 管道
                                for out_fr in io_pool.map(_load_one, range(count)):
                                    if _is_aborted():
                                        break
                                    if out_fr is None:
                                        continue
                                    proc.stdin.write(memoryview(np.ascontiguousarray(out_fr)))
                                    encoded_count[0] += 1
                            else:
                                assert orig_frames is not None
                                for orig_fr in orig_frames:
                                    if _is_aborted():
                                        break
                                    out_fr = enhance_frame(
                                        orig_fr, params, onnx_runner=onnx_runner, ensure_even_size=True, cancel_event=cancel_event
                                    )
                                    if out_fr.shape[1] != out_w or out_fr.shape[0] != out_h:
                                        out_fr = cv2.resize(out_fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                                    proc.stdin.write(memoryview(np.ascontiguousarray(out_fr)))
                                    encoded_count[0] += 1
                        finally:
                            # 编码完立即删除该批次临时目录，保持极低磁盘占用
                            shutil.rmtree(in_dir, ignore_errors=True)
                            shutil.rmtree(out_dir, ignore_errors=True)
            except BaseException as exc:
                worker_err.append(exc)
                stop_event.set()

        t_stage1 = threading.Thread(target=_stage1_decoder_writer, daemon=True)
        t_stage3 = threading.Thread(target=_stage3_reader_encoder, daemon=True)
        t_stage1.start()
        t_stage3.start()

        gpu_done_base = 0
        try:
            while True:
                if _is_aborted():
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("任务已取消")
                    break
                batch = ready_q.get()
                if batch is None:
                    break
                b_idx, in_dir, count, orig_frames = batch
                out_dir = tmp_root / f"b{b_idx:04d}_out"
                out_dir.mkdir(parents=True, exist_ok=True)

                if use_realesrgan:
                    base_now = gpu_done_base

                    def _on_batch_frame_done(done_in_batch: int, _b: int = base_now, _c: int = count) -> None:
                        if progress_cb:
                            cur_done = _b + min(done_in_batch, _c)
                            now = time.perf_counter()
                            pct = min(98.5, (cur_done / max(1, total_frames)) * 100.0) if total_frames > 0 else 50.0
                            spd = cur_done / max(0.05, now - t0)
                            progress_cb(pct, f"{engine_tag} · {spd:.1f} fps ({cur_done}/{total_frames or '?'} 帧)")

                    _run_realesrgan_cli(
                        str(in_dir), str(out_dir), model_name, native_scale,
                        gpu_id=params.gpu_id, batch_threads="4:6:4", out_format="jpg",
                        tile_size=0, frame_done_cb=_on_batch_frame_done, cancel_event=cancel_event,
                    )
                    gpu_done_base += count
                    _on_batch_frame_done(0, gpu_done_base, count)

                encode_q.put((b_idx, in_dir, out_dir, count, orig_frames))

            encode_q.put(None)
            t_stage1.join(timeout=5.0)
            t_stage3.join()

            if worker_err:
                raise worker_err[0]
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("任务已取消")

            try:
                assert proc.stdin is not None
                proc.stdin.close()
            except Exception:
                pass
            stderr_msg = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"AI 增强视频编码失败 (code={rc}): {stderr_msg[-400:]}")

            elapsed = max(0.01, time.perf_counter() - t0)
            avg_fps = encoded_count[0] / elapsed
            if progress_cb:
                progress_cb(100.0, f"完成 ({out_w}×{out_h} · {elapsed:.1f}s · 平均 {avg_fps:.1f} fps · {engine_tag})")
            return engine_tag
        except Exception:
            stop_event.set()
            try:
                encode_q.put_nowait(None)
            except Exception:
                pass
            if proc.poll() is None:
                proc.kill()
            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except OSError:
                    pass
            raise
        finally:
            stop_event.set()
            t_stage1.join(timeout=2.0)
            t_stage3.join(timeout=2.0)
            shutil.rmtree(tmp_root, ignore_errors=True)
    finally:
        cap.release()
