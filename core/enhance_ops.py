"""真正的 GPU AI 神经网络画质与分辨率增强引擎（Real-ESRGAN NCNN Vulkan + ONNX 扩展）。

核心特性：
1. 内置 Real-ESRGAN NCNN Vulkan GPU 引擎（运行前强制校验 SHA-256 白名单）：
   - realesrgan-x4plus：真实照片/物体/风景/文字纹理重建
   - realesr-animevideov3：2x / 3x / 4x 极速视频 AI 超分
   - realesrgan-x4plus-anime：插画 / PPT / 板书 / 清晰线条专用
2. 支持 1.0x 原分辨率 AI 超采样修复以及 2x / 3x / 4x 超分辨率放大，图片自动保留 Alpha 透明通道
3. 视频 AI 超分采用三阶段无死锁异步流水线 + 动态内存上限批大小 + 严格逐帧完整性校验 + 原子发布，
   支持 VFR 变帧率时间轴同步与 HDR 正确色调映射，无 `-shortest` 尾部截断风险
4. 支持自定义本地 .onnx 模型（自动适配动态或固定输入尺寸、fp32/fp16、NCHW/NHWC），预览与导出同引擎
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .atomic_io import staged_output_path
from .hardware import (
    CREATE_NO_WINDOW,
    HardwareSettings,
    detect_hardware,
    resolve_video_encoder,
)
from .integrity import verify_realesrgan_integrity
from .media_info import imread_unicode, imwrite_unicode, probe_media
from .video_io import (
    StderrDrainer,
    VideoFrameStream,
    build_color_metadata_args,
    drain_queue,
    get_with_abort,
    put_with_abort,
    terminate_process_safely,
)

ProgressCallback = Callable[[float, str], None]

ENGINE_DIR = Path(__file__).resolve().parent.parent / "engines" / "realesrgan"
REALESRGAN_EXE = ENGINE_DIR / ("realesrgan-ncnn-vulkan.exe" if sys.platform.startswith("win") else "realesrgan-ncnn-vulkan")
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
    return (
        REALESRGAN_EXE.is_file()
        and REALESRGAN_MODELS_DIR.is_dir()
        and verify_realesrgan_integrity(ENGINE_DIR, model_name="realesrgan-x4plus", raise_on_error=False)
    )


@dataclass
class EnhanceParams:
    """AI 神经网络画质与分辨率增强参数。"""

    model_name: str = "realesrgan-x4plus"
    scale_factor: float = 2.0
    ai_blend: float = 1.0
    gpu_id: int = 0
    onnx_model_path: str = ""
    preset: str = "balanced"
    denoise_strength: float = 0.0
    sharpen_strength: float = 0.0
    sharpen_threshold: int = 16
    clarity_strength: float = 0.0
    vibrance: float = 1.0
    output_format: str = "png"
    image_quality: int = 95
    video_codec: str = "h264"
    quality_crf: int = 18
    audio_mode: str = "copy"


ENHANCE_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {"scale_factor": 2.0, "ai_blend": 1.0},
    "document": {"scale_factor": 2.0, "ai_blend": 1.0},
    "denoise_video": {"scale_factor": 2.0, "ai_blend": 1.0},
    "portrait": {"scale_factor": 2.0, "ai_blend": 0.9},
}


def _static_positive_int(dim: object) -> Optional[int]:
    if isinstance(dim, int) and dim > 0:
        return int(dim)
    return None


_ONNX_RUNNER_CACHE: Dict[str, "OnnxSuperResRunner"] = {}
_ONNX_CACHE_LOCK = threading.Lock()
MAX_ONNX_OUTPUT_PIXELS = 48_000_000  # 48 MP 内存护栏，防止大图 4x 拼接 OOM


def get_cached_onnx_runner(model_path: str) -> "OnnxSuperResRunner":
    """按模型路径线程安全复用 ONNX Runtime Session，避免批量任务反复加载模型。"""
    p = Path(model_path).resolve()
    key = str(p).lower()
    with _ONNX_CACHE_LOCK:
        cached = _ONNX_RUNNER_CACHE.get(key)
        if cached is not None:
            return cached
        runner = OnnxSuperResRunner(str(p))
        _ONNX_RUNNER_CACHE[key] = runner
        return runner


class OnnxSuperResRunner:
    """通用本地 ONNX 超分模型分块推理器（自动适配动态/固定输入尺寸、fp32/fp16、NCHW/NHWC）。"""

    def __init__(self, model_path: str) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in providers]
        self.session = ort.InferenceSession(model_path, providers=preferred or ["CPUExecutionProvider"])
        active_providers = self.session.get_providers()
        self.active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise ValueError(
                f"暂不支持多输入 ONNX 模型（当前输入数={len(inputs)}，仅支持单图像 4D 张量输入超分模型）"
            )
        inp_meta = inputs[0]
        out_meta = outputs[0]
        self.input_name = inp_meta.name
        self.output_name = out_meta.name

        raw_shape = list(inp_meta.shape or [])
        if len(raw_shape) != 4:
            raise ValueError(f"不支持的 ONNX 输入维度 {raw_shape}（需要 4D 图像张量 NCHW 或 NHWC）")
        inp_type = str(inp_meta.type).lower()
        if "float16" in inp_type:
            self.input_dtype = np.float16
        elif "float" in inp_type:
            self.input_dtype = np.float32
        else:
            raise ValueError(f"不支持的 ONNX 输入数据类型: {inp_meta.type}（仅支持 float32 / float16）")

        # 识别张量布局：NCHW (默认) 或 NHWC
        self.layout = "NCHW"
        if _static_positive_int(raw_shape[3]) == 3 and _static_positive_int(raw_shape[1]) != 3:
            self.layout = "NHWC"
            self.fixed_h = _static_positive_int(raw_shape[1])
            self.fixed_w = _static_positive_int(raw_shape[2])
        else:
            ch = _static_positive_int(raw_shape[1])
            if ch is not None and ch != 3:
                raise ValueError(f"不支持的 ONNX 输入通道数: {ch}（仅支持 3 通道 RGB 图像超分模型）")
            self.fixed_h = _static_positive_int(raw_shape[2])
            self.fixed_w = _static_positive_int(raw_shape[3])

        self.model_scale = self._probe_scale(out_meta.shape)

    @property
    def provider_label(self) -> str:
        if self.active_provider == "CUDAExecutionProvider":
            return "ONNX CUDA GPU"
        if self.active_provider == "DmlExecutionProvider":
            return "ONNX DirectML GPU"
        return "ONNX CPU"

    def _make_tensor(self, rgb_hwc: np.ndarray) -> np.ndarray:
        if self.layout == "NHWC":
            arr = rgb_hwc[None, :, :, :]
        else:
            arr = np.transpose(rgb_hwc, (2, 0, 1))[None, :, :, :]
        return np.ascontiguousarray(arr, dtype=self.input_dtype)

    def _extract_hwc(self, out_tensor: np.ndarray) -> np.ndarray:
        arr = out_tensor[0]
        if self.layout == "NCHW":
            arr = np.transpose(arr, (1, 2, 0))
        return np.clip(arr.astype(np.float32), 0.0, 1.0)

    def _probe_scale(self, out_shape_meta: object) -> int:
        # 若输入和输出都声明了静态空间维，直接推导，无需先猜尺寸
        out_dims = list(out_shape_meta or []) if isinstance(out_shape_meta, (list, tuple)) else []
        if self.fixed_w is not None and len(out_dims) == 4:
            ow = _static_positive_int(out_dims[2] if self.layout == "NHWC" else out_dims[3])
            if ow is not None and ow >= self.fixed_w:
                return max(1, int(round(ow / float(self.fixed_w))))

        candidates: List[Tuple[int, int]] = []
        if self.fixed_h is not None and self.fixed_w is not None:
            candidates.append((self.fixed_h, self.fixed_w))
        elif self.fixed_h is not None:
            candidates.append((self.fixed_h, self.fixed_h))
        elif self.fixed_w is not None:
            candidates.append((self.fixed_w, self.fixed_w))
        else:
            candidates.extend([(32, 32), (64, 64), (16, 16), (128, 128)])

        last_exc: Optional[Exception] = None
        for ph, pw in candidates:
            try:
                dummy_hwc = np.zeros((ph, pw, 3), dtype=np.float32)
                inp = self._make_tensor(dummy_hwc)
                out = self.session.run([self.output_name], {self.input_name: inp})[0]
                out_w = out.shape[2] if self.layout == "NHWC" else out.shape[3]
                return max(1, int(round(float(out_w) / float(pw))))
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"无法探测 ONNX 模型输入尺寸与缩放倍率: {last_exc}")

    def upscale(self, img_bgr: np.ndarray, tile_size: int = 256, overlap: int = 16) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        sc = self.model_scale
        out_h, out_w = h * sc, w * sc
        if out_h * out_w > MAX_ONNX_OUTPUT_PIXELS:
            raise ValueError(
                f"ONNX 超分目标分辨率 {out_w}×{out_h}（{out_w * out_h / 1e6:.1f} MP）超出内存安全上限"
                f"（{MAX_ONNX_OUTPUT_PIXELS / 1e6:.0f} MP），请先缩小源图或降低倍率。"
            )
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w, 1), dtype=np.float32)

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tile_h = self.fixed_h if self.fixed_h is not None else tile_size
        tile_w = self.fixed_w if self.fixed_w is not None else tile_size
        ov_y = min(overlap, max(0, tile_h // 4))
        ov_x = min(overlap, max(0, tile_w // 4))
        step_y = max(1, tile_h - ov_y * 2)
        step_x = max(1, tile_w - ov_x * 2)

        for y0 in range(0, h, step_y):
            for x0 in range(0, w, step_x):
                y1 = min(h, y0 + tile_h)
                x1 = min(w, x0 + tile_w)
                y0_eff = max(0, y1 - tile_h)
                x0_eff = max(0, x1 - tile_w)

                tile = rgb[y0_eff:y1, x0_eff:x1]
                valid_h, valid_w = tile.shape[:2]
                pad_b = max(0, tile_h - valid_h) if self.fixed_h is not None else 0
                pad_r = max(0, tile_w - valid_w) if self.fixed_w is not None else 0
                if pad_b > 0 or pad_r > 0:
                    tile_in = cv2.copyMakeBorder(tile, 0, pad_b, 0, pad_r, borderType=cv2.BORDER_REFLECT_101)
                else:
                    tile_in = tile

                inp = self._make_tensor(tile_in)
                pred_full = self._extract_hwc(self.session.run([self.output_name], {self.input_name: inp})[0])
                pred = pred_full[: valid_h * sc, : valid_w * sc]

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
    """调用本地 Real-ESRGAN Vulkan GPU 可执行文件（执行前强制校验 SHA-256，杜绝管道死锁）。"""
    verify_realesrgan_integrity(
        ENGINE_DIR,
        model_name=model_name,
        native_scale=native_scale,
        raise_on_error=True,
    )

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
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )
    stderr_drainer = StderrDrainer(proc.stderr, max_lines=40)

    out_dir_path = Path(out_path)
    is_dir_mode = out_dir_path.is_dir()
    last_count = -1

    try:
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                terminate_process_safely(proc)
                raise InterruptedError("任务已取消")

            if is_dir_mode and frame_done_cb is not None:
                try:
                    done_cnt = sum(1 for _ in out_dir_path.iterdir())
                    if done_cnt != last_count:
                        last_count = done_cnt
                        frame_done_cb(done_cnt)
                except OSError:
                    pass
            time.sleep(0.08)

        err = stderr_drainer.join(timeout=2.0)
        if proc.returncode != 0:
            if gpu_id >= 0:
                _run_realesrgan_cli(
                    in_path, out_path, model_name, native_scale,
                    gpu_id=-1, batch_threads=batch_threads, out_format=out_format,
                    tile_size=0, frame_done_cb=frame_done_cb, cancel_event=cancel_event,
                )
                return
            raise RuntimeError(f"Real-ESRGAN Vulkan GPU 推理失败 (code={proc.returncode}): {err[-300:]}")
    finally:
        terminate_process_safely(proc)
        stderr_drainer.join(timeout=1.0)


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


def enhance_frame_with_engine(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    use_opencl: bool = True,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[np.ndarray, str]:
    """对单张图像/单帧执行 AI 超分并返回 (结果图, 实际使用的引擎标签)。"""
    runner = onnx_runner
    if runner is None and params.onnx_model_path:
        onnx_p = Path(params.onnx_model_path)
        if not onnx_p.is_file():
            raise FileNotFoundError(f"自定义 ONNX 模型文件不存在: {params.onnx_model_path}")
        runner = get_cached_onnx_runner(str(onnx_p))

    if runner is not None:
        ai_raw = runner.upscale(img_bgr)
        out = _finalize_scale_and_blend(img_bgr, ai_raw, params.scale_factor, params.ai_blend, ensure_even_size)
        return out, f"{runner.provider_label} (x{runner.model_scale})"

    if is_realesrgan_available():
        model_name, native_scale = _resolve_ncnn_model_and_scale(params)
        tmp_dir = Path(tempfile.mkdtemp(prefix="mf_esr_"))
        try:
            in_p = str(tmp_dir / "in.png")
            out_p = str(tmp_dir / "out.png")
            if not cv2.imwrite(in_p, img_bgr):
                raise IOError(f"写入临时超分输入图失败: {in_p}")
            _run_realesrgan_cli(
                in_p, out_p, model_name, native_scale,
                gpu_id=params.gpu_id, batch_threads="1:2:1", cancel_event=cancel_event,
            )
            ai_raw = cv2.imread(out_p, cv2.IMREAD_COLOR)
            if ai_raw is None:
                raise RuntimeError("AI 超分引擎未产出有效图像")
            out = _finalize_scale_and_blend(img_bgr, ai_raw, params.scale_factor, params.ai_blend, ensure_even_size)
            return out, f"Real-ESRGAN Vulkan GPU ({model_name})"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 兜底（仅当 Real-ESRGAN 缺失且未选 ONNX 时触发，并如实报告为 Lanczos4）
    h, w = img_bgr.shape[:2]
    tw = max(2, int(round(w * params.scale_factor)))
    th = max(2, int(round(h * params.scale_factor)))
    if ensure_even_size:
        tw -= tw % 2
        th -= th % 2
    out = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    return out, "Lanczos4 插值兜底"


def enhance_frame(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    use_opencl: bool = True,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> np.ndarray:
    """对单张图像/单帧执行真正的 AI 神经网络超分与画质重建。"""
    out, _ = enhance_frame_with_engine(
        img_bgr,
        params,
        use_opencl=use_opencl,
        onnx_runner=onnx_runner,
        ensure_even_size=ensure_even_size,
        fast_video_mode=fast_video_mode,
        cancel_event=cancel_event,
    )
    return out


def process_image_enhance(
    input_path: str,
    output_path: str,
    params: EnhanceParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """图片真实 AI 超分与画质重建完整入口（保留 Alpha 透明通道与原子输出）。"""
    t0 = time.perf_counter()
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    if progress_cb:
        progress_cb(12.0, "读取原图...")
    img = imread_unicode(input_path, preserve_alpha=True)
    alpha_ch: Optional[np.ndarray] = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha_ch = img[:, :, 3]
        bgr_in = img[:, :, :3]
    else:
        bgr_in = img

    onnx_runner = None
    if params.onnx_model_path:
        if not Path(params.onnx_model_path).is_file():
            raise FileNotFoundError(f"自定义 ONNX 模型文件不存在: {params.onnx_model_path}")
        if progress_cb:
            progress_cb(25.0, "加载本地 ONNX AI 超分模型...")
        onnx_runner = get_cached_onnx_runner(params.onnx_model_path)

    if progress_cb:
        progress_cb(38.0, "神经网络画质重建中...")
    out_bgr, engine_label = enhance_frame_with_engine(
        bgr_in,
        params,
        onnx_runner=onnx_runner,
        ensure_even_size=False,
        cancel_event=cancel_event,
    )

    if alpha_ch is not None:
        oh, ow = out_bgr.shape[:2]
        interp_a = cv2.INTER_AREA if ow < alpha_ch.shape[1] else cv2.INTER_LANCZOS4
        alpha_up = cv2.resize(alpha_ch, (ow, oh), interpolation=interp_a)
        out_img = np.dstack([out_bgr, alpha_up])
    else:
        out_img = out_bgr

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


def compute_adaptive_enhance_batch_size(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    use_realesrgan: bool,
    mem_budget_bytes: int = 160 * 1024 * 1024,
) -> int:
    """根据分辨率与内存预算动态计算单批帧数，防止 4K 长视频吃光内存。"""
    src_frame_bytes = max(1, int(src_w) * int(src_h) * 3)
    out_frame_bytes = max(1, int(out_w) * int(out_h) * 3)
    if use_realesrgan:
        # Stage 1 内存中同时仅存单批原图，且限制单批临时磁盘帧数
        by_src = mem_budget_bytes // src_frame_bytes
        by_out = (512 * 1024 * 1024) // out_frame_bytes
        return int(max(4, min(120, by_src, by_out)))
    # ONNX / Lanczos 逐帧在内存队列中流转，采用紧凑小批次严控内存上限
    by_src = (64 * 1024 * 1024) // src_frame_bytes
    return int(max(1, min(16, by_src)))


def process_video_enhance(
    input_path: str,
    output_path: str,
    params: EnhanceParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """视频 AI 神经网络超分管线（无死锁三阶段异步流水线 + 动态内存上限 + 严格完整帧校验 + 原子发布）。"""
    caps = detect_hardware()
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    info = probe_media(input_path)

    onnx_runner = None
    if params.onnx_model_path:
        if not Path(params.onnx_model_path).is_file():
            raise FileNotFoundError(f"自定义 ONNX 模型文件不存在: {params.onnx_model_path}")
        onnx_runner = get_cached_onnx_runner(params.onnx_model_path)

    use_realesrgan = onnx_runner is None and is_realesrgan_available()
    model_name, native_scale = _resolve_ncnn_model_and_scale(params)
    if use_realesrgan:
        verify_realesrgan_integrity(ENGINE_DIR, model_name=model_name, native_scale=native_scale, raise_on_error=True)

    # HDR 视频送入 8-bit AI 超分前自动经由 FFmpeg 色调映射至标准 BT.709，VFR 自动同步为严格 CFR
    with VideoFrameStream(
        input_path,
        info,
        ffmpeg_path=ff,
        prefer_16bit_hdr=False,
    ) as stream:
        src_w, src_h = stream.width, stream.height
        fps = stream.fps
        total_frames = stream.estimated_frames or info.frame_count

        scale = max(1.0, min(4.0, float(params.scale_factor)))
        out_w = max(2, int(round(src_w * scale)))
        out_h = max(2, int(round(src_h * scale)))
        out_w -= out_w % 2
        out_h -= out_h % 2

        enc = resolve_video_encoder(params.video_codec, caps, hw_settings, quality_crf=params.quality_crf)
        color_args = build_color_metadata_args(info, preserve_hdr=False)

        engine_tag = (
            f"{onnx_runner.provider_label} + {enc['label']}"
            if onnx_runner
            else (
                f"Real-ESRGAN Vulkan ({model_name}) + {enc['label']}"
                if use_realesrgan
                else f"Lanczos4 + {enc['label']}"
            )
        )
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix="mf_vid_esr_"))

        batch_size = compute_adaptive_enhance_batch_size(src_w, src_h, out_w, out_h, use_realesrgan)
        need_orig_for_blend = float(params.ai_blend) < 0.995
        io_workers = max(2, min(8, (caps.cpu_logical_cores // 3) or 4))

        stop_event = threading.Event()
        err_lock = threading.Lock()
        worker_err: List[BaseException] = []
        ready_q: "queue.Queue[Optional[Tuple[int, Path, int, Optional[List[np.ndarray]]]]]" = queue.Queue(
            maxsize=2 if use_realesrgan else 1
        )
        encode_q: "queue.Queue[Optional[Tuple[int, Path, Path, int, Optional[List[np.ndarray]]]]]" = queue.Queue(
            maxsize=2 if use_realesrgan else 1
        )
        read_count = [0]
        encoded_count = [0]

        def _record_error(exc: BaseException) -> None:
            with err_lock:
                worker_err.append(exc)
            stop_event.set()

        def _is_aborted() -> bool:
            return stop_event.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _drop_batch_dirs(item: object) -> None:
            if not isinstance(item, tuple):
                return
            for part in item:
                if isinstance(part, Path):
                    shutil.rmtree(part, ignore_errors=True)

        proc: Optional[subprocess.Popen] = None
        stderr_drainer: Optional[StderrDrainer] = None
        t_stage1: Optional[threading.Thread] = None
        t_stage3: Optional[threading.Thread] = None

        try:
            with staged_output_path(output_path) as staged_out:
                cmd = [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{out_w}x{out_h}",
                    "-r", f"{fps:.6f}",
                    "-i", "-",
                ]
                has_audio = params.audio_mode != "mute" and (info.has_audio or not info.audio_probed)
                if has_audio:
                    cmd += ["-i", input_path, "-map", "0:v:0", "-map", "1:a?"]
                cmd += list(enc["args"])
                cmd += color_args
                if has_audio:
                    # 不加 -shortest，避免短音轨截断视频尾部
                    cmd += ["-c:a", "copy"]
                else:
                    cmd += ["-an"]
                if params.output_format.lower() in ("mp4", "mov"):
                    cmd += ["-movflags", "+faststart"]
                cmd.append(staged_out)

                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    bufsize=8 * 1024 * 1024,
                    creationflags=CREATE_NO_WINDOW,
                )
                stderr_drainer = StderrDrainer(proc.stderr, max_lines=40)

                def _stage1_decoder_writer() -> None:
                    b_idx = 0
                    try:
                        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                            while not _is_aborted():
                                frames: List[np.ndarray] = []
                                for _ in range(batch_size):
                                    if _is_aborted():
                                        break
                                    ok, fr = stream.read()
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
                                        dst_f = str(in_dir / f"{i_f:05d}.jpg")
                                        ok_w = cv2.imwrite(dst_f, arr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                                        if not ok_w:
                                            raise IOError(f"写入临时超分帧失败: {dst_f}")

                                    list(io_pool.map(_write_one, enumerate(frames)))

                                # Real-ESRGAN 模式下原帧已落盘至 in_dir，Stage 3 需要融合时按需读回，绝不在内存中跨队列囤积原图
                                kept = None if use_realesrgan else frames
                                read_count[0] += len(frames)
                                pushed = put_with_abort(ready_q, (b_idx, in_dir, len(frames), kept), _is_aborted)
                                if not pushed:
                                    shutil.rmtree(in_dir, ignore_errors=True)
                                    break
                                b_idx += 1
                    except BaseException as exc:
                        _record_error(exc)
                    finally:
                        put_with_abort(ready_q, None, _is_aborted)

                def _stage3_reader_encoder() -> None:
                    assert proc is not None and proc.stdin is not None
                    try:
                        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
                            while not _is_aborted():
                                got, item = get_with_abort(encode_q, _is_aborted)
                                if not got or item is None:
                                    break
                                b_idx, in_dir, out_dir, count, orig_frames = item
                                try:
                                    if _is_aborted():
                                        break

                                    if use_realesrgan:
                                        def _load_one(bi: int) -> np.ndarray:
                                            out_f = out_dir / f"{bi:05d}.jpg"
                                            ai_fr = cv2.imread(str(out_f), cv2.IMREAD_COLOR)
                                            if ai_fr is None:
                                                raise RuntimeError(f"AI 超分引擎缺失批次 {b_idx} 第 {bi} 帧输出: {out_f.name}")
                                            if need_orig_for_blend:
                                                orig_f = in_dir / f"{bi:05d}.jpg"
                                                orig_fr = cv2.imread(str(orig_f), cv2.IMREAD_COLOR)
                                                if orig_fr is None:
                                                    raise RuntimeError(f"读取融合原帧失败: {orig_f.name}")
                                                res_fr = _finalize_scale_and_blend(
                                                    orig_fr, ai_fr, scale, params.ai_blend, ensure_even_size=True
                                                )
                                            elif ai_fr.shape[1] != out_w or ai_fr.shape[0] != out_h:
                                                interp = cv2.INTER_AREA if out_w < ai_fr.shape[1] else cv2.INTER_LANCZOS4
                                                res_fr = cv2.resize(ai_fr, (out_w, out_h), interpolation=interp)
                                            else:
                                                res_fr = ai_fr

                                            if res_fr.shape != (out_h, out_w, 3) or res_fr.dtype != np.uint8:
                                                raise RuntimeError(
                                                    f"超分帧尺寸/格式异常: 预期 {(out_h, out_w, 3)} uint8，实际 {res_fr.shape} {res_fr.dtype}"
                                                )
                                            return res_fr

                                        for out_fr in io_pool.map(_load_one, range(count)):
                                            if _is_aborted():
                                                break
                                            proc.stdin.write(memoryview(np.ascontiguousarray(out_fr)))
                                            encoded_count[0] += 1
                                    else:
                                        assert orig_frames is not None
                                        for orig_fr in orig_frames:
                                            if _is_aborted():
                                                break
                                            out_fr = enhance_frame(
                                                orig_fr,
                                                params,
                                                onnx_runner=onnx_runner,
                                                ensure_even_size=True,
                                                cancel_event=cancel_event,
                                            )
                                            if out_fr.shape[1] != out_w or out_fr.shape[0] != out_h:
                                                out_fr = cv2.resize(out_fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                                            if out_fr.shape != (out_h, out_w, 3) or out_fr.dtype != np.uint8:
                                                raise RuntimeError(
                                                    f"超分帧尺寸/格式异常: 预期 {(out_h, out_w, 3)} uint8，实际 {out_fr.shape} {out_fr.dtype}"
                                                )
                                            proc.stdin.write(memoryview(np.ascontiguousarray(out_fr)))
                                            encoded_count[0] += 1
                                finally:
                                    shutil.rmtree(in_dir, ignore_errors=True)
                                    shutil.rmtree(out_dir, ignore_errors=True)
                    except BaseException as exc:
                        _record_error(exc)

                t_stage1 = threading.Thread(target=_stage1_decoder_writer, daemon=True)
                t_stage3 = threading.Thread(target=_stage3_reader_encoder, daemon=True)
                t_stage1.start()
                t_stage3.start()

                gpu_done_base = 0
                while True:
                    if _is_aborted():
                        break
                    got, batch = get_with_abort(ready_q, _is_aborted)
                    if not got or batch is None:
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

                    pushed = put_with_abort(encode_q, (b_idx, in_dir, out_dir, count, orig_frames), _is_aborted)
                    if not pushed:
                        shutil.rmtree(in_dir, ignore_errors=True)
                        shutil.rmtree(out_dir, ignore_errors=True)
                        break

                if not _is_aborted():
                    put_with_abort(encode_q, None, _is_aborted)

                t_stage1.join(timeout=5.0)
                t_stage3.join(timeout=30.0 if not _is_aborted() else 5.0)

                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                if worker_err:
                    raise worker_err[0]
                if t_stage3.is_alive():
                    raise RuntimeError("视频超分编码线程未能按时结束，已中止导出")

                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass

                rc = proc.wait()
                stderr_msg = stderr_drainer.join(timeout=2.0) if stderr_drainer else ""
                if rc != 0:
                    raise RuntimeError(f"AI 增强视频编码失败 (code={rc}): {stderr_msg[-400:]}")

                if read_count[0] <= 0 or encoded_count[0] != read_count[0]:
                    raise RuntimeError(
                        f"视频超分输出不完整（疑似缺帧）：预期 {read_count[0]} 帧，实际编码 {encoded_count[0]} 帧"
                    )

                elapsed = max(0.01, time.perf_counter() - t0)
                avg_fps = encoded_count[0] / elapsed
                if progress_cb:
                    progress_cb(100.0, f"完成 ({out_w}×{out_h} · {elapsed:.1f}s · 平均 {avg_fps:.1f} fps · {engine_tag})")
                return engine_tag
        except BaseException:
            stop_event.set()
            drain_queue(ready_q, on_drop=_drop_batch_dirs)
            drain_queue(encode_q, on_drop=_drop_batch_dirs)
            terminate_process_safely(proc)
            raise
        finally:
            stop_event.set()
            drain_queue(ready_q, on_drop=_drop_batch_dirs)
            drain_queue(encode_q, on_drop=_drop_batch_dirs)
            if t_stage1 is not None and t_stage1.is_alive():
                t_stage1.join(timeout=3.0)
            if t_stage3 is not None and t_stage3.is_alive():
                t_stage3.join(timeout=3.0)
            terminate_process_safely(proc)
            if stderr_drainer is not None:
                stderr_drainer.join(timeout=1.0)
            shutil.rmtree(tmp_root, ignore_errors=True)
