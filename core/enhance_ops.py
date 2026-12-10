"""新一代照片 / 视频双轨 AI 画质与分辨率增强引擎（ONNX Runtime DirectML / CUDA / CPU）。

核心特性：
1. 照片与视频彻底分轨，全面淘汰老旧 2021 Real-ESRGAN：
   - 照片端（极致画质优先）：
     * nomos2-hq-dat2：2024–2025 DAT-2 双聚合 Transformer，毛发/建筑/人像极度自然，杜绝塑料油画感
     * purephoto-realplksr：2025 RealPLKSR 大卷积核实拍模型，清晰锐利且速度快约 5 倍
     * realwebphoto-v4-dat2：DAT-2 压图专修模型，专治微信/网页重压缩与轻微失焦
   - 视频端（画质与速度最佳均衡）：
     * nomos8k-span：NTIRE 2024 高效超分冠军 SPAN（仅 1.72 MB），实拍稳重无假纹
     * span-x2-fast：原生 2x 轻量化 SPAN（仅 1.66 MB），长视频高速吞吐首选
     * clearreality-span：SPAN 清晰线条模型，适配 PPT / 板书 / 录屏 / 动漫
2. 内置「平坦区伪影守门员 (Flat-Region Artifact Guard)」：
   - 边缘、文字、毛发、门锁等真实结构区 100% 保留 AI 细节；
   - 光滑门板、白墙、纯色背景等低梯度区域一旦检测到异常周期高频网格，自动平滑压制回退，彻底根治“纱窗伪影”。
3. 全内存零临时 JPG 视频超分流水线：
   - 直接从 VideoFrameStream（VFR 同步 + HDR 正确色调映射）送入 GPU ONNX 推理并直通 FFmpeg 编码；
   - 无死锁队列 + 动态内存上限 + 严格完整帧数校验 + 原子发布，绝不截断短音轨视频尾部。
4. 支持自定义本地 .onnx 模型（自动适配动态/固定尺寸、FP32/FP16、NCHW/NHWC），预览与导出严格共用同一引擎。
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .atomic_io import normalize_path_key, staged_output_path
from .hardware import (
    CREATE_NO_WINDOW,
    HardwareSettings,
    detect_hardware,
    resolve_video_encoder,
)
from .integrity import SUPERRES_DIR, verify_superres_model_integrity
from .media_info import imread_unicode, imwrite_unicode, probe_media
from .video_io import (
    StderrDrainer,
    VideoFrameStream,
    build_color_metadata_args,
    drain_queue,
    get_with_abort,
    put_with_abort,
    resolve_container_video_codec,
    select_container_audio_args,
    terminate_process_safely,
)

ProgressCallback = Callable[[float, str], None]

DEFAULT_PHOTO_MODEL = "nomos2-hq-dat2"
DEFAULT_VIDEO_MODEL = "nomos8k-span"

# 旧版模型名向后兼容映射（防止历史配置或任务链参数失效）
LEGACY_MODEL_ALIASES: Dict[str, str] = {
    "realesrgan-x4plus": DEFAULT_PHOTO_MODEL,
    "realesr-animevideov3": DEFAULT_VIDEO_MODEL,
    "realesrgan-x4plus-anime": "clearreality-span",
}

AI_MODELS: Dict[str, Dict[str, object]] = {
    # ---------- 照片端（最高画质优先） ----------
    "nomos2-hq-dat2": {
        "label": "旗舰照片重塑 (Nomos2 HQ · DAT-2 Transformer)",
        "desc": "2024–2025 双聚合 Transformer，毛发、纹理与光影最接近实拍（首次加载需编译计算图约 30~60s）",
        "filename": "4xNomos2_hq_dat2_fp32.onnx",
        "media_kind": "photo",
        "native_scale": 4,
        "tile_size": 128,
        "overlap": 16,
    },
    "purephoto-realplksr": {
        "label": "高速照片精修 (PurePhoto · RealPLKSR)",
        "desc": "2025 大卷积核实拍架构，冷启动仅 <1s 且快约 5 倍，质感锐利干净，适合日常修图与批量导出",
        "filename": "4xPurePhoto-RealPLSKR.onnx",
        "media_kind": "photo",
        "native_scale": 4,
        "tile_size": 192,
        "overlap": 16,
    },
    "realwebphoto-v4-dat2": {
        "label": "网图 / 压图专修 (RealWebPhoto v4 · DAT-2)",
        "desc": "专治微信传输、网页二次压缩导致的模糊与块状伪影（首次加载需编译计算图约 30~60s）",
        "filename": "4xRealWebPhoto_v4_dat2_fp32_opset17.onnx",
        "media_kind": "photo",
        "native_scale": 4,
        "tile_size": 128,
        "overlap": 16,
    },
    # ---------- 视频端（速度与画质最均衡） ----------
    "nomos8k-span": {
        "label": "视频均衡高清 (Nomos8k · SPAN NTIRE24)",
        "desc": "NTIRE 2024 冠军轻量化架构（仅 1.7 MB），实拍视频清晰自然、速度快且不起假纹",
        "filename": "4xNomos8k_span_otf_weak_fp32_opset17.onnx",
        "media_kind": "video",
        "native_scale": 4,
        "tile_size": 384,
        "overlap": 16,
    },
    "span-x2-fast": {
        "label": "长视频极速 2x (SPAN 2x-ch48)",
        "desc": "原生 2x 极速轻量化模型（仅 1.66 MB），720p→1440p / 1080p→4K 吞吐最高且零假纹",
        "filename": "2x-spanx2-ch48.onnx",
        "media_kind": "video",
        "native_scale": 2,
        "tile_size": 512,
        "overlap": 16,
    },
    "clearreality-span": {
        "label": "文字 / PPT / 线条清晰化 (ClearReality · SPAN)",
        "desc": "轻量高速 SPAN 架构，专为板书、PPT、录屏界面与清晰线条优化，边缘干净利落",
        "filename": "4x-ClearRealityV1-fp32-opset17.onnx",
        "media_kind": "video",
        "native_scale": 4,
        "tile_size": 384,
        "overlap": 16,
    },
}


def resolve_model_key(model_name: str, media_type: str = "image") -> str:
    """将模型名（含旧版兼容别名）解析为受支持的新一代模型键。"""
    key = LEGACY_MODEL_ALIASES.get(model_name, model_name)
    if key in AI_MODELS:
        return key
    return DEFAULT_VIDEO_MODEL if media_type == "video" else DEFAULT_PHOTO_MODEL


def get_models_for_media(media_type: str) -> List[Tuple[str, Dict[str, object]]]:
    """按媒体类型返回优先排序的模型列表（当前媒体类型专属模型排在前面，其余也可按需选用）。"""
    want = "video" if media_type == "video" else "photo"
    primary = [(k, v) for k, v in AI_MODELS.items() if v.get("media_kind") == want]
    secondary = [(k, v) for k, v in AI_MODELS.items() if v.get("media_kind") != want]
    return primary + secondary


def get_builtin_model_path(model_name: str, media_type: str = "image") -> Path:
    key = resolve_model_key(model_name, media_type=media_type)
    fname = str(AI_MODELS[key]["filename"])
    return SUPERRES_DIR / fname


def is_superres_model_available(model_name: Optional[str] = None, media_type: str = "image") -> bool:
    """检查指定或任意一款官方新一代 ONNX 超分模型是否已下载并通过 SHA-256 校验。"""
    if model_name is not None:
        p = get_builtin_model_path(model_name, media_type=media_type)
        return p.is_file() and verify_superres_model_integrity(p, raise_on_error=False)
    for k in AI_MODELS:
        p = get_builtin_model_path(k)
        if p.is_file() and verify_superres_model_integrity(p, raise_on_error=False):
            return True
    return False


def detect_onnx_acceleration_summary() -> Tuple[str, bool]:
    """探测当前 ONNX Runtime 可用推理后端，返回 (可读说明, 是否具备 GPU 加速)。"""
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            return "ONNX Runtime · NVIDIA CUDA GPU 加速", True
        if "DmlExecutionProvider" in providers:
            return "ONNX Runtime · Windows DirectML GPU 加速", True
        return "ONNX Runtime · CPU 多核模式（安装 onnxruntime-directml 可开启全系 GPU 加速）", False
    except Exception:
        return "未检测到 onnxruntime（将使用 Lanczos4 兜底）", False


@dataclass
class EnhanceParams:
    """新一代照片 / 视频 AI 画质与分辨率增强参数。"""

    # 内置新一代模型键（照片默认 nomos2-hq-dat2；视频默认 nomos8k-span）
    model_name: str = DEFAULT_PHOTO_MODEL
    # 目标输出倍率: 1.0 (原分辨率超采样修复) | 2.0 | 3.0 | 4.0
    scale_factor: float = 2.0
    # AI 细节融合强度: 0.3 ~ 1.0（1.0 = 纯 AI 输出；0.8~0.92 保留更多原始自然胶片感）
    ai_blend: float = 1.0
    # 平坦区伪影守门员强度: 0.0 (关闭) ~ 1.0 (强抑制门板/白墙周期网纹伪影，推荐 0.65)
    artifact_guard: float = 0.65
    # 兼容保留字段（DirectML/CUDA 设备编号）
    gpu_id: int = 0
    # 可选：导入自定义本地 .onnx 超分模型
    onnx_model_path: str = ""
    # 输出配置
    output_format: str = "png"
    image_quality: int = 95
    video_codec: str = "h264"
    quality_crf: int = 18
    audio_mode: str = "copy"


def _static_positive_int(dim: object) -> Optional[int]:
    if isinstance(dim, int) and dim > 0:
        return int(dim)
    return None


_ONNX_RUNNER_CACHE: Dict[Tuple[object, ...], "OnnxSuperResRunner"] = {}
_ONNX_CACHE_LOCK = threading.Lock()
# 目标输出总像素安全上限（采用目标分辨率分块累加 + 大图行条带归约，140 MP 仅需约 420 MB uint8 内存）
MAX_ONNX_OUTPUT_PIXELS = 140_000_000
STRIP_REDUCE_THRESHOLD_PIXELS = 12_000_000  # 超过 12 MP 自动启用行条带归约，严控高分辨率+并发峰值内存


def get_cached_onnx_runner(
    model_path: str,
    verify_builtin: bool = False,
    known_scale: Optional[int] = None,
) -> "OnnxSuperResRunner":
    """按文件真实大小写身份、设备/inode、大小及修改时间纳秒级精确缓存 ONNX Session（替换模型立即生效）。"""
    p = Path(model_path).resolve()
    if verify_builtin:
        verify_superres_model_integrity(p, raise_on_error=True)
    if not p.is_file():
        raise FileNotFoundError(f"找不到 ONNX 超分模型文件: {p}")
    st = p.stat()
    key: Tuple[object, ...] = (
        normalize_path_key(p),
        int(getattr(st, "st_dev", 0)),
        int(getattr(st, "st_ino", 0)),
        int(st.st_size),
        int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
        int(known_scale) if known_scale is not None else None,
    )
    with _ONNX_CACHE_LOCK:
        cached = _ONNX_RUNNER_CACHE.get(key)
        if cached is not None:
            return cached
        runner = OnnxSuperResRunner(str(p), known_scale=known_scale)
        _ONNX_RUNNER_CACHE[key] = runner
        return runner


def validate_onnx_superres_model(
    model_path: str,
    scale_factor: Optional[float] = None,
) -> Tuple[bool, str]:
    """入队/运行前契约校验：提前拒绝多输入模型、非 4D 张量、非 RGB 通道或无效固定尺寸/倍率模型。"""
    p = Path(str(model_path).strip())
    if not str(model_path).strip():
        return False, "请先选择自定义 .onnx 模型文件。"
    if not p.is_file() or p.suffix.lower() != ".onnx":
        return False, f"无效的自定义 ONNX 模型路径: {p}"
    try:
        runner = get_cached_onnx_runner(str(p), verify_builtin=False)
        fixed_txt = (
            f"固定块 {runner.fixed_w}×{runner.fixed_h}"
            if (runner.fixed_w or runner.fixed_h)
            else "动态尺寸"
        )
        if scale_factor is not None and float(scale_factor) > float(runner.model_scale) * 2.0 + 0.5:
            return (
                True,
                f"模型契约有效（{runner.layout} / {fixed_txt} / 模型原生 {runner.model_scale}x · {runner.provider_label}），注意目标倍率 {scale_factor:g}x 远高于原生倍率。",
            )
        return True, f"模型校验通过：{runner.layout} · {fixed_txt} · 原生 {runner.model_scale}x · {runner.provider_label}"
    except Exception as exc:
        return False, str(exc)


class OnnxSuperResRunner:
    """通用新一代 ONNX 超分模型分块推理器（DirectML / CUDA / CPU 自动加速，支持动态/固定尺寸、FP32/FP16、NCHW/NHWC）。"""

    def __init__(self, model_path: str, known_scale: Optional[int] = None) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self._infer_lock = threading.Lock()
        available = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in available]
        opts = ort.SessionOptions()
        # EXTENDED 兼顾高效算子融合与快速冷启动，避免大型 DAT-2 图在全量编译上卡顿十余秒
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        if "DmlExecutionProvider" in preferred:
            # 微软 DirectML 官方要求：关闭 mem_pattern 并采用顺序执行模式，避免动态分块尺寸下显存异常
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        try:
            self.session = ort.InferenceSession(model_path, sess_options=opts, providers=preferred or ["CPUExecutionProvider"])
        except Exception:
            # GPU Provider 创建失败时平滑回退 CPU，确保任何机器可用
            cpu_opts = ort.SessionOptions()
            cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            self.session = ort.InferenceSession(model_path, sess_options=cpu_opts, providers=["CPUExecutionProvider"])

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

        if known_scale is not None and int(known_scale) >= 1:
            self.model_scale = int(known_scale)
        else:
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

    def _run_session(self, inp: np.ndarray) -> np.ndarray:
        """线程安全地执行一次 ONNX 前向推理（防止 DirectML/CUDA 多线程并发竞争同一 Session）。"""
        with self._infer_lock:
            return self.session.run([self.output_name], {self.input_name: inp})[0]

    def _probe_scale(self, out_shape_meta: object) -> int:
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
                out = self._run_session(inp)
                out_w = out.shape[2] if self.layout == "NHWC" else out.shape[3]
                return max(1, int(round(float(out_w) / float(pw))))
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"无法探测 ONNX 模型输入尺寸与缩放倍率: {last_exc}")

    def _infer_tile_rgb(self, tile_rgb: np.ndarray, tile_h: int, tile_w: int) -> np.ndarray:
        """对单个 RGB [0,1] 分块执行 ONNX 推理。

        当后端为 DirectML 或模型具有固定输入宽高时，统一填充至 `(tile_h, tile_w)`，
        彻底消除图像边缘变尺寸分块触发 DirectML 执行图重编译的性能惩罚。
        """
        sc = self.model_scale
        valid_h, valid_w = tile_rgb.shape[:2]
        is_dml = self.active_provider == "DmlExecutionProvider"
        pad_b = max(0, tile_h - valid_h) if (self.fixed_h is not None or is_dml) else 0
        pad_r = max(0, tile_w - valid_w) if (self.fixed_w is not None or is_dml) else 0
        if pad_b > 0 or pad_r > 0:
            # 尺寸<=1px 或超出一倍时反射边界可能越界，回退 BORDER_REPLICATE
            bmode = (
                cv2.BORDER_REPLICATE
                if (valid_h <= 1 or valid_w <= 1 or pad_b >= valid_h or pad_r >= valid_w)
                else cv2.BORDER_REFLECT_101
            )
            tile_in = cv2.copyMakeBorder(tile_rgb, 0, pad_b, 0, pad_r, borderType=bmode)
        else:
            tile_in = tile_rgb

        try:
            inp = self._make_tensor(tile_in)
            pred_full = self._extract_hwc(self._run_session(inp))
        except Exception:
            # 部分窗口注意力 Transformer（如自定义 DAT/Swin ONNX）要求宽高为 16 倍数，自动反射补齐重试
            if self.fixed_h is not None or self.fixed_w is not None:
                raise
            cur_h, cur_w = tile_in.shape[:2]
            ph = ((cur_h + 15) // 16) * 16 - cur_h
            pw = ((cur_w + 15) // 16) * 16 - cur_w
            if ph == 0 and pw == 0:
                raise
            bmode2 = (
                cv2.BORDER_REPLICATE
                if (cur_h <= 1 or cur_w <= 1 or ph >= cur_h or pw >= cur_w)
                else cv2.BORDER_REFLECT_101
            )
            padded = cv2.copyMakeBorder(tile_in, 0, ph, 0, pw, borderType=bmode2)
            pred_full = self._extract_hwc(self._run_session(self._make_tensor(padded)))

        return pred_full[: valid_h * sc, : valid_w * sc]

    def upscale(
        self,
        img_bgr: np.ndarray,
        tile_size: int = 256,
        overlap: int = 16,
        cancel_event: Optional[threading.Event] = None,
        target_size: Optional[Tuple[int, int]] = None,
        tile_progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """执行分块 ONNX 超分，支持直接按目标分辨率拼接 + 大图行条带内存归约 + 实时分块进度回报。"""
        h, w = img_bgr.shape[:2]
        sc = self.model_scale
        if target_size is not None:
            out_w = max(2, int(target_size[0]))
            out_h = max(2, int(target_size[1]))
        else:
            out_w, out_h = w * sc, h * sc

        if out_h * out_w > MAX_ONNX_OUTPUT_PIXELS:
            raise ValueError(
                f"ONNX 超分目标分辨率 {out_w}×{out_h}（{out_w * out_h / 1e6:.1f} MP）超出内存安全上限"
                f"（{MAX_ONNX_OUTPUT_PIXELS / 1e6:.0f} MP），请先缩小源图或降低倍率。"
            )

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tile_h = self.fixed_h if self.fixed_h is not None else tile_size
        tile_w = self.fixed_w if self.fixed_w is not None else tile_size

        # 整图可一次放入单分块且无固定尺寸填充需求时，直接一次前向，零拼接开销
        if self.fixed_h is None and self.fixed_w is None and h <= tile_h and w <= tile_w:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("任务已取消")
            pred = self._infer_tile_rgb(rgb, tile_h, tile_w)
            if pred.shape[1] != out_w or pred.shape[0] != out_h:
                interp = cv2.INTER_AREA if out_w < pred.shape[1] else cv2.INTER_LANCZOS4
                pred = cv2.resize(pred, (out_w, out_h), interpolation=interp)
            if tile_progress_cb is not None:
                tile_progress_cb(1, 1)
            return cv2.cvtColor((np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        ov_y = min(overlap, max(0, tile_h // 4))
        ov_x = min(overlap, max(0, tile_w // 4))
        step_y = max(1, tile_h - ov_y * 2)
        step_x = max(1, tile_w - ov_x * 2)

        # 预计算去重后的行列切片，避免末尾重复计算同一块
        def _build_ranges(length: int, tile_len: int, step: int) -> List[Tuple[int, int]]:
            ranges: List[Tuple[int, int]] = []
            for start in range(0, length, step):
                end = min(length, start + tile_len)
                eff_start = max(0, end - tile_len)
                if not ranges or ranges[-1] != (eff_start, end):
                    ranges.append((eff_start, end))
                if end >= length:
                    break
            return ranges

        y_ranges = _build_ranges(h, tile_h, step_y)
        x_ranges = _build_ranges(w, tile_w, step_x)
        total_tiles = len(y_ranges) * len(x_ranges)
        done_tiles = 0

        scale_y = out_h / float(h)
        scale_x = out_w / float(w)

        def _map_span(s0: int, s1: int, total_src: int, total_dst: int, ratio: float) -> Tuple[int, int]:
            d0 = 0 if s0 == 0 else int(round(s0 * ratio))
            d1 = total_dst if s1 >= total_src else int(round(s1 * ratio))
            d0 = max(0, min(total_dst - 1, d0))
            d1 = max(d0 + 1, min(total_dst, d1))
            return d0, d1

        row_spans = [_map_span(y0, y1, h, out_h, scale_y) for (y0, y1) in y_ranges]
        col_spans = [_map_span(x0, x1, w, out_w, scale_x) for (x0, x1) in x_ranges]

        use_strip = (out_h * out_w) > STRIP_REDUCE_THRESHOLD_PIXELS
        if not use_strip:
            acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
            weight = np.zeros((out_h, out_w, 1), dtype=np.float32)
            for (y0_eff, y1), (oy0, oy1) in zip(y_ranges, row_spans):
                th = oy1 - oy0
                wy = np.hanning(th + 2)[1:-1] if th > 4 else np.ones(th, dtype=np.float32)
                for (x0_eff, x1), (ox0, ox1) in zip(x_ranges, col_spans):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("任务已取消")
                    pred = self._infer_tile_rgb(rgb[y0_eff:y1, x0_eff:x1], tile_h, tile_w)
                    tw = ox1 - ox0
                    if pred.shape[0] != th or pred.shape[1] != tw:
                        interp = cv2.INTER_AREA if tw < pred.shape[1] else cv2.INTER_LANCZOS4
                        pred = cv2.resize(pred, (tw, th), interpolation=interp)
                    wx = np.hanning(tw + 2)[1:-1] if tw > 4 else np.ones(tw, dtype=np.float32)
                    w2d = (np.outer(wy, wx) + 0.05).astype(np.float32)[:, :, None]
                    acc[oy0:oy1, ox0:ox1] += pred * w2d
                    weight[oy0:oy1, ox0:ox1] += w2d
                    done_tiles += 1
                    if tile_progress_cb is not None:
                        tile_progress_cb(done_tiles, total_tiles)
            res = np.clip(acc / np.maximum(weight, 1e-6), 0.0, 1.0)
            return cv2.cvtColor((res * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # 超大目标图（> 24 MP）走滑动行条带归约：仅保留未完成重叠行的 float32 缓冲，省 80%+ 内存
        out_bgr = np.empty((out_h, out_w, 3), dtype=np.uint8)
        strip_y0 = 0
        strip_acc = np.zeros((0, out_w, 3), dtype=np.float32)
        strip_wgt = np.zeros((0, out_w, 1), dtype=np.float32)

        for ri, ((y0_eff, y1), (oy0, oy1)) in enumerate(zip(y_ranges, row_spans)):
            # 扩展当前滑动条带底部以容纳本行输出 [oy0, oy1)
            cur_end = strip_y0 + strip_acc.shape[0]
            if oy1 > cur_end:
                add_rows = oy1 - cur_end
                strip_acc = np.concatenate([strip_acc, np.zeros((add_rows, out_w, 3), dtype=np.float32)], axis=0)
                strip_wgt = np.concatenate([strip_wgt, np.zeros((add_rows, out_w, 1), dtype=np.float32)], axis=0)

            th = oy1 - oy0
            wy = np.hanning(th + 2)[1:-1] if th > 4 else np.ones(th, dtype=np.float32)
            ly0, ly1 = oy0 - strip_y0, oy1 - strip_y0

            for (x0_eff, x1), (ox0, ox1) in zip(x_ranges, col_spans):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                pred = self._infer_tile_rgb(rgb[y0_eff:y1, x0_eff:x1], tile_h, tile_w)
                tw = ox1 - ox0
                if pred.shape[0] != th or pred.shape[1] != tw:
                    interp = cv2.INTER_AREA if tw < pred.shape[1] else cv2.INTER_LANCZOS4
                    pred = cv2.resize(pred, (tw, th), interpolation=interp)
                wx = np.hanning(tw + 2)[1:-1] if tw > 4 else np.ones(tw, dtype=np.float32)
                w2d = (np.outer(wy, wx) + 0.05).astype(np.float32)[:, :, None]
                strip_acc[ly0:ly1, ox0:ox1] += pred * w2d
                strip_wgt[ly0:ly1, ox0:ox1] += w2d
                done_tiles += 1
                if tile_progress_cb is not None:
                    tile_progress_cb(done_tiles, total_tiles)

            # 下一行起始 oy0 之前的行不再被任何后续分块写入，立即归约成 uint8 释放 float32 内存
            finalize_to = row_spans[ri + 1][0] if (ri + 1 < len(row_spans)) else out_h
            if finalize_to > strip_y0:
                n_commit = finalize_to - strip_y0
                part_rgb = np.clip(
                    strip_acc[:n_commit] / np.maximum(strip_wgt[:n_commit], 1e-6), 0.0, 1.0
                )
                out_bgr[strip_y0:finalize_to] = cv2.cvtColor(
                    (part_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR
                )
                strip_acc = strip_acc[n_commit:]
                strip_wgt = strip_wgt[n_commit:]
                strip_y0 = finalize_to

        return out_bgr


def apply_flat_region_artifact_guard(
    base_up_bgr: np.ndarray,
    ai_out_bgr: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    """平坦区周期网纹 / 幻觉守门员（Flat-Region Artifact Guard）。

    原理：
    1. 在原图双三次/Lanczos 放大基底 `base_up_bgr` 上计算真实边缘与纹理结构掩码；
       门锁、门缝、文字、毛发等原有清晰结构区域保持 100% AI 重建细节。
    2. 仅在原图本身平滑低梯度的区域（如光滑门板、白墙、纯色背景）监测 AI 输出的局部高频拉普拉斯能量：
       若 AI 在光滑区突然凭空制造出异常高频网格（高频增量远超原图物理合理范围），
       则按 `strength` 平滑压制回退到无网格保真基底，彻底根除“纱窗/编织网”错纹。
    """
    s = float(max(0.0, min(1.0, strength)))
    if s <= 1e-3:
        return ai_out_bgr

    g_base = cv2.cvtColor(base_up_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_ai = cv2.cvtColor(ai_out_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. 计算原图真实结构梯度（Sobel 幅值）并做轻微膨胀，保护所有真实边缘与文字
    gx = cv2.Sobel(g_base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_base, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_smooth = cv2.GaussianBlur(grad, (0, 0), 2.2)
    # 梯度 >= 24 视为真实结构区（flat_weight -> 0），梯度 <= 6 视为平坦区（flat_weight -> 1）
    flat_weight = np.clip((22.0 - grad_smooth) / 16.0, 0.0, 1.0)

    # 2. 对比局部高频能量（3x3 Laplacian 绝对值的局部均值）
    lap_base = np.abs(cv2.Laplacian(g_base, cv2.CV_32F, ksize=3))
    lap_ai = np.abs(cv2.Laplacian(g_ai, cv2.CV_32F, ksize=3))
    hf_base = cv2.blur(lap_base, (11, 11))
    hf_ai = cv2.blur(lap_ai, (11, 11))

    # 当 AI 在平坦区生成的高频能量显著超出原图时判定为周期网纹/幻觉异常
    excess = hf_ai - np.maximum(2.8, hf_base * 2.2 + 1.5)
    anomaly = np.clip(excess / 8.0, 0.0, 1.0)
    suppress = cv2.GaussianBlur(flat_weight * anomaly * s, (0, 0), 2.5)[:, :, None]

    if float(suppress.max()) <= 1e-3:
        return ai_out_bgr

    # 用轻度保边平滑的 AI 低频基底混合原图基底，既消除网纹又不丢失 AI 的自然降噪效果
    ai_smooth = cv2.GaussianBlur(ai_out_bgr, (0, 0), 1.4)
    clean_fallback = cv2.addWeighted(ai_smooth, 0.55, base_up_bgr, 0.45, 0)
    out = ai_out_bgr.astype(np.float32) * (1.0 - suppress) + clean_fallback.astype(np.float32) * suppress
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _compute_target_size(w: int, h: int, scale_factor: float, ensure_even_size: bool = False) -> Tuple[int, int]:
    """统一计算目标输出宽高（限制倍率在 1.0~4.0，并按需对齐偶数尺寸）。"""
    sc = max(1.0, min(4.0, float(scale_factor)))
    target_w = max(2, int(round(w * sc)))
    target_h = max(2, int(round(h * sc)))
    if ensure_even_size:
        target_w -= target_w % 2
        target_h -= target_h % 2
    return max(2, target_w), max(2, target_h)


def _finalize_scale_and_blend(
    orig_bgr: np.ndarray,
    ai_bgr: np.ndarray,
    scale_factor: float,
    ai_blend: float,
    artifact_guard: float = 0.65,
    ensure_even_size: bool = False,
) -> np.ndarray:
    """将 AI 超分重建图精准重采样至目标倍率，执行平坦区伪影守门员与自然融合。"""
    h, w = orig_bgr.shape[:2]
    target_w, target_h = _compute_target_size(w, h, scale_factor, ensure_even_size=ensure_even_size)

    if ai_bgr.shape[1] != target_w or ai_bgr.shape[0] != target_h:
        interp = cv2.INTER_AREA if (target_w < ai_bgr.shape[1]) else cv2.INTER_LANCZOS4
        ai_out = cv2.resize(ai_bgr, (target_w, target_h), interpolation=interp)
    else:
        ai_out = ai_bgr

    guard = max(0.0, min(1.0, float(artifact_guard)))
    blend = max(0.0, min(1.0, float(ai_blend)))
    if guard > 1e-3 or blend < 0.995:
        if target_w == w and target_h == h:
            base_up = orig_bgr
        else:
            base_up = cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        if guard > 1e-3:
            ai_out = apply_flat_region_artifact_guard(base_up, ai_out, strength=guard)
        if blend < 0.995:
            ai_out = cv2.addWeighted(ai_out, blend, base_up, 1.0 - blend, 0)

    return ai_out


def _resolve_runner_and_tile(
    params: EnhanceParams,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    media_type: str = "image",
) -> Tuple[Optional[OnnxSuperResRunner], str, int, int]:
    """统一引擎解析入口（预览与导出 100% 走同一解析逻辑）。"""
    if onnx_runner is not None:
        return onnx_runner, f"{onnx_runner.provider_label} (x{onnx_runner.model_scale})", 256, 16

    if params.onnx_model_path:
        custom_p = Path(params.onnx_model_path)
        if not custom_p.is_file():
            raise FileNotFoundError(f"自定义 ONNX 模型文件不存在: {params.onnx_model_path}")
        runner = get_cached_onnx_runner(str(custom_p), verify_builtin=False)
        return runner, f"{runner.provider_label} ({custom_p.stem})", 256, 16

    mkey = resolve_model_key(params.model_name, media_type=media_type)
    meta = AI_MODELS[mkey]
    builtin_p = get_builtin_model_path(mkey, media_type=media_type)
    if builtin_p.is_file():
        # 内置模型强制校验 SHA-256，并传入已知原生倍率跳过冷启动无意义 dummy 推理
        known_sc = int(meta.get("native_scale", 4))
        runner = get_cached_onnx_runner(str(builtin_p), verify_builtin=True, known_scale=known_sc)
        tile_sz = int(meta.get("tile_size", 256))
        overlap = int(meta.get("overlap", 16))
        return runner, f"{runner.provider_label} ({mkey})", tile_sz, overlap

    return None, "Lanczos4 插值兜底（请运行 python setup_engines.py 下载新一代模型）", 256, 16


def enhance_frame_raw_with_engine(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
    media_type: Optional[str] = None,
    tile_progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """执行新一代 AI 超分，同时返回 (原始 AI 目标分辨率输出, 后处理最终图, 引擎标签)，供交互预览零延迟调参。"""
    eff_media = media_type or ("video" if fast_video_mode else "image")
    runner, engine_label, tile_sz, overlap = _resolve_runner_and_tile(
        params, onnx_runner=onnx_runner, media_type=eff_media
    )

    h, w = img_bgr.shape[:2]
    tw, th = _compute_target_size(w, h, params.scale_factor, ensure_even_size=ensure_even_size)

    if runner is not None:
        ai_raw = runner.upscale(
            img_bgr,
            tile_size=tile_sz,
            overlap=overlap,
            cancel_event=cancel_event,
            target_size=(tw, th),
            tile_progress_cb=tile_progress_cb,
        )
        out = _finalize_scale_and_blend(
            img_bgr,
            ai_raw,
            params.scale_factor,
            params.ai_blend,
            artifact_guard=params.artifact_guard,
            ensure_even_size=ensure_even_size,
        )
        return ai_raw, out, engine_label

    # 仅在本地模型尚未下载且未指定自定义模型时兜底，并如实汇报为 Lanczos4
    out = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    if tile_progress_cb is not None:
        tile_progress_cb(1, 1)
    return out, out, engine_label


def enhance_frame_with_engine(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    use_opencl: bool = True,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
    media_type: Optional[str] = None,
    tile_progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[np.ndarray, str]:
    """对单张图像/单帧执行新一代 AI 神经网络超分并返回 (结果图, 实际使用的引擎标签)。"""
    _, out, engine_label = enhance_frame_raw_with_engine(
        img_bgr,
        params,
        onnx_runner=onnx_runner,
        ensure_even_size=ensure_even_size,
        fast_video_mode=fast_video_mode,
        cancel_event=cancel_event,
        media_type=media_type,
        tile_progress_cb=tile_progress_cb,
    )
    return out, engine_label


def enhance_frame(
    img_bgr: np.ndarray,
    params: EnhanceParams,
    use_opencl: bool = True,
    onnx_runner: Optional[OnnxSuperResRunner] = None,
    ensure_even_size: bool = False,
    fast_video_mode: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> np.ndarray:
    """对单张图像/单帧执行 AI 神经网络超分与画质重建。"""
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
    """照片新一代 AI 超分与画质重塑入口（保留 Alpha 透明通道、分块实时进度、平坦区反网纹、原子输出）。"""
    t0 = time.perf_counter()
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    if progress_cb:
        progress_cb(8.0, "读取原图...")
    img = imread_unicode(input_path, preserve_alpha=True)
    alpha_ch: Optional[np.ndarray] = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha_ch = img[:, :, 3]
        bgr_in = img[:, :, :3]
    else:
        bgr_in = img

    if progress_cb:
        progress_cb(16.0, f"加载新一代照片 AI 模型 ({params.model_name})...")

    t_infer = time.perf_counter()
    last_rep = [0.0]

    def _on_tile(done: int, total: int) -> None:
        if not progress_cb:
            return
        now = time.perf_counter()
        if done < total and (now - last_rep[0] < 0.20):
            return
        last_rep[0] = now
        frac = done / max(1, total)
        pct = 18.0 + frac * 68.0
        elapsed = max(0.05, now - t_infer)
        if done > 0 and done < total:
            eta = elapsed * (total - done) / done
            eta_txt = f" · 预计剩余 {eta:.0f}s" if eta >= 1.5 else ""
        else:
            eta_txt = ""
        progress_cb(pct, f"AI 超分推理中 ({done}/{total} 块{eta_txt})")

    out_bgr, engine_label = enhance_frame_with_engine(
        bgr_in,
        params,
        ensure_even_size=False,
        cancel_event=cancel_event,
        media_type="image",
        tile_progress_cb=_on_tile,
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
        progress_cb(90.0, "原子保存 AI 超清图像...")
    with staged_output_path(output_path) as staged_out:
        imwrite_unicode(staged_out, out_img, quality=params.image_quality)

    dt = max(0.01, time.perf_counter() - t0)
    oh, ow = out_img.shape[:2]
    if progress_cb:
        progress_cb(100.0, f"完成 ({ow}×{oh} · {dt:.2f}s · {engine_label})")
    return engine_label


def _select_video_enhance_audio_args(input_path: str, output_format: str, audio_mode: str) -> List[str]:
    """根据输入封装与目标容器安全选择音频参数，防止 WebM/AVI 等跨容器 -c:a copy 封装崩溃。"""
    return select_container_audio_args(input_path, output_format, audio_mode, audio_bitrate="192k")


def compute_adaptive_enhance_batch_size(
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    mem_budget_bytes: int = 192 * 1024 * 1024,
) -> int:
    """按队列同时驻留的输入帧+输出帧真实总字节数动态计算队列深度，严控 4K/8K 内存峰值。"""
    pair_bytes = max(1, (int(src_w) * int(src_h) + int(out_w) * int(out_h)) * 3)
    by_mem = mem_budget_bytes // pair_bytes
    return int(max(2, min(12, by_mem)))


def process_video_enhance(
    input_path: str,
    output_path: str,
    params: EnhanceParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """视频新一代 AI 神经网络超分管线（全内存零临时 JPG 流水线 + SPAN GPU 推理 + 无死锁队列 + 原子发布）。"""
    caps = detect_hardware()
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    info = probe_media(input_path)
    runner, runner_label, tile_sz, overlap = _resolve_runner_and_tile(params, media_type="video")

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
        out_w, out_h = _compute_target_size(src_w, src_h, scale, ensure_even_size=True)

        eff_codec = resolve_container_video_codec(params.output_format, params.video_codec)
        enc = resolve_video_encoder(eff_codec, caps, hw_settings, quality_crf=params.quality_crf)
        color_args = build_color_metadata_args(info, preserve_hdr=False)
        engine_tag = f"{runner_label} + {enc['label']}"

        queue_depth = compute_adaptive_enhance_batch_size(src_w, src_h, out_w, out_h)
        frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=queue_depth)
        out_q_depth = max(2, min(4, queue_depth))
        out_q: "queue.Queue[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]" = queue.Queue(maxsize=out_q_depth)
        stop_event = threading.Event()
        err_lock = threading.Lock()
        reader_err: List[BaseException] = []
        worker_err: List[BaseException] = []
        read_count = [0]
        encoded_count = [0]

        def _is_aborted() -> bool:
            return stop_event.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _reader_worker() -> None:
            try:
                while not _is_aborted():
                    ok, fr = stream.read()
                    if not ok or fr is None:
                        break
                    read_count[0] += 1
                    if not put_with_abort(frame_q, fr, _is_aborted):
                        break
            except BaseException as exc:
                with err_lock:
                    reader_err.append(exc)
                stop_event.set()
            finally:
                put_with_abort(frame_q, None, _is_aborted)

        t0 = time.perf_counter()
        last_report = [t0]
        proc: Optional[subprocess.Popen] = None
        stderr_drainer: Optional[StderrDrainer] = None
        reader_thread = threading.Thread(target=_reader_worker, daemon=True)

        def _writer_worker(active_proc: subprocess.Popen) -> None:
            assert active_proc.stdin is not None
            try:
                while True:
                    got_o, item = get_with_abort(out_q, _is_aborted)
                    if not got_o or item is None:
                        break
                    fr_in, ai_raw = item
                    if ai_raw is not None:
                        out_fr = _finalize_scale_and_blend(
                            fr_in,
                            ai_raw,
                            scale,
                            params.ai_blend,
                            artifact_guard=params.artifact_guard,
                            ensure_even_size=True,
                        )
                    else:
                        out_fr = cv2.resize(fr_in, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

                    if out_fr.shape[1] != out_w or out_fr.shape[0] != out_h:
                        out_fr = cv2.resize(out_fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    if out_fr.shape != (out_h, out_w, 3) or out_fr.dtype != np.uint8:
                        raise RuntimeError(
                            f"超分帧尺寸/格式异常: 预期 {(out_h, out_w, 3)} uint8，实际 {out_fr.shape} {out_fr.dtype}"
                        )

                    try:
                        active_proc.stdin.write(memoryview(np.ascontiguousarray(out_fr)))
                    except (BrokenPipeError, OSError) as exc:
                        stop_event.set()
                        with err_lock:
                            worker_err.append(RuntimeError(f"视频超分编码器管道关闭: {exc}"))
                        break

                    encoded_count[0] += 1
                    now = time.perf_counter()
                    if progress_cb and (now - last_report[0] >= 0.20):
                        last_report[0] = now
                        pct = min(98.5, (encoded_count[0] / max(1, total_frames)) * 100.0) if total_frames > 0 else 50.0
                        spd = encoded_count[0] / max(0.05, now - t0)
                        progress_cb(pct, f"{engine_tag} · {spd:.1f} fps ({encoded_count[0]}/{total_frames or '?'} 帧)")
            except BaseException as exc:
                with err_lock:
                    worker_err.append(exc)
                stop_event.set()

        writer_thread: Optional[threading.Thread] = None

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
                fmt_low = params.output_format.lower()
                has_audio = params.audio_mode != "mute" and info.audio_state != "absent"
                has_subs = fmt_low == "mkv" and bool(info.has_subtitles)
                if has_audio or has_subs:
                    expected_dur = (total_frames / fps) if (total_frames > 0 and fps > 0) else info.duration_sec
                    if expected_dur > 0:
                        cmd += ["-t", f"{expected_dur:.3f}"]
                    cmd += ["-i", input_path, "-map", "0:v:0"]
                    if has_audio:
                        cmd += ["-map", "1:a?"]
                    if has_subs:
                        cmd += ["-map", "1:s?", "-c:s", "copy"]
                cmd += list(enc["args"])
                cmd += color_args
                if has_audio:
                    cmd += _select_video_enhance_audio_args(input_path, params.output_format, params.audio_mode)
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
                reader_thread.start()
                writer_thread = threading.Thread(target=_writer_worker, args=(proc,), daemon=True)
                writer_thread.start()

                while True:
                    if cancel_event and cancel_event.is_set():
                        stop_event.set()
                        raise InterruptedError("任务已取消")

                    got, fr = get_with_abort(frame_q, _is_aborted)
                    if not got or fr is None:
                        break

                    ai_raw = (
                        runner.upscale(
                            fr,
                            tile_size=tile_sz,
                            overlap=overlap,
                            cancel_event=cancel_event,
                            target_size=(out_w, out_h),
                        )
                        if runner is not None
                        else None
                    )
                    if not put_with_abort(out_q, (fr, ai_raw), _is_aborted):
                        break

                put_with_abort(out_q, None, _is_aborted)
                reader_thread.join(timeout=5.0)
                if writer_thread is not None:
                    while writer_thread.is_alive():
                        writer_thread.join(timeout=0.1)
                        if cancel_event and cancel_event.is_set():
                            stop_event.set()
                            break

                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                if reader_err:
                    raise reader_err[0]
                if worker_err:
                    # 若写入端报管道错，先等 FFmpeg 退出并提取明确 stderr
                    terminate_process_safely(proc)
                    stderr_msg_err = stderr_drainer.join(timeout=2.0) if stderr_drainer else ""
                    rc_err = proc.poll() if proc is not None else -1
                    if rc_err not in (0, None) and stderr_msg_err:
                        raise RuntimeError(f"AI 增强视频编码失败 (code={rc_err}): {stderr_msg_err[-400:]}")
                    raise worker_err[0]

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
            stream.abort()
            drain_queue(frame_q)
            drain_queue(out_q)
            terminate_process_safely(proc)
            raise
        finally:
            stop_event.set()
            stream.abort()
            drain_queue(frame_q)
            drain_queue(out_q)
            if reader_thread.is_alive():
                reader_thread.join(timeout=5.0)
            if writer_thread is not None and writer_thread.is_alive():
                writer_thread.join(timeout=3.0)
            terminate_process_safely(proc)
            if stderr_drainer is not None:
                stderr_drainer.join(timeout=1.0)
