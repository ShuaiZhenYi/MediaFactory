"""高性能图片处理引擎（OpenCV OpenCL GPU + 多核并行）。

支持：
- 常见格式转换（JPG / PNG / WebP / BMP / TIFF / ICO）
- 尺寸缩放与高质量压缩
- 旋转 / 翻转 / 色彩亮度对比度饱和度锐化 / 灰度
- 四点透视拉平（黑板/白板/文档）
- 智能镜头去畸变（固定参数或每张图自动诊断）
- 联合单次重映射（去畸变 + 四点透视 + 增强）
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .atomic_io import staged_output_path
from .hardware import HardwareSettings, apply_opencl_setting
from .media_info import extract_image_metadata, imread_unicode, imwrite_unicode
from .perspective import PerspectiveParams, enhance_board_image, warp_perspective_image
from .undistort import (
    UndistortParams,
    auto_estimate_distortion,
    build_combined_undistort_perspective_maps,
    diagnosis_to_params,
    undistort_image,
)

ProgressCallback = Callable[[float, str], None]


@dataclass
class ImageProcessOptions:
    """图片处理统一参数。"""

    output_format: str = "jpg"  # jpg / png / webp / bmp / tiff / ico
    quality: int = 92
    # 缩放模式: "none" | "percent" | "max_side" | "custom"
    resize_mode: str = "none"
    resize_percent: int = 100
    resize_max_side: int = 1920
    resize_width: int = 0
    resize_height: int = 0
    keep_aspect: bool = True
    # 旋转与翻转
    rotate_deg: int = 0  # 0 / 90 / 180 / 270
    flip_h: bool = False
    flip_v: bool = False
    # 色彩与画质
    brightness: int = 0       # -100 ~ 100
    contrast: float = 1.0     # 0.5 ~ 2.0
    saturation: float = 1.0   # 0.0 ~ 2.0
    sharpen: float = 0.0      # 0.0 ~ 2.0
    grayscale: bool = False
    # 高级视觉算子
    enable_undistort: bool = False
    auto_detect_undistort: bool = False
    undistort: Optional[UndistortParams] = None
    enable_perspective: bool = False
    perspective: Optional[PerspectiveParams] = None
    # 仅在未走透视内部增强时生效的独立增强模式
    board_enhance: str = "none"


def _apply_resize(img: np.ndarray, opt: ImageProcessOptions) -> np.ndarray:
    h, w = img.shape[:2]
    if opt.resize_mode == "none":
        return img

    new_w, new_h = w, h
    if opt.resize_mode == "percent":
        ratio = max(5, min(400, opt.resize_percent)) / 100.0
        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))
    elif opt.resize_mode == "max_side":
        limit = max(32, opt.resize_max_side)
        if max(w, h) > limit:
            ratio = limit / float(max(w, h))
            new_w = max(1, int(round(w * ratio)))
            new_h = max(1, int(round(h * ratio)))
    elif opt.resize_mode == "custom" and (opt.resize_width > 0 or opt.resize_height > 0):
        if opt.keep_aspect:
            if opt.resize_width > 0 and opt.resize_height > 0:
                ratio = min(opt.resize_width / w, opt.resize_height / h)
                new_w = max(1, int(round(w * ratio)))
                new_h = max(1, int(round(h * ratio)))
            elif opt.resize_width > 0:
                ratio = opt.resize_width / w
                new_w = opt.resize_width
                new_h = max(1, int(round(h * ratio)))
            else:
                ratio = opt.resize_height / h
                new_h = opt.resize_height
                new_w = max(1, int(round(w * ratio)))
        else:
            new_w = opt.resize_width if opt.resize_width > 0 else w
            new_h = opt.resize_height if opt.resize_height > 0 else h

    if new_w == w and new_h == h:
        return img
    interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def _apply_transform_and_color(img: np.ndarray, opt: ImageProcessOptions) -> np.ndarray:
    res = img
    if opt.rotate_deg == 90:
        res = cv2.rotate(res, cv2.ROTATE_90_CLOCKWISE)
    elif opt.rotate_deg == 180:
        res = cv2.rotate(res, cv2.ROTATE_180)
    elif opt.rotate_deg == 270:
        res = cv2.rotate(res, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if opt.flip_h and opt.flip_v:
        res = cv2.flip(res, -1)
    elif opt.flip_h:
        res = cv2.flip(res, 1)
    elif opt.flip_v:
        res = cv2.flip(res, 0)

    has_alpha = res.ndim == 3 and res.shape[2] == 4
    alpha = res[:, :, 3] if has_alpha else None
    bgr = res[:, :, :3] if has_alpha else res

    if opt.brightness != 0 or abs(opt.contrast - 1.0) > 1e-3:
        if bgr.dtype == np.uint8:
            # 预计算 256 项查找表替代全图 float32 计算：逐像素等价、无暗部反折，48MP 提速约 66 倍
            lut = np.clip(
                np.arange(256, dtype=np.float32) * float(opt.contrast) + float(opt.brightness),
                0.0,
                255.0,
            ).astype(np.uint8)
            bgr = cv2.LUT(bgr, lut)
        else:
            bgr = np.clip(
                bgr.astype(np.float32) * float(opt.contrast) + float(opt.brightness),
                0.0,
                255.0,
            ).astype(np.uint8)

    if opt.grayscale:
        if bgr.ndim == 2:
            pass
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif abs(opt.saturation - 1.0) > 1e-3 and bgr.ndim == 3:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * opt.saturation, 0, 255)
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if opt.sharpen > 1e-3:
        blur = cv2.GaussianBlur(bgr, (0, 0), 1.3)
        bgr = cv2.addWeighted(bgr, 1.0 + opt.sharpen, blur, -opt.sharpen, 0)

    if alpha is not None:
        return np.dstack([bgr, alpha])
    return bgr


def process_image_file(
    input_path: str,
    output_path: str,
    options: ImageProcessOptions,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """执行完整图片处理流水线，返回硬件加速引擎标签。"""
    t0 = time.perf_counter()
    use_ocl = apply_opencl_setting(hw_settings.use_opencl)
    engine_tag = "OpenCL GPU" if use_ocl else "CPU SIMD"

    def _emit(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    needs_8bit_ops = bool(
        options.enable_undistort
        or options.enable_perspective
        or (options.board_enhance and options.board_enhance != "none")
        or options.brightness != 0
        or abs(options.contrast - 1.0) > 1e-3
        or abs(options.saturation - 1.0) > 1e-3
        or options.sharpen > 1e-3
        or options.grayscale
    )

    _emit(10.0, f"读取图像 ({engine_tag})")
    src_meta = extract_image_metadata(input_path)
    img = imread_unicode(
        input_path,
        apply_exif_orientation=True,
        preserve_alpha=True,
        preserve_bitdepth=(not needs_8bit_ops),
        preserve_grayscale=True,
    )

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    # 决定去畸变参数（支持批量逐图三引擎 AI 自动检测；4通道 BGRA 或单通道灰度诊断时自动转换 BGR）
    u_params = options.undistort
    if options.enable_undistort and options.auto_detect_undistort:
        _emit(25.0, "GeoCalib AI + Lensfun 智能分析镜头畸变...")
        if img.ndim == 2:
            diag_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            diag_bgr = img[:, :, :3]
        else:
            diag_bgr = img
        diag = auto_estimate_distortion(diag_bgr, file_path=input_path)
        u_params = diagnosis_to_params(
            diag,
            auto_crop=u_params.auto_crop if u_params else True,
            ensure_even_size=False,
            include_upright=not options.enable_perspective,
            include_volume=not options.enable_perspective,
        )

    # 联合「去畸变 + 四点透视拉平」单次重映射优化路径（减少一次插值并加速；无畸变时直走原生透视变换）
    if options.enable_undistort and options.enable_perspective and u_params and options.perspective:
        if u_params.is_identity():
            _emit(45.0, f"四点透视拉平 ({engine_tag})")
            img = warp_perspective_image(img, options.perspective, use_opencl=use_ocl)
        else:
            _emit(45.0, f"融合重映射: 去畸变+透视拉平 ({engine_tag})")
            mx, my, _ = build_combined_undistort_perspective_maps(
                img.shape[:2],
                u_params,
                options.perspective,
                points_in_undistorted_space=True,
            )
            if use_ocl:
                img = cv2.remap(cv2.UMat(img), cv2.UMat(mx), cv2.UMat(my), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).get()
            else:
                img = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            img = enhance_board_image(img, options.perspective.enhance_mode)
    else:
        if options.enable_undistort and u_params is not None:
            _emit(40.0, f"执行镜头去畸变 ({engine_tag})")
            img = undistort_image(img, u_params, use_opencl=use_ocl)

        if options.enable_perspective and options.perspective is not None:
            _emit(60.0, f"执行四点透视拉平 ({engine_tag})")
            img = warp_perspective_image(img, options.perspective, use_opencl=use_ocl)

    if options.board_enhance and options.board_enhance != "none" and not options.enable_perspective:
        img = enhance_board_image(img, options.board_enhance)

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")

    _emit(75.0, "缩放与色彩调优")
    img = _apply_resize(img, options)
    img = _apply_transform_and_color(img, options)

    _emit(90.0, "写入目标图像")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with staged_output_path(output_path) as staged_out:
        imwrite_unicode(staged_out, img, quality=options.quality, metadata=src_meta)

    elapsed = max(0.01, time.perf_counter() - t0)
    _emit(100.0, f"完成 ({elapsed:.2f}s · {engine_tag})")
    return engine_tag
