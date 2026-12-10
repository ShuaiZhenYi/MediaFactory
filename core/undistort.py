"""新一代专业 AI + 物理镜头光学去畸变引擎（GeoCalib AI + Lensfun 实测库 + DxO 广角体积修复 + 共形护脸）。

五大光学矫正层次（全部融合成单张 remap 查找表，图片与视频均只需一次 GPU/OpenCL 采样，零二次模糊）：
1. GeoCalib AI 视觉相机标定（60MB ONNX）：
   - 看懂画面语义，一步反解真实焦距 f（告别硬猜 f=1.0）、3D 俯仰 Pitch / 水平 Roll、畸变 k1，
     并输出结构置信图自动屏蔽弯曲电线/人物/树叶干扰；视频支持多帧联合稳健投票。
2. Lensfun 官方实测镜头数据库（800+ 相机、1100+ 镜头）：
   - EXIF 自动匹配或按型号搜索，直接按实验室标定的 ptlens / poly3 / poly5 精确曲线矫正。
3. 全阶 Brown-Conrady [k1, k2, p1, p2, k3] + 画线亚像素标定 + 不完整裁剪画幅光心还原。
4. 真实 FOV 驱动的 3D 虚拟移轴扶正（Pitch / Yaw / Roll）与 DxO 风格广角体积修复（Adaptive Volume Fix）：
   - 基于 AI 测出的真实超广角视场角，温和压回左右边缘拉宽与四角斜向拉尖，同时保持竖线笔直。
5. 内容感知人像/主体弹性共形护脸（Portrait Conformal Mesh）：
   - 自动检测靠近边缘的人脸，通过高斯平滑弹性场在局部切换至保角共形球极投影，彻底消除靠边人脸拉胖拉斜。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geocalib_ai import (
    GeoCalibResult,
    estimate_camera_geocalib,
    estimate_video_geocalib,
    is_geocalib_available,
)
from .lensfun_db import LensfunProfile, get_lensfun_db
from .media_info import ExifLensInfo, classify_media, extract_exif_lens_info
from .perspective import PerspectiveParams, compute_output_size, order_quad_points, resolve_points_for_shape


@dataclass
class UndistortParams:
    """全阶光学去畸变 + Lensfun 实测曲线 + 3D 移轴扶正 + 真实 FOV 广角体积修复参数。"""

    # 1. 全阶 Brown-Conrady 径向/切向畸变（k1<0 桶形/广角，k1>0 枕形；k3 专治最远四角胡须反翘）
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    # 2. 3D 虚拟移轴扶正（单位：度）
    pitch_deg: float = 0.0   # 俯仰梯形扶正（-25° ~ +25°）
    yaw_deg: float = 0.0     # 左右斜拍扶正（-25° ~ +25°）
    roll_deg: float = 0.0    # 地平线水平旋转（-15° ~ +15°）
    # 3. 广角边缘体积抗拉伸与人像防拉肥（volume_fix=0 时恒为 100% 绝对直线）
    volume_fix: float = 0.0              # 强度 [0.0 ~ 0.90]
    volume_mode: str = "dxo_adaptive"    # "rectilinear" (严保直线) | "portrait_mesh" (纯局部护脸保背景直) | "dxo_adaptive" (全局Panini)
    # 可选的人脸/主体归一化保护框 ((x0, y0, x1, y1), ...)，留空时 portrait_mesh 自动检测
    subject_boxes: Tuple[Tuple[float, float, float, float], ...] = ()
    # 4. 边缘黑角裁剪与尺寸对齐
    auto_crop: bool = True
    zoom_balance: float = 0.0
    ensure_even_size: bool = False
    # 5. 相机光心与真实焦距尺度（支持已裁剪不完整画幅 & GeoCalib AI 实测真实 FOV！）
    cx_norm: float = 0.5
    cy_norm: float = 0.5
    focal_scale: float = 1.0
    # 6. 可选的 Lensfun 实验室实测镜头模型（非空时替代 Brown-Conrady 径向多项式）
    lensfun_model: str = ""   # "" | "ptlens" | "poly3" | "poly5"
    lf_a: float = 0.0
    lf_b: float = 0.0
    lf_c: float = 0.0
    lf_k1: float = 0.0
    lf_k2: float = 0.0
    lensfun_name: str = ""
    # 图像半短边到 Lensfun 标定像场半短边的换算系数 (lens_crop / camera_crop)，默认 1.0
    lf_crop_ratio: float = 1.0

    def has_lensfun(self) -> bool:
        return self.lensfun_model in ("ptlens", "poly3", "poly5") and (
            abs(self.lf_a) > 1e-6
            or abs(self.lf_b) > 1e-6
            or abs(self.lf_c) > 1e-6
            or abs(self.lf_k1) > 1e-6
            or abs(self.lf_k2) > 1e-6
        )

    def is_identity(self) -> bool:
        return (
            not self.has_lensfun()
            and abs(self.k1) < 1e-5
            and abs(self.k2) < 1e-5
            and abs(self.k3) < 1e-5
            and abs(self.p1) < 1e-5
            and abs(self.p2) < 1e-5
            and abs(self.pitch_deg) < 1e-3
            and abs(self.yaw_deg) < 1e-3
            and abs(self.roll_deg) < 1e-3
            and (self.volume_mode == "rectilinear" or abs(self.volume_fix) < 1e-3)
        )


@dataclass
class DistortionDiagnosis:
    """三引擎融合（GeoCalib AI + Lensfun + 语义引导 Plumb-Line）智能诊断结果。"""

    recommended_k1: float = 0.0
    recommended_k2: float = 0.0
    recommended_k3: float = 0.0
    recommended_cx: float = 0.5
    recommended_cy: float = 0.5
    # 新增：AI 实测真实焦距、一键移轴扶正与广角防拉肥建议
    recommended_focal_scale: float = 1.0
    recommended_pitch_deg: float = 0.0
    recommended_roll_deg: float = 0.0
    recommended_volume_fix: float = 0.0
    recommended_volume_mode: str = "dxo_adaptive"
    equiv_35mm: float = 36.0
    hfov_deg: float = 53.0
    engine_used: str = "Plumb-Line 几何引擎"
    lensfun_profile: Optional[LensfunProfile] = None
    geocalib_summary: str = ""

    distortion_type: str = "无明显畸变"
    confidence: float = 0.0
    straightness_improvement: float = 0.0
    line_count: int = 0
    needs_correction: bool = False
    reason: str = ""
    exif_summary: str = ""
    detected_curves: List[np.ndarray] = field(default_factory=list)
    curve_inlier_mask: List[bool] = field(default_factory=list)
    straight_anchor_count: int = 0
    inlier_count: int = 0
    quadrant_coverage: int = 0


@dataclass
class UprightDiagnosis:
    """智能 3D 移轴扶正（GeoCalib AI + LSD 建筑直线融合）诊断结果。"""

    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    focal_scale: float = 1.0
    vertical_line_count: int = 0
    horizontal_line_count: int = 0
    engine_used: str = "GeoCalib AI"
    reason: str = ""


LENS_PRESETS: Dict[str, Tuple[float, float, float, str]] = {
    "无矫正 (原图)": (0.0, 0.0, 0.0, "保持原始镜头画面"),
    "手机 0.6x 超广角（轻度残余）": (-0.10, 0.02, 0.0, "手机系统已初步校正后的残余弯曲"),
    "手机 0.5x 超广角（明显桶形）": (-0.22, 0.05, -0.01, "等效 13~16mm 手机超广角桶形畸变"),
    "手机主摄轻微广角": (-0.07, 0.01, 0.0, "常见 24mm 手机主摄轻度边缘拉伸"),
    "运动相机 (GoPro / DJI Wide)": (-0.34, 0.12, -0.02, "运动相机广角模式（含四角胡须补偿）"),
    "重度广角 / 鱼眼镜头": (-0.48, 0.20, -0.04, "大视场鱼眼或安防广角镜头"),
    "长焦轻度枕形畸变": (0.10, -0.02, 0.0, "部分长焦镜头边缘向内凹陷"),
}

CROP_ORIGIN_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "左上角区域": (1.0, 1.0, 1.7),
    "上半部分": (0.5, 1.0, 1.45),
    "右上角区域": (0.0, 1.0, 1.7),
    "左半部分": (1.0, 0.5, 1.55),
    "居中裁剪": (0.5, 0.5, 1.35),
    "右半部分": (0.0, 0.5, 1.55),
    "左下角区域": (1.0, 0.0, 1.7),
    "下半部分": (0.5, 0.0, 1.45),
    "右下角区域": (0.0, 0.0, 1.7),
}

_FACE_CASCADE = None


def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is not None:
        return _FACE_CASCADE
    if not (hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")):
        _FACE_CASCADE = None
        return None
    try:
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cas = cv2.CascadeClassifier(xml)
        if not cas.empty():
            _FACE_CASCADE = cas
    except Exception:
        _FACE_CASCADE = None
    return _FACE_CASCADE


def detect_edge_face_boxes(img_bgr: np.ndarray) -> Tuple[Tuple[float, float, float, float], ...]:
    """轻量检测画面中的人脸归一化框（用于人像广角弹性护脸防拉肥）。"""
    cas = _get_face_cascade()
    if cas is None or img_bgr is None or img_bgr.size == 0:
        return ()
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cas.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(26, 26))
    if faces is None or len(faces) == 0:
        return ()
    sh, sw = small.shape[:2]
    boxes: List[Tuple[float, float, float, float]] = []
    for (fx, fy, fw, fh) in faces:
        # 适当外扩涵盖整个头部与肩部区域
        x0 = max(0.0, (fx - fw * 0.45) / sw)
        y0 = max(0.0, (fy - fh * 0.40) / sh)
        x1 = min(1.0, (fx + fw * 1.45) / sw)
        y1 = min(1.0, (fy + fh * 1.65) / sh)
        boxes.append((round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)))
    return tuple(boxes)


def build_camera_matrix(
    width: int,
    height: int,
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    focal_scale: float = 1.0,
) -> np.ndarray:
    """构建支持偏心光心与真实焦距倍率的相机内参矩阵 K。"""
    f = float(max(width, height)) * max(0.28, min(4.0, float(focal_scale)))
    cx = float(width) * float(cx_norm)
    cy = float(height) * float(cy_norm)
    return np.array(
        [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _rotation_matrix_3d(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """构建 3D 虚拟云台旋转矩阵 R = Rz(roll) @ Rx(pitch) @ Ry(yaw)。"""
    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Rx @ Ry


def _exif_prior_hint(exif: Optional[ExifLensInfo]) -> Tuple[Optional[float], bool, Optional[float], str]:
    """返回 (exif_k1, is_ultrawide, exif_focal_scale, desc)。"""
    if exif is None:
        return None, False, None, ""
    text_all = f"{exif.camera_make} {exif.camera_model} {exif.lens_model}".lower()
    f_scale = None
    if exif.focal_length_35mm is not None and exif.focal_length_35mm > 2.0:
        f_scale = float(max(0.32, min(3.5, exif.focal_length_35mm / 36.0)))

    if any(k in text_all for k in ("gopro", "osmo action", "insta360", "hero", "fisheye")):
        return -0.32, True, f_scale or 0.45, f"EXIF 识别到广角/运动相机（{exif.summary}）"
    if any(k in text_all for k in ("ultra wide", "ultrawide", "0.5x", "0.6x", "13mm", "14mm", "15mm", "16mm")):
        return -0.14, True, f_scale or 0.46, f"EXIF 识别到超广角镜头（{exif.summary}）"
    if exif.focal_length_35mm is not None:
        f35 = exif.focal_length_35mm
        if f35 <= 18:
            return -0.14, True, f_scale, f"EXIF 等效焦距 {f35:.0f}mm（手机 0.5x/0.6x 超广角）"
        if f35 <= 24:
            return -0.09, True, f_scale, f"EXIF 等效焦距 {f35:.0f}mm（广角镜头）"
        if f35 >= 85:
            return 0.06, False, f_scale, f"EXIF 等效焦距 {f35:.0f}mm（中长焦）"
    if exif.focal_length_mm is not None and exif.focal_length_mm <= 2.4:
        return -0.13, True, 0.48, f"EXIF 物理焦距 {exif.focal_length_mm:.2f}mm（疑似手机超广角副摄）"
    return None, False, f_scale, exif.summary


def _split_contour_at_corners(pts: np.ndarray, step: int = 5, angle_thresh_deg: float = 24.0) -> List[np.ndarray]:
    n = len(pts)
    if n < step * 3:
        return []
    cos_thresh = math.cos(math.radians(angle_thresh_deg))
    v_prev = pts[step : n - step] - pts[0 : n - 2 * step]
    v_next = pts[2 * step : n] - pts[step : n - step]
    norm_prev = np.linalg.norm(v_prev, axis=1) + 1e-8
    norm_next = np.linalg.norm(v_next, axis=1) + 1e-8
    cos_ang = np.sum(v_prev * v_next, axis=1) / (norm_prev * norm_next)

    breaks = np.where(cos_ang < cos_thresh)[0] + step
    segments: List[np.ndarray] = []
    start = 0
    for b in breaks:
        if b - start >= step * 3:
            segments.append(pts[start:b])
        start = b + 2
    if n - start >= step * 3:
        segments.append(pts[start:n])
    return segments


_MODERN_PHONE_TOKENS = (
    "iphone", "apple", "pixel", "samsung", "galaxy", "xiaomi", "redmi",
    "huawei", "honor", "oppo", "vivo", "oneplus", "realme", "iqoo",
)


def _is_modern_precorrected_device(exif: Optional[ExifLensInfo]) -> bool:
    """识别自带机内电子防畸变矫正的现代智能手机直出（除非标注 fisheye/外接镜头，否则默认保守防误弯）。"""
    if exif is None:
        return False
    txt = f"{exif.camera_make} {exif.camera_model} {exif.lens_model}".lower()
    if any(tok in txt for tok in ("fisheye", "鱼眼", "gopro", "action", "insta360", "moment", "ulanzi", "sirui")):
        return False
    return any(tok in txt for tok in _MODERN_PHONE_TOKENS)


def _merge_lsd_collinear_arcs(lines: Optional[np.ndarray], max_side: float) -> List[np.ndarray]:
    """将 LSD 检出的同方向相邻短线段按切线连贯性拼成光滑候选弧，避免弯曲长边被打碎漏检。"""
    if lines is None or len(lines) == 0:
        return []
    segs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for item in lines.reshape(-1, 4):
        p0 = np.array([float(item[0]), float(item[1])], dtype=np.float64)
        p1 = np.array([float(item[2]), float(item[3])], dtype=np.float64)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < max(14.0, max_side * 0.018):
            continue
        # 统一局部从左到右（近竖直则从上到下）排序，便于前后拼接
        if abs(vec[0]) >= abs(vec[1]):
            if p0[0] > p1[0]:
                p0, p1 = p1, p0
        elif p0[1] > p1[1]:
            p0, p1 = p1, p0
        v_u = (p1 - p0) / length
        segs.append((p0, p1, v_u, length))

    if not segs:
        return []

    n = len(segs)
    used = [False] * n
    max_gap = max(12.0, max_side * 0.018)
    cos_16 = math.cos(math.radians(16.0))
    merged: List[np.ndarray] = []

    # 优先从最长线段起步向两端生长光滑弧段
    order = sorted(range(n), key=lambda k: segs[k][3], reverse=True)
    for start_i in order:
        if used[start_i]:
            continue
        used[start_i] = True
        p0, p1, u0, _ = segs[start_i]
        pts: List[np.ndarray] = [p0, p1]
        cur_end = p1
        cur_dir = u0
        cur_start = p0
        cur_back_dir = u0

        # 向右/下延伸
        for _ in range(16):
            best_j = -1
            best_score = 1e9
            for j in range(n):
                if used[j]:
                    continue
                jp0, jp1, ju, _ = segs[j]
                if float(np.dot(cur_dir, ju)) < cos_16:
                    continue
                gap_vec = jp0 - cur_end
                gap = float(np.linalg.norm(gap_vec))
                if gap > max_gap:
                    continue
                # 横向偏移不得过大（排除平行邻线误拼）
                lat = abs(gap_vec[0] * (-cur_dir[1]) + gap_vec[1] * cur_dir[0])
                if lat > max(5.0, max_side * 0.008):
                    continue
                sc = gap + lat * 2.0
                if sc < best_score:
                    best_score = sc
                    best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            jp0, jp1, ju, _ = segs[best_j]
            pts.append(jp1)
            cur_end = jp1
            cur_dir = ju

        # 向左/上回溯延伸
        for _ in range(16):
            best_j = -1
            best_score = 1e9
            for j in range(n):
                if used[j]:
                    continue
                jp0, jp1, ju, _ = segs[j]
                if float(np.dot(cur_back_dir, ju)) < cos_16:
                    continue
                gap_vec = cur_start - jp1
                gap = float(np.linalg.norm(gap_vec))
                if gap > max_gap:
                    continue
                lat = abs(gap_vec[0] * (-cur_back_dir[1]) + gap_vec[1] * cur_back_dir[0])
                if lat > max(5.0, max_side * 0.008):
                    continue
                sc = gap + lat * 2.0
                if sc < best_score:
                    best_score = sc
                    best_j = j
            if best_j < 0:
                break
            used[best_j] = True
            jp0, jp1, ju, _ = segs[best_j]
            pts.insert(0, jp0)
            cur_start = jp0
            cur_back_dir = ju

        poly = np.asarray(pts, dtype=np.float64)
        # 沿着拼接折线均匀重采样成稠密点列，供后续统一曲率与梯度检验
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        total_l = float(cum[-1])
        if total_l >= max(36.0, max_side * 0.06):
            ts = np.linspace(0.0, total_l, 25)
            rx = np.interp(ts, cum, poly[:, 0])
            ry = np.interp(ts, cum, poly[:, 1])
            merged.append(np.stack([rx, ry], axis=1))
    return merged


def _extract_candidate_curves(
    img_bgr: np.ndarray,
    work_max_side: int = 1080,
    keep_center_lines: bool = False,
    ai_conf_map: Optional[np.ndarray] = None,
    lat_conf_map: Optional[np.ndarray] = None,
    up_field_map: Optional[np.ndarray] = None,
    mask_portraits: bool = True,
) -> Tuple[List[np.ndarray], List[float], float, Tuple[int, int]]:
    """提取高置信度物理几何直线/光滑圆弧：融合 LSD 共弧拼接 + Canny-L2 轮廓 + 5 道严格几何/梯度/语义过滤。

    彻底拦截树枝、人物肩领、电线、阴影、S形波浪线及孤立弯曲噪点进入拟合。
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(work_max_side) / float(max(h, w)))
    small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    sh, sw = small.shape[:2]
    max_side = float(max(sh, sw))
    cx, cy = sw * 0.5, sh * 0.5

    # 1. GeoCalib 语义双场结构掩码（竖直 + 水平结构，仅当画面存在清晰建筑置信区时严格过滤非建筑区）
    struct_conf: Optional[np.ndarray] = None
    has_strong_struct_region = False
    if ai_conf_map is not None and ai_conf_map.size > 0:
        up_r = cv2.resize(ai_conf_map.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        if lat_conf_map is not None and lat_conf_map.size > 0:
            lat_r = cv2.resize(lat_conf_map.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
            struct_conf = np.maximum(up_r, lat_r * 0.88)
        else:
            struct_conf = up_r
        struct_conf = cv2.dilate(struct_conf, np.ones((7, 7), np.uint8), iterations=1)
        has_strong_struct_region = float(np.percentile(struct_conf, 90)) > 0.35

    up_field_resized: Optional[np.ndarray] = None
    if up_field_map is not None and up_field_map.ndim == 3 and up_field_map.shape[0] == 2:
        ux_r = cv2.resize(up_field_map[0].astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        uy_r = cv2.resize(up_field_map[1].astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR)
        up_field_resized = np.stack([ux_r, uy_r], axis=0)

    # 2. 前景人像掩码：屏蔽人脸与下延躯干/肩膀轮廓，防止把人物衣服当建筑直边
    portrait_boxes: List[Tuple[float, float, float, float]] = []
    if mask_portraits:
        try:
            for bx, by, bw, bh in detect_edge_face_boxes(small):
                x0 = max(0.0, bx - bw * 0.85) * sw
                x1 = min(1.0, bx + bw * 1.85) * sw
                y0 = max(0.0, by - bh * 0.35) * sh
                y1 = min(1.0, by + bh * 3.80) * sh
                portrait_boxes.append((x0, y0, x1, y1))
        except Exception:
            portrait_boxes = []

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray_eq, (5, 5), 1.0)

    # 计算原图梯度用于边缘法向与极性一致性验证（严打模糊阴影与草丛树枝）
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    med = float(np.median(blur))
    low = int(max(15, 0.52 * med))
    high = int(min(235, max(low + 28, 1.28 * med)))
    edges = cv2.Canny(blur, low, high, L2gradient=True)

    border = 4
    edges[:border, :] = 0
    edges[-border:, :] = 0
    edges[:, :border] = 0
    edges[:, -border:] = 0

    raw_segments: List[np.ndarray] = []

    # 源 1：LSD 物理线段及其共弧延伸（渐变自然精准）
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lsd_lines, _, _, _ = lsd.detect(blur)
        raw_segments.extend(_merge_lsd_collinear_arcs(lsd_lines, max_side))
    except Exception:
        pass

    # 源 2：Canny-L2 连续轮廓（专治强鱼眼大弯曲弧，且后面经过同等严苛几何过滤）
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        if len(cnt) < 28:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64)
        for seg in _split_contour_at_corners(pts, step=5, angle_thresh_deg=22.0):
            if len(seg) >= 22:
                raw_segments.append(seg)

    min_len_px = max(44.0, max_side * 0.068)
    candidates: List[Tuple[float, float, np.ndarray]] = []

    for seg in raw_segments:
        chord_vec = seg[-1] - seg[0]
        chord = float(np.linalg.norm(chord_vec))
        if chord < min_len_px:
            continue
        diffs = np.diff(seg, axis=0)
        arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        if arc_len > chord * 1.15:
            continue

        line_unit = chord_vec / (chord + 1e-8)
        normal_unit = np.array([-line_unit[1], line_unit[0]], dtype=np.float64)
        rel_center = np.array([cx, cy]) - seg[0]
        perp_to_center = abs(rel_center[0] * line_unit[1] - rel_center[1] * line_unit[0])
        norm_offset = perp_to_center / (max_side * 0.5)
        if not keep_center_lines and norm_offset < 0.12:
            continue

        idx = np.linspace(0, len(seg) - 1, 25).astype(int)
        sampled = seg[idx]

        # 检查 0：人像轮廓剔除
        if portrait_boxes:
            in_person = np.zeros(len(sampled), dtype=bool)
            for x0, y0, x1, y1 in portrait_boxes:
                in_person |= (
                    (sampled[:, 0] >= x0) & (sampled[:, 0] <= x1)
                    & (sampled[:, 1] >= y0) & (sampled[:, 1] <= y1)
                )
            if float(np.mean(in_person)) > 0.35:
                continue

        # 检查 1：弦坐标单调推进，淘汰打卷/回折/U型闭合残片
        rel_pts = sampled - sampled[0]
        t_param = (rel_pts @ chord_vec) / max(chord * chord, 1e-8)
        if float(np.min(np.diff(t_param))) < -0.08:
            continue

        # 检查 2：单调凸性检验 —— S形/波浪线同时向两侧凸起必死
        sd = rel_pts @ normal_unit
        pos_max = max(0.0, float(np.max(sd)))
        neg_max = max(0.0, float(-np.min(sd)))
        max_sag = max(pos_max, neg_max)
        if max_sag / chord > 0.145:
            continue
        if min(pos_max, neg_max) > max(1.25, 0.22 * max_sag):
            continue

        # 检查 3：光滑二次抛物线圆弧拟合检验（真实镜头径向弯曲必光滑贴合 d(t) = 4*h*t*(1-t)）
        basis = 4.0 * np.clip(t_param, 0.0, 1.0) * (1.0 - np.clip(t_param, 0.0, 1.0))
        denom_b = float(np.dot(basis, basis))
        if denom_b < 1e-6:
            continue
        h_fit = float(np.dot(sd, basis) / denom_b)
        pred_sd = h_fit * basis
        fit_rms = float(np.sqrt(np.mean((sd - pred_sd) ** 2)))
        if fit_rms > max(1.30, 0.0046 * chord):
            continue
        if max_sag >= 2.2:
            ss_tot = float(np.sum((sd - np.mean(sd)) ** 2))
            ss_res = float(np.sum((sd - pred_sd) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-6)
            t_peak = float(t_param[int(np.argmax(np.abs(sd)))])
            if r2 < 0.72 or t_peak < 0.16 or t_peak > 0.84:
                continue

        # 检查 4：梯度法向与极性一致性（淘汰锯齿杂草/虚假阴影轮廓）
        sx_i = np.clip(np.round(sampled[:, 0]).astype(int), 0, sw - 1)
        sy_i = np.clip(np.round(sampled[:, 1]).astype(int), 0, sh - 1)
        # 在局部中心采样梯度（边缘左右 1px 容错取最大值处梯度）
        g_dots = np.empty(len(sampled), dtype=np.float64)
        g_mags = np.empty(len(sampled), dtype=np.float64)
        tangents = np.gradient(sampled, axis=0)
        t_norms = np.linalg.norm(tangents, axis=1) + 1e-6
        loc_nx = -tangents[:, 1] / t_norms
        loc_ny = tangents[:, 0] / t_norms
        for k in range(len(sampled)):
            px_k = int(sx_i[k])
            py_k = int(sy_i[k])
            # 3x3 小邻域里找最大梯度，避免亚像素边缘偏 0.5px 采样踩空
            x_a, x_b = max(0, px_k - 1), min(sw, px_k + 2)
            y_a, y_b = max(0, py_k - 1), min(sh, py_k + 2)
            sub_gx = gx[y_a:y_b, x_a:x_b]
            sub_gy = gy[y_a:y_b, x_a:x_b]
            sub_m2 = sub_gx * sub_gx + sub_gy * sub_gy
            flat_idx = int(np.argmax(sub_m2))
            mgx = float(sub_gx.reshape(-1)[flat_idx])
            mgy = float(sub_gy.reshape(-1)[flat_idx])
            mag = math.hypot(mgx, mgy)
            g_mags[k] = mag
            g_dots[k] = (mgx * float(loc_nx[k]) + mgy * float(loc_ny[k])) / max(mag, 1e-6)

        if float(np.median(g_mags)) < 8.0 or float(np.median(np.abs(g_dots))) < 0.62:
            continue
        if abs(float(np.mean(np.sign(g_dots)))) < 0.42:
            continue

        # 检查 5：GeoCalib 双场结构权重 + 竖直重力场方向校验
        ai_w = 1.0
        if struct_conf is not None:
            mean_c = float(np.mean(struct_conf[sy_i, sx_i]))
            if has_strong_struct_region and mean_c < 0.18:
                continue
            ai_w = 0.25 + 1.60 * mean_c

        if up_field_resized is not None:
            # 对近竖直线（|dx| < 0.42*|dy|）校验局部切线是否贴合 GeoCalib 重力方向
            is_vert = abs(line_unit[1]) > 0.88
            if is_vert:
                uf_x = up_field_resized[0, sy_i, sx_i]
                uf_y = up_field_resized[1, sy_i, sx_i]
                align_v = float(np.median(np.abs(float(line_unit[0]) * uf_x + float(line_unit[1]) * uf_y)))
                if align_v < 0.72:
                    ai_w *= 0.35

        priority = (chord / max_side) * (0.55 if keep_center_lines else (0.28 + norm_offset * norm_offset * 1.8)) * ai_w
        candidates.append((priority, ai_w, sampled))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: List[np.ndarray] = []
    selected_ai_w: List[float] = []
    selected_mids: List[np.ndarray] = []
    for _, ai_w, curve in candidates:
        mid = curve[len(curve) // 2]
        if any(np.linalg.norm(mid - m) < max_side * 0.014 for m in selected_mids):
            continue
        selected.append(curve)
        selected_ai_w.append(ai_w)
        selected_mids.append(mid)
        if len(selected) >= 48:
            break

    return selected, selected_ai_w, scale, (sw, sh)


def _undistort_normalized_points(
    xn: np.ndarray,
    yn: np.ndarray,
    k1: float,
    k2: float,
    k3: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """牛顿迭代精确求逆全阶径向模型: r_d = r_u * (1 + k1*r_u^2 + k2*r_u^4 + k3*r_u^6)。"""
    if abs(k1) < 1e-8 and abs(k2) < 1e-8 and abs(k3) < 1e-8:
        return xn, yn
    r_d = np.sqrt(xn * xn + yn * yn)
    r_u = r_d.copy()
    for _ in range(6):
        r2 = r_u * r_u
        r4 = r2 * r2
        r6 = r4 * r2
        f_val = r_u * (1.0 + k1 * r2 + k2 * r4 + k3 * r6) - r_d
        df_val = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r6
        df_val = np.where(np.abs(df_val) < 0.12, np.sign(df_val + 1e-9) * 0.12, df_val)
        step = np.clip(f_val / df_val, -0.35, 0.35)
        r_u = np.clip(r_u - step, 0.0, 4.5)
    ratio = np.where(r_d > 1e-9, r_u / np.maximum(r_d, 1e-9), 1.0)
    return xn * ratio, yn * ratio


def _curve_rel_bends_at(
    curves_norm: np.ndarray,
    k1: float,
    k2: float = 0.0,
    k3: float = 0.0,
) -> Optional[np.ndarray]:
    """返回每条候选曲线在给定 (k1, k2, k3) 矫正后的相对弯曲度 (rms / chord_length)；非法单调导数返回 None。"""
    r_test = np.array([0.30, 0.50, 0.68, 0.84, 0.95])
    r2_t = r_test * r_test
    deriv = 1.0 + 3.0 * k1 * r2_t + 5.0 * k2 * (r2_t ** 2) + 7.0 * k3 * (r2_t ** 3)
    if np.any(deriv <= 0.10):
        return None

    ux, uy = _undistort_normalized_points(curves_norm[:, :, 0], curves_norm[:, :, 1], k1, k2, k3)
    mx = ux.mean(axis=1, keepdims=True)
    my = uy.mean(axis=1, keepdims=True)
    dx = ux - mx
    dy = uy - my

    cxx = np.mean(dx * dx, axis=1)
    cyy = np.mean(dy * dy, axis=1)
    cxy = np.mean(dx * dy, axis=1)

    tr = cxx + cyy
    disc = np.sqrt(np.maximum(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lambda_min = np.maximum(0.0, 0.5 * (tr - disc))
    lambda_max = np.maximum(1e-6, 0.5 * (tr + disc))
    return np.sqrt(lambda_min / lambda_max)


def solve_distortion_from_selected_curves(
    img_shape: Tuple[int, int],
    curves_px: Sequence[np.ndarray],
    active_mask: Sequence[bool],
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    focal_scale: float = 1.0,
) -> Tuple[float, float, float, float, int]:
    """根据用户交互勾选启用的参考线子集，亚像素级重算最优 (k1, k2, k3) 与直线度提升率。"""
    active = [
        np.asarray(c, dtype=np.float64)
        for c, flag in zip(curves_px, active_mask)
        if flag and len(c) >= 6
    ]
    if not active:
        return 0.0, 0.0, 0.0, 0.0, 0

    h, w = img_shape[:2]
    f_eval = float(max(w, h)) * max(0.28, min(4.0, float(focal_scale)))
    cx_px, cy_px = w * float(cx_norm), h * float(cy_norm)

    # 重采样到统一长度便于向量化运算
    std_curves: List[np.ndarray] = []
    for arr in active:
        idx = np.linspace(0, len(arr) - 1, 25).astype(int)
        std_curves.append(arr[idx])
    curves_arr = np.stack(std_curves, axis=0)
    curves_norm = np.empty_like(curves_arr)
    curves_norm[:, :, 0] = (curves_arr[:, :, 0] - cx_px) / f_eval
    curves_norm[:, :, 1] = (curves_arr[:, :, 1] - cy_px) / f_eval

    chords = np.linalg.norm(curves_norm[:, -1, :] - curves_norm[:, 0, :], axis=1)
    radii = np.mean(np.sqrt(curves_norm[:, :, 0] ** 2 + curves_norm[:, :, 1] ** 2), axis=1)
    weights = np.maximum(1e-4, chords * (0.20 + radii * radii * 2.2))

    loss0 = _curves_straightness_loss(curves_norm, weights, 0.0, 0.0, 0.0, robust_trim=False)
    best_loss, best_k1, best_k2, best_k3 = loss0, 0.0, 0.0, 0.0

    for k1 in np.linspace(-0.62, 0.34, 49):
        k2_g = max(0.0, (-k1 - 0.16) * 0.25) if k1 < -0.16 else 0.0
        lv = _curves_straightness_loss(curves_norm, weights, float(k1), float(k2_g), 0.0, robust_trim=False)
        if lv < best_loss:
            best_loss, best_k1, best_k2 = lv, float(k1), float(k2_g)

    for s1, s2, s3 in ((0.015, 0.02, 0.01), (0.005, 0.008, 0.004), (0.002, 0.003, 0.002)):
        improved = True
        while improved:
            improved = False
            for ck1 in (best_k1 - s1, best_k1, best_k1 + s1):
                if ck1 < -0.68 or ck1 > 0.38:
                    continue
                for ck2 in (best_k2 - s2, best_k2, best_k2 + s2):
                    if ck2 < -0.18 or ck2 > 0.42:
                        continue
                    k3_cands = (best_k3 - s3, best_k3, best_k3 + s3) if (len(active) >= 3 and abs(best_k1) > 0.12) else (0.0,)
                    for ck3 in k3_cands:
                        if ck3 < -0.12 or ck3 > 0.12:
                            continue
                        lv = _curves_straightness_loss(curves_norm, weights, ck1, ck2, ck3, robust_trim=False)
                        if lv < best_loss - 1e-7:
                            best_loss, best_k1, best_k2, best_k3 = lv, ck1, ck2, ck3
                            improved = True

    imp = max(0.0, (loss0 - best_loss) / max(loss0, 1e-6))
    if abs(best_k1) < 0.02 or imp < 0.06:
        return 0.0, 0.0, 0.0, 0.0, len(active)
    return round(best_k1, 4), round(best_k2, 4), round(best_k3, 4), round(imp, 3), len(active)


def _curves_straightness_loss(
    curves_norm: np.ndarray,
    weights: np.ndarray,
    k1: float,
    k2: float,
    k3: float = 0.0,
    robust_trim: bool = True,
) -> float:
    r_test = np.array([0.30, 0.50, 0.68, 0.84, 0.95])
    r2_t = r_test * r_test
    deriv = 1.0 + 3.0 * k1 * r2_t + 5.0 * k2 * (r2_t ** 2) + 7.0 * k3 * (r2_t ** 3)
    if np.any(deriv <= 0.10):
        return 1e6

    ux, uy = _undistort_normalized_points(curves_norm[:, :, 0], curves_norm[:, :, 1], k1, k2, k3)
    mx = ux.mean(axis=1, keepdims=True)
    my = uy.mean(axis=1, keepdims=True)
    dx = ux - mx
    dy = uy - my

    cxx = np.mean(dx * dx, axis=1)
    cyy = np.mean(dy * dy, axis=1)
    cxy = np.mean(dx * dy, axis=1)

    tr = cxx + cyy
    disc = np.sqrt(np.maximum(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
    lambda_min = np.maximum(0.0, 0.5 * (tr - disc))
    rms = np.sqrt(lambda_min)

    lambda_max = np.maximum(1e-6, 0.5 * (tr + disc))
    rel_bend = rms / np.sqrt(lambda_max)

    if robust_trim and len(rel_bend) >= 6:
        order = np.argsort(rel_bend)
        keep = order[: max(4, int(len(rel_bend) * 0.72))]
        loss = float(np.sum(rel_bend[keep] * weights[keep]) / (np.sum(weights[keep]) + 1e-8))
    else:
        loss = float(np.sum(rel_bend * weights) / (np.sum(weights) + 1e-8))

    return loss + 0.00018 * (k1 * k1 + 1.5 * k2 * k2 + 3.0 * k3 * k3)


def _signed_radial_bowing(curve: np.ndarray, cx: float, cy: float) -> float:
    p0, p1 = curve[0], curve[-1]
    mid_chord = 0.5 * (p0 + p1)
    mid_curve = curve[len(curve) // 2]
    rad = mid_chord - np.array([cx, cy])
    rad_norm = float(np.linalg.norm(rad))
    if rad_norm < 1e-6:
        return 0.0
    rad_unit = rad / rad_norm
    bow_vec = mid_curve - mid_chord
    chord_len = float(np.linalg.norm(p1 - p0)) + 1e-6
    return float(np.dot(bow_vec, rad_unit)) / chord_len


def solve_distortion_from_user_lines(
    img_shape: Tuple[int, int],
    user_polylines: Sequence[Sequence[Tuple[float, float]]],
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    focal_scale: float = 1.0,
) -> Tuple[float, float, float, float]:
    """根据用户在弯曲直边上手动画出的 1~N 条参考折线（每条 >= 3 个点），亚像素级反解最优 (k1, k2, k3)。"""
    h, w = img_shape[:2]
    f = float(max(w, h)) * max(0.28, min(4.0, float(focal_scale)))
    cx_px, cy_px = w * cx_norm, h * cy_norm

    valid_lines: List[np.ndarray] = []
    for pl in user_polylines:
        if len(pl) >= 3:
            arr = np.asarray(pl, dtype=np.float64)
            span = float(np.linalg.norm(arr[-1] - arr[0]))
            if span < 10.0:
                continue
            valid_lines.append(arr)

    if not valid_lines:
        return 0.0, 0.0, 0.0, 0.0

    norm_lines: List[np.ndarray] = []
    line_weights: List[float] = []
    for arr in valid_lines:
        cn = np.empty_like(arr)
        cn[:, 0] = (arr[:, 0] - cx_px) / f
        cn[:, 1] = (arr[:, 1] - cy_px) / f
        norm_lines.append(cn)
        line_weights.append(float(np.linalg.norm(cn[-1] - cn[0])))
    w_arr = np.asarray(line_weights, dtype=np.float64)

    def _user_loss(k1: float, k2: float, k3: float) -> Tuple[float, float]:
        r_test = np.array([0.30, 0.50, 0.68, 0.84, 0.95])
        r2_t = r_test * r_test
        if np.any(1.0 + 3.0 * k1 * r2_t + 5.0 * k2 * (r2_t ** 2) + 7.0 * k3 * (r2_t ** 3) <= 0.10):
            return 1e6, 1e6
        bends = []
        rms_pxs = []
        for cn in norm_lines:
            ux, uy = _undistort_normalized_points(cn[:, 0], cn[:, 1], k1, k2, k3)
            dx, dy = ux - ux.mean(), uy - uy.mean()
            cxx, cyy, cxy = float(np.mean(dx * dx)), float(np.mean(dy * dy)), float(np.mean(dx * dy))
            tr = cxx + cyy
            disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
            lmin = max(0.0, 0.5 * (tr - disc))
            lmax = max(1e-6, 0.5 * (tr + disc))
            bends.append(math.sqrt(lmin / lmax))
            rms_pxs.append(math.sqrt(lmin) * f)
        b_arr = np.asarray(bends, dtype=np.float64)
        loss = float(np.sum(b_arr * w_arr) / (np.sum(w_arr) + 1e-8)) + 0.00012 * (k1 * k1 + 1.5 * k2 * k2 + 3.0 * k3 * k3)
        return loss, float(np.mean(rms_pxs))

    best_k1, best_k2, best_k3 = 0.0, 0.0, 0.0
    best_loss, best_rms = _user_loss(0.0, 0.0, 0.0)

    for k1 in np.linspace(-0.68, 0.36, 53):
        lv, rv = _user_loss(float(k1), 0.0, 0.0)
        if lv < best_loss:
            best_loss, best_rms, best_k1 = lv, rv, float(k1)

    allow_k2 = len(valid_lines) >= 2
    allow_k3 = len(valid_lines) >= 3
    for s1, s2, s3 in ((0.025, 0.025, 0.012), (0.008, 0.008, 0.004), (0.002, 0.002, 0.001)):
        improved = True
        while improved:
            improved = False
            for d1 in (-s1, 0.0, s1):
                nk1 = best_k1 + d1
                if nk1 < -0.75 or nk1 > 0.40:
                    continue
                k2_cands = (-s2, 0.0, s2) if allow_k2 else (0.0,)
                for d2 in k2_cands:
                    nk2 = best_k2 + d2
                    if nk2 < -0.25 or nk2 > 0.45:
                        continue
                    k3_cands = (-s3, 0.0, s3) if allow_k3 else (0.0,)
                    for d3 in k3_cands:
                        nk3 = best_k3 + d3
                        if nk3 < -0.15 or nk3 > 0.15:
                            continue
                        lv, rv = _user_loss(nk1, nk2, nk3)
                        if lv < best_loss - 1e-9:
                            best_loss, best_rms, best_k1, best_k2, best_k3 = lv, rv, nk1, nk2, nk3
                            improved = True

    return round(best_k1, 4), round(best_k2, 4), round(best_k3, 4), round(best_rms, 2)


def auto_estimate_upright(
    img_bgr: np.ndarray,
    undistort_params: Optional[UndistortParams] = None,
    use_ai: bool = True,
) -> UprightDiagnosis:
    """智能 3D 移轴扶正（优先使用 GeoCalib AI 预测重力场，自动融合 LSD 建筑竖线精修）。"""
    work = img_bgr
    if undistort_params is not None and (
        undistort_params.has_lensfun()
        or abs(undistort_params.k1) > 1e-4
        or abs(undistort_params.k2) > 1e-4
    ):
        pure_u = UndistortParams(
            k1=undistort_params.k1, k2=undistort_params.k2, k3=undistort_params.k3,
            p1=undistort_params.p1, p2=undistort_params.p2,
            cx_norm=undistort_params.cx_norm, cy_norm=undistort_params.cy_norm,
            focal_scale=undistort_params.focal_scale, auto_crop=False,
            lensfun_model=undistort_params.lensfun_model,
            lf_a=undistort_params.lf_a, lf_b=undistort_params.lf_b, lf_c=undistort_params.lf_c,
            lf_k1=undistort_params.lf_k1, lf_k2=undistort_params.lf_k2,
        )
        work = undistort_image(img_bgr, pure_u, use_opencl=False)

    # 1. 先运行 GeoCalib AI 语义重力场（看懂真实场景俯仰/水平与真实焦距）
    geo = GeoCalibResult(available=False)
    if use_ai and is_geocalib_available():
        try:
            geo = estimate_camera_geocalib(work, estimate_k1=False)
        except Exception:
            geo = GeoCalibResult(available=False)

    # 2. 同步运行极速 OpenCV LSD（<15ms）提取建筑/柜门/黑板竖线，用于建筑场景几何交叉精修
    h, w = work.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(work, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else work
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0.8)

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(blur)

    f_sc = (
        geo.focal_px_norm
        if (geo.available and (undistort_params is None or abs(undistort_params.focal_scale - 1.0) < 0.02))
        else (undistort_params.focal_scale if undistort_params is not None else 1.0)
    )

    if lines is None or len(lines) == 0:
        if geo.available and geo.confidence >= 0.45:
            return UprightDiagnosis(
                pitch_deg=geo.rectify_pitch_deg,
                yaw_deg=0.0,
                roll_deg=geo.rectify_roll_deg,
                focal_scale=geo.focal_px_norm,
                engine_used="GeoCalib AI 重力场",
                reason=f"🧠 {geo.summary}，已自动扶正俯仰 {geo.rectify_pitch_deg:+.1f}°、水平 {geo.rectify_roll_deg:+.1f}°。",
            )
        return UprightDiagnosis(focal_scale=f_sc, engine_used="LSD 几何检测", reason="画面未检测到明显建筑/家具直线，无法自动扶正。")

    min_len = max(28.0, max(sw, sh) * 0.055)
    vert_samples = []
    horiz_tilts = []

    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = float(ln[0]), float(ln[1]), float(ln[2]), float(ln[3])
        if (x1 < 5 and x2 < 5) or (x1 > sw - 5 and x2 > sw - 5) or (y1 < 5 and y2 < 5) or (y1 > sh - 5 and y2 > sh - 5):
            continue
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue

        dx_v, dy_v = (-dx, -dy) if dy < 0 else (dx, dy)
        tilt_v = math.degrees(math.atan2(dx_v, dy_v))
        if abs(tilt_v) <= 22.0:
            xm = ((x1 + x2) * 0.5 - sw * 0.5) / float(max(sw, sh))
            vert_samples.append((xm, tilt_v, length))
            continue

        dx_h, dy_h = (-dx, -dy) if dx < 0 else (dx, dy)
        tilt_h = math.degrees(math.atan2(dy_h, dx_h))
        if abs(tilt_h) <= 12.0:
            horiz_tilts.append((tilt_h, length))

    diag = UprightDiagnosis(
        focal_scale=f_sc,
        vertical_line_count=len(vert_samples),
        horizontal_line_count=len(horiz_tilts),
        engine_used="GeoCalib AI + LSD 融合" if geo.available else "LSD 几何检测",
    )

    pitch_lsd, roll_lsd = 0.0, 0.0
    lsd_reliable_pitch = False
    lsd_best_err = 99.0
    if len(vert_samples) >= 2:
        xs = np.array([s[0] for s in vert_samples], dtype=np.float64)
        ys = np.array([s[1] for s in vert_samples], dtype=np.float64)
        ws = np.array([s[2] for s in vert_samples], dtype=np.float64)

        w_cur = ws.copy()
        slope, intercept = 0.0, 0.0
        for _ in range(3):
            w_sum = np.sum(w_cur) + 1e-8
            xm = np.sum(w_cur * xs) / w_sum
            ym = np.sum(w_cur * ys) / w_sum
            var_x = np.sum(w_cur * (xs - xm) ** 2)
            if var_x > 1e-4:
                slope = float(np.sum(w_cur * (xs - xm) * (ys - ym)) / var_x)
                intercept = float(ym - slope * xm)
            else:
                slope, intercept = 0.0, float(ym)
            resid = np.abs(ys - (slope * xs + intercept))
            w_cur = ws / (1.0 + (resid / 2.5) ** 2)

        best_pitch = 0.0
        best_roll = max(-10.0, min(10.0, intercept))

        if float(np.ptp(xs)) > 0.25:
            K_s = build_camera_matrix(sw, sh, focal_scale=1.0 if not geo.available else f_sc)
            K_inv = np.linalg.inv(K_s)
            v_segs = []
            for ln in lines.reshape(-1, 4):
                x1, y1, x2, y2 = float(ln[0]), float(ln[1]), float(ln[2]), float(ln[3])
                if (x1 < 5 and x2 < 5) or (x1 > sw - 5 and x2 > sw - 5) or (y1 < 5 and y2 < 5) or (y1 > sh - 5 and y2 > sh - 5):
                    continue
                length = math.hypot(x2 - x1, y2 - y1)
                if length < min_len:
                    continue
                dx_v, dy_v = (x2 - x1, y2 - y1) if y2 >= y1 else (x1 - x2, y1 - y2)
                if abs(math.degrees(math.atan2(dx_v, dy_v))) <= 22.0:
                    v_segs.append((x1, y1, x2, y2, length))

            def _vert_err(p_d: float, r_d: float) -> float:
                R = _rotation_matrix_3d(p_d, 0.0, r_d)
                H = K_s @ R @ K_inv
                tot, w_tot = 0.0, 0.0
                for x1, y1, x2, y2, lg in v_segs:
                    p1 = H @ np.array([x1, y1, 1.0])
                    p2 = H @ np.array([x2, y2, 1.0])
                    if abs(p1[2]) < 1e-6 or abs(p2[2]) < 1e-6:
                        continue
                    q1, q2 = p1[:2] / p1[2], p2[:2] / p2[2]
                    ang = abs(math.degrees(math.atan2(q2[0] - q1[0], abs(q2[1] - q1[1]) + 1e-6)))
                    tot += lg * min(ang, 12.0)
                    w_tot += lg
                return tot / max(1e-6, w_tot)

            err_zero = _vert_err(0.0, 0.0)
            best_err = err_zero
            for p_try in np.linspace(-18.0, 18.0, 37):
                ev = _vert_err(float(p_try), best_roll)
                if ev < best_err:
                    best_err, best_pitch = ev, float(p_try)
            for step_a in (0.6, 0.2):
                for dp in (-step_a, 0.0, step_a):
                    for dr in (-step_a, 0.0, step_a):
                        ev = _vert_err(best_pitch + dp, best_roll + dr)
                        if ev < best_err - 1e-4:
                            best_err, best_pitch, best_roll = ev, best_pitch + dp, best_roll + dr
            pitch_lsd, roll_lsd = best_pitch, best_roll
            lsd_best_err = best_err
            if len(vert_samples) >= 4 and best_err < 1.35 and (err_zero - best_err) > 1.2:
                lsd_reliable_pitch = True
        else:
            roll_lsd = best_roll
    elif horiz_tilts:
        ws = np.array([t[1] for t in horiz_tilts])
        ts = np.array([t[0] for t in horiz_tilts])
        roll_lsd = float(np.clip(-np.sum(ws * ts) / (np.sum(ws) + 1e-8), -10.0, 10.0))

    # 3. 交叉决策：存在高置信建筑/窗框竖线汇聚时以 LSD 精准几何为准，否则以 GeoCalib AI 重力场为准
    if lsd_reliable_pitch:
        # 若 AI 测出的焦距与 1.0 差异较大，按几何焦距比例保持真实移轴角度一致
        pitch_est, roll_est = pitch_lsd, roll_lsd
        diag.engine_used = "GeoCalib AI + LSD 建筑精修" if geo.available else "LSD 建筑几何"
    elif geo.available and geo.confidence >= 0.45:
        pitch_est, roll_est = geo.rectify_pitch_deg, geo.rectify_roll_deg
        diag.engine_used = "GeoCalib AI 重力场"
    else:
        pitch_est, roll_est = pitch_lsd, roll_lsd

    diag.pitch_deg = round(pitch_est, 1) if abs(pitch_est) >= 0.8 else 0.0
    diag.roll_deg = round(roll_est, 1) if abs(roll_est) >= 0.4 else 0.0
    if diag.pitch_deg == 0.0 and diag.roll_deg == 0.0:
        diag.reason = f"[{diag.engine_used}] 画面已基本端正（分析 {diag.vertical_line_count} 条竖线）。"
    else:
        diag.reason = (
            f"[{diag.engine_used}] 建议俯仰扶正 {diag.pitch_deg:+.1f}°、"
            f"水平微调 {diag.roll_deg:+.1f}°（等效焦距约 {f_sc * 36.0:.0f}mm）。"
        )
    return diag


def _recommend_volume_fix(equiv_35mm: float, hfov_deg: float, is_ultrawide_exif: bool) -> float:
    """根据 AI/EXIF 实测等效焦距与视场角，推荐自然不夸张的广角边缘体积防拉肥强度。"""
    if equiv_35mm <= 15.0 or hfov_deg >= 95.0:
        return 0.55
    if equiv_35mm <= 19.0 or hfov_deg >= 82.0 or is_ultrawide_exif:
        return 0.42
    if equiv_35mm <= 25.0 or hfov_deg >= 68.0:
        return 0.25
    return 0.0


def auto_estimate_distortion(
    img_bgr: np.ndarray,
    file_path: Optional[str] = None,
    cropped_mode: bool = False,
    init_cx: float = 0.5,
    init_cy: float = 0.5,
    focal_scale: float = 1.0,
    use_ai: bool = True,
) -> DistortionDiagnosis:
    """三引擎融合智能诊断（Lensfun 实测库 + GeoCalib AI 标定 + 语义引导全阶 Plumb-Line）。"""
    is_video = bool(file_path and classify_media(file_path) == "video")
    exif = extract_exif_lens_info(file_path) if (file_path and not is_video) else None
    exif_k1, is_ultrawide_exif, exif_fscale, exif_desc = _exif_prior_hint(exif)

    # 引擎 1：尝试匹配 Lensfun 实验室实测镜头数据库
    lf_profile = get_lensfun_db().match_exif(exif) if exif is not None else None

    # 引擎 2：运行 GeoCalib AI（无耦合纯 3 参数标定真实焦距 f + 重力 Pitch/Roll + 语义结构置信图）
    geo = GeoCalibResult(available=False)
    if use_ai and is_geocalib_available():
        try:
            if is_video and file_path and not cropped_mode:
                geo = estimate_video_geocalib(file_path)
            else:
                geo = estimate_camera_geocalib(
                    img_bgr,
                    cx_norm=init_cx if cropped_mode else 0.5,
                    cy_norm=init_cy if cropped_mode else 0.5,
                    estimate_k1=False,
                )
        except Exception:
            geo = GeoCalibResult(available=False)

    # 确定最可信的真实焦距倍率 f_scale（优先级：裁剪模式用户输入 > Lensfun > EXIF > GeoCalib AI > 默认 1.0）
    if cropped_mode and abs(focal_scale - 1.0) > 0.03:
        eff_fscale = float(focal_scale)
    elif lf_profile is not None:
        eff_fscale = lf_profile.estimated_focal_scale
    elif exif_fscale is not None:
        eff_fscale = exif_fscale
    elif geo.available:
        eff_fscale = float(np.clip(geo.focal_px_norm, 0.35, 2.6))
    else:
        eff_fscale = float(focal_scale)

    h0, w0 = img_bgr.shape[:2]
    eff_equiv35 = round(36.0 * eff_fscale, 1)
    eff_hfov = round(math.degrees(2.0 * math.atan(w0 / (2.0 * max(w0, h0) * eff_fscale))), 1)

    # 默认完全保直线（rectilinear）且不自动激活会拉伸边缘人物的形变模式；
    # 用户需要时可主动选择「球极保角」或「局部护脸」来消除广角边缘拉伸
    face_boxes = detect_edge_face_boxes(img_bgr)
    rec_vol = 0.0
    rec_vol_mode = "rectilinear"

    # 若命中 Lensfun 实验室实测库：物理级实测曲线（计入机身裁切系数换算）+ GeoCalib AI 移轴扶正！
    if lf_profile is not None and not cropped_mode:
        crop_note = ""
        if lf_profile.camera_crop_known and abs(lf_profile.radius_scale - 1.0) > 0.02:
            crop_note = (
                f"（已按机身裁切系数 {lf_profile.effective_camera_crop:.2f}x 换算标定像场半径 "
                f"{lf_profile.radius_scale:.2f}×）"
            )
        elif not lf_profile.camera_crop_known:
            crop_note = "（未在 EXIF 中识别到机身传感器裁切系数，默认按镜头标定画幅套用，如为残幅机身请复核）"
        conf_lf = 0.98 if lf_profile.camera_crop_known else 0.78
        return DistortionDiagnosis(
            recommended_k1=0.0,
            recommended_k2=0.0,
            recommended_k3=0.0,
            recommended_cx=0.5,
            recommended_cy=0.5,
            recommended_focal_scale=round(eff_fscale, 3),
            recommended_pitch_deg=geo.rectify_pitch_deg if geo.available else 0.0,
            recommended_roll_deg=geo.rectify_roll_deg if geo.available else 0.0,
            recommended_volume_fix=rec_vol,
            recommended_volume_mode=rec_vol_mode,
            equiv_35mm=lf_profile.equiv_35mm,
            hfov_deg=eff_hfov,
            engine_used="📷 Lensfun 实验室实测库 + GeoCalib AI",
            lensfun_profile=lf_profile,
            geocalib_summary=geo.summary if geo.available else "",
            distortion_type=f"已精准匹配实测镜头：{lf_profile.display_name}",
            confidence=conf_lf,
            straightness_improvement=0.95,
            line_count=0,
            needs_correction=True,
            exif_summary=exif.summary if exif else "",
            reason=(
                f"已自动匹配 Lensfun 实验室实测曲线（{lf_profile.display_name} @ {lf_profile.focal_mm:.1f}mm，"
                f"模型 {lf_profile.model}）{crop_note}；"
                + (f"同时 {geo.summary}。" if geo.available else "可直接物理级精准矫正。")
            ),
        )

    # 引擎 3：在 GeoCalib AI 双场语义权重掩码 + 重力方向场 + 人像剔除 上执行 LSD/Canny 候选弧提取
    ai_mask = geo.up_conf_map if (geo.available and not cropped_mode) else None
    lat_mask = geo.lat_conf_map if (geo.available and not cropped_mode) else None
    up_fld = geo.up_field_map if (geo.available and not cropped_mode) else None
    curves, ai_weights, scale, (sw, sh) = _extract_candidate_curves(
        img_bgr,
        keep_center_lines=cropped_mode,
        ai_conf_map=ai_mask,
        lat_conf_map=lat_mask,
        up_field_map=up_fld,
        mask_portraits=True,
    )

    # 融合 GeoCalib AI 与 LSD 建筑竖线，得到无需知道相机参数也精准的 3D 移轴扶正角
    rec_pitch = geo.rectify_pitch_deg if geo.available else 0.0
    rec_roll = geo.rectify_roll_deg if geo.available else 0.0
    if not cropped_mode and (geo.available or len(curves) >= 3):
        up_init = auto_estimate_upright(
            img_bgr,
            UndistortParams(focal_scale=eff_fscale),
            use_ai=False,  # LSD 极速建筑竖线核验（<15ms），避免重复跑 ONNX
        )
        if up_init.vertical_line_count >= 4 and (abs(up_init.pitch_deg) >= 1.5 or abs(rec_pitch) < 1.0):
            # 建筑竖线丰富时用 LSD 精修汇聚角，生活照仍信任 GeoCalib
            if abs(rec_pitch) < 1.0 and abs(up_init.pitch_deg) >= 2.0:
                rec_pitch = up_init.pitch_deg
            if abs(rec_roll) < 0.6 and abs(up_init.roll_deg) >= 0.6:
                rec_roll = up_init.roll_deg

    diag = DistortionDiagnosis(
        recommended_cx=init_cx,
        recommended_cy=init_cy,
        recommended_focal_scale=round(eff_fscale, 3),
        recommended_pitch_deg=rec_pitch,
        recommended_roll_deg=rec_roll,
        recommended_volume_fix=rec_vol,
        recommended_volume_mode=rec_vol_mode,
        equiv_35mm=eff_equiv35,
        hfov_deg=eff_hfov,
        engine_used="🧠 GeoCalib AI + 直线守门员" if geo.available else "Plumb-Line 几何引擎",
        geocalib_summary=geo.summary if geo.available else "",
        line_count=len(curves),
        exif_summary=exif.summary if exif else "无 EXIF 信息（已由 AI 盲测焦距与倾角）",
    )

    # 画面缺乏明显直线时：绝不捏造假 k1 把画面掰弯！优先做纯射影移轴扶正（严格保直线）
    if len(curves) < 3:
        if geo.available and (abs(rec_pitch) >= 1.0 or abs(rec_roll) >= 0.5 or rec_vol > 0.0):
            diag.distortion_type = "未见明显弯线，仅需纯直线 3D 移轴扶正"
            diag.confidence = round(geo.confidence, 2)
            diag.needs_correction = True
            diag.reason = (
                f"🧠 {geo.summary}。画面直线较少，已锁定 k1=0 防误弯，仅做纯射影移轴扶正"
                f"（Pitch {rec_pitch:+.1f}° / Roll {rec_roll:+.1f}°），所有线条保持 100% 笔直。"
            )
        elif exif_k1 is not None and abs(exif_k1) >= 0.25:
            # 仅对明确的鱼眼/运动相机 EXIF 给出初值，不对手机超广角硬塞假 k1
            diag.recommended_k1 = exif_k1
            diag.recommended_k2 = round(abs(exif_k1) * 0.18, 3)
            diag.distortion_type = "运动相机/鱼眼桶形畸变（基于 EXIF 先验）"
            diag.confidence = 0.58
            diag.needs_correction = True
            diag.reason = f"画面直线参考较少，已依据 {exif_desc} 给出初始矫正建议。"
        else:
            diag.distortion_type = "画面无明显弯线畸变（已严保直线）"
            diag.confidence = round(geo.confidence, 2) if geo.available else 0.25
            diag.needs_correction = False
            diag.reason = "未检测到明显弯曲直线（已锁定 k1=0 防止把直线拉弯）；若确认某条边有弯曲，可用「✏️ 画线标定」点 3 下精准拉直。"
        return diag

    # 注意：Plumb-Line 在统一虚拟尺度 f_plumb 上搜索后，换算到真实 eff_fscale 尺度
    # （当 f_real = eff_fscale * max_side 时，保持物理像素弯曲完全一致：k1_real = k1_unit * eff_fscale^2）
    f_eval = float(max(sw, sh)) * eff_fscale
    curves_arr = np.stack(curves, axis=0)
    ai_w_arr = np.asarray(ai_weights, dtype=np.float64)
    fixed_chords = (np.linalg.norm(curves_arr[:, -1, :] - curves_arr[:, 0, :], axis=1) / f_eval) * ai_w_arr

    def _eval_at(cx_n: float, cy_n: float, k1: float, k2: float, k3: float = 0.0) -> float:
        cx_px, cy_px = sw * cx_n, sh * cy_n
        cn = np.empty_like(curves_arr)
        cn[:, :, 0] = (curves_arr[:, :, 0] - cx_px) / f_eval
        cn[:, :, 1] = (curves_arr[:, :, 1] - cy_px) / f_eval
        return _curves_straightness_loss(cn, fixed_chords, k1, k2, k3)

    best_cx, best_cy = float(init_cx), float(init_cy)
    loss_zero = _eval_at(best_cx, best_cy, 0.0, 0.0, 0.0)
    best_k1, best_k2, best_k3 = 0.0, 0.0, 0.0
    best_loss = loss_zero

    n_curves = len(curves)
    inlier_mask = np.ones(n_curves, dtype=bool)
    is_straight_anchor = np.zeros(n_curves, dtype=bool)
    straight_veto = False
    quad_coverage = 0

    chords_px = np.linalg.norm(curves_arr[:, -1, :] - curves_arr[:, 0, :], axis=1)
    # 估算每条弧的最大弦偏像素
    max_sags_px = np.zeros(n_curves, dtype=np.float64)
    for ci, carr in enumerate(curves_arr):
        cv_i = carr[-1] - carr[0]
        c_len = max(float(np.linalg.norm(cv_i)), 1e-6)
        nu_i = np.array([-cv_i[1], cv_i[0]]) / c_len
        max_sags_px[ci] = float(np.max(np.abs((carr - carr[0]) @ nu_i)))

    if cropped_mode:
        user_guided = abs(init_cx - 0.5) > 0.05 or abs(init_cy - 0.5) > 0.05
        if user_guided:
            cx_grid = np.linspace(max(-0.6, init_cx - 0.30), min(1.6, init_cx + 0.30), 5)
            cy_grid = np.linspace(max(-0.6, init_cy - 0.30), min(1.6, init_cy + 0.30), 5)
        else:
            cx_grid = np.linspace(-0.20, 1.20, 7)
            cy_grid = np.linspace(-0.20, 1.20, 7)

        for cx_c in cx_grid:
            for cy_c in cy_grid:
                for k1_c in np.linspace(-0.56, 0.0, 15):
                    lv = _eval_at(float(cx_c), float(cy_c), float(k1_c), 0.0, 0.0)
                    if lv < best_loss:
                        best_loss, best_cx, best_cy, best_k1 = lv, float(cx_c), float(cy_c), float(k1_c)

        if (loss_zero - best_loss) / max(loss_zero, 1e-6) < 0.08:
            for cx_c in cx_grid:
                for cy_c in cy_grid:
                    for k1_c in np.linspace(0.04, 0.28, 7):
                        lv = _eval_at(float(cx_c), float(cy_c), float(k1_c), 0.0, 0.0)
                        if lv < best_loss:
                            best_loss, best_cx, best_cy, best_k1 = lv, float(cx_c), float(cy_c), float(k1_c)

        for s_c, s_k1, s_k2 in ((0.08, 0.025, 0.02), (0.03, 0.01, 0.008), (0.012, 0.004, 0.004)):
            improved = True
            while improved:
                improved = False
                for dcx in (-s_c, 0.0, s_c):
                    ncx = best_cx + dcx
                    if ncx < -0.8 or ncx > 1.8:
                        continue
                    for dcy in (-s_c, 0.0, s_c):
                        ncy = best_cy + dcy
                        if ncy < -0.8 or ncy > 1.8:
                            continue
                        lv = _eval_at(ncx, ncy, best_k1, best_k2, 0.0)
                        if lv < best_loss - 1e-7:
                            best_loss, best_cx, best_cy = lv, ncx, ncy
                            improved = True
                for dk1 in (-s_k1, 0.0, s_k1):
                    nk1 = best_k1 + dk1
                    if nk1 < -0.68 or nk1 > 0.38:
                        continue
                    for dk2 in (-s_k2, 0.0, s_k2):
                        nk2 = best_k2 + dk2
                        if nk2 < -0.15 or nk2 > 0.38:
                            continue
                        lv = _eval_at(best_cx, best_cy, nk1, nk2, 0.0)
                        if lv < best_loss - 1e-7:
                            best_loss, best_k1, best_k2 = lv, nk1, nk2
                            improved = True

        cn_crop = np.empty_like(curves_arr)
        cn_crop[:, :, 0] = (curves_arr[:, :, 0] - sw * best_cx) / f_eval
        cn_crop[:, :, 1] = (curves_arr[:, :, 1] - sh * best_cy) / f_eval
        b0 = _curve_rel_bends_at(cn_crop, 0.0, 0.0, 0.0)
        b_res = _curve_rel_bends_at(cn_crop, best_k1, best_k2, best_k3)
        if b0 is not None and b_res is not None:
            is_straight_anchor = (b0 <= 0.0028) & (max_sags_px <= 1.35)
            tol_vec = np.maximum(0.0048, 0.85 / np.maximum(chords_px, 40.0))
            inlier_mask = b_res <= tol_vec
            if np.any(is_straight_anchor):
                s_before = float(np.mean(b0[is_straight_anchor]))
                s_after = float(np.mean(b_res[is_straight_anchor]))
                if s_after > 0.0052 or (s_after > s_before * 2.1 and s_after > 0.0040):
                    straight_veto = True
    else:
        cx_px, cy_px = sw * best_cx, sh * best_cy
        curves_norm = np.empty_like(curves_arr)
        curves_norm[:, :, 0] = (curves_arr[:, :, 0] - cx_px) / f_eval
        curves_norm[:, :, 1] = (curves_arr[:, :, 1] - cy_px) / f_eval
        chords = np.linalg.norm(curves_norm[:, -1, :] - curves_norm[:, 0, :], axis=1)
        radii = np.mean(np.sqrt(curves_norm[:, :, 0] ** 2 + curves_norm[:, :, 1] ** 2), axis=1)
        weights = chords * (0.18 + radii * radii * 2.5) * ai_w_arr

        # Step 1: 逐线计算在零畸变下的基础弯度，识别「原生笔直基准线」
        bends_zero = _curve_rel_bends_at(curves_norm, 0.0, 0.0, 0.0)
        assert bends_zero is not None
        is_straight_anchor = (bends_zero <= 0.0028) & (max_sags_px <= 1.35)
        tol_vec = np.maximum(0.0048, 0.85 / np.maximum(chords_px, 40.0))

        # Step 2: 逐条独立求最优 k1_i，彻底踢掉本身怎么都拉不直的随机弯曲线（如椭圆物体、不规则杂影）
        k1_grid = np.linspace(-0.62, 0.34, 49)
        grid_bends: List[np.ndarray] = []
        for kg in k1_grid:
            k2_g = max(0.0, (-float(kg) - 0.16) * 0.25) if kg < -0.16 else 0.0
            bg = _curve_rel_bends_at(curves_norm, float(kg), float(k2_g), 0.0)
            if bg is not None:
                grid_bends.append(bg)
            else:
                grid_bends.append(np.full(n_curves, 1.0, dtype=np.float64))
        grid_mat = np.stack(grid_bends, axis=0)  # (G, N)

        best_idx_per_curve = np.argmin(grid_mat, axis=0)
        min_bend_per_curve = grid_mat[best_idx_per_curve, np.arange(n_curves)]
        straightenable = min_bend_per_curve <= tol_vec * 1.15
        # 对无法被任一单调畸变拉直的杂线直接踢出投票权
        per_curve_k1 = np.where(is_straight_anchor, 0.0, k1_grid[best_idx_per_curve])

        # Step 3: 1D RANSAC 共识投票（统计每条可拉直线的共识支撑权重，选出最强峰值）
        cand_k1s = set([0.0])
        for kg in k1_grid:
            cand_k1s.add(float(kg))
        for ci in range(n_curves):
            if straightenable[ci]:
                cand_k1s.add(float(per_curve_k1[ci]))

        best_cons_score = -1.0
        cons_k1 = 0.0
        cons_k2 = 0.0
        cons_inliers = np.zeros(n_curves, dtype=bool)
        for ck in sorted(cand_k1s):
            k2_g = max(0.0, (-ck - 0.16) * 0.25) if ck < -0.16 else 0.0
            bk = _curve_rel_bends_at(curves_norm, ck, float(k2_g), 0.0)
            if bk is None:
                continue
            inl = straightenable & (bk <= tol_vec)
            if not np.any(inl):
                continue
            # 对弯曲线（非 k1=0 平直区）轻微奖赏清晰幅度，对零点给予稳健基线防误触
            score = float(np.sum(weights[inl] * (1.0 - bk[inl] / (tol_vec[inl] * 1.25))))
            # 若存在原生直基准线也被同一 ck 判定为直（无伤害），自然计入得分；若被拉弯则会因 >= tol_vec 被排除从而拉低分数
            if score > best_cons_score:
                best_cons_score = score
                cons_k1 = ck
                cons_k2 = float(k2_g)
                cons_inliers = inl

        # 同时同步更新剔除掉与共识弯曲方向相反的外点
        bows_all = np.array([_signed_radial_bowing(c, cx_px, cy_px) for c in curves], dtype=np.float64)
        if abs(cons_k1) >= 0.03:
            exp_sign = 1.0 if cons_k1 < 0 else -1.0
            for ci in range(n_curves):
                if cons_inliers[ci] and (not is_straight_anchor[ci]) and abs(bows_all[ci]) > 0.0028:
                    if np.sign(bows_all[ci]) != exp_sign:
                        cons_inliers[ci] = False

        inlier_mask = cons_inliers
        fit_mask = inlier_mask if int(np.sum(inlier_mask)) >= 2 else straightenable

        if int(np.sum(fit_mask)) >= 2:
            sub_cn = curves_norm[fit_mask]
            sub_w = weights[fit_mask]
            loss_zero = _curves_straightness_loss(sub_cn, sub_w, 0.0, 0.0, 0.0, robust_trim=False)
            best_k1, best_k2, best_k3 = cons_k1, cons_k2, 0.0
            best_loss = _curves_straightness_loss(sub_cn, sub_w, best_k1, best_k2, 0.0, robust_trim=False)

            for step_k1, step_k2, step_k3 in ((0.015, 0.02, 0.01), (0.005, 0.008, 0.004), (0.002, 0.003, 0.002)):
                improved = True
                while improved:
                    improved = False
                    for ck1 in (best_k1 - step_k1, best_k1, best_k1 + step_k1):
                        if ck1 < -0.68 or ck1 > 0.38:
                            continue
                        for ck2 in (best_k2 - step_k2, best_k2, best_k2 + step_k2):
                            if ck2 < -0.18 or ck2 > 0.42:
                                continue
                            k3_opts = (best_k3 - step_k3, best_k3, best_k3 + step_k3) if abs(best_k1) > 0.14 else (0.0,)
                            for ck3 in k3_opts:
                                if ck3 < -0.12 or ck3 > 0.12:
                                    continue
                                lv = _curves_straightness_loss(sub_cn, sub_w, ck1, ck2, ck3, robust_trim=False)
                                if lv < best_loss - 1e-7:
                                    best_loss, best_k1, best_k2, best_k3 = lv, ck1, ck2, ck3
                                    improved = True

            # Step 4: 真直线一票否决阀（No-Harm Guard）：绝不允许把原生笔直建筑边反手拉弯！
            bends_after = _curve_rel_bends_at(curves_norm, best_k1, best_k2, best_k3)
            if bends_after is not None:
                inlier_mask = straightenable & (bends_after <= tol_vec)
                if abs(best_k1) >= 0.03:
                    exp_sign = 1.0 if best_k1 < 0 else -1.0
                    for ci in range(n_curves):
                        if inlier_mask[ci] and (not is_straight_anchor[ci]) and abs(bows_all[ci]) > 0.0028:
                            if np.sign(bows_all[ci]) != exp_sign:
                                inlier_mask[ci] = False
                if np.any(is_straight_anchor):
                    s_before = float(np.average(bends_zero[is_straight_anchor], weights=weights[is_straight_anchor]))
                    s_after = float(np.average(bends_after[is_straight_anchor], weights=weights[is_straight_anchor]))
                    straight_w = float(np.sum(weights[is_straight_anchor]))
                    curved_inlier = inlier_mask & (~is_straight_anchor)
                    curved_inlier_w = float(np.sum(weights[curved_inlier])) if np.any(curved_inlier) else 0.0
                    if (
                        s_after > 0.0050
                        or (s_after > s_before * 2.1 and s_after > 0.0038)
                        or (int(np.sum(is_straight_anchor)) >= 2 and straight_w >= curved_inlier_w * 1.15)
                    ):
                        straight_veto = True

    improvement = max(0.0, (loss_zero - best_loss) / max(loss_zero, 1e-6))

    # 统计共识有效内点的象限覆盖与方向一致性
    inlier_indices = np.where(inlier_mask)[0]
    curved_inliers = np.where(inlier_mask & (~is_straight_anchor))[0]
    eval_indices = curved_inliers if len(curved_inliers) > 0 else inlier_indices

    bows = np.array([_signed_radial_bowing(c, sw * best_cx, sh * best_cy) for c in curves], dtype=np.float64)
    if len(eval_indices) > 0:
        eval_bows = bows[eval_indices]
        sig_bows = eval_bows[np.abs(eval_bows) > 0.0025]
        if len(sig_bows) > 0:
            expected_sign = 1.0 if best_k1 < 0 else -1.0
            dir_consistency = float(np.mean(np.sign(sig_bows) == expected_sign))
        else:
            dir_consistency = 0.0
        # 计算象限分布 (0..3)
        quads = set()
        ocx, ocy = sw * best_cx, sh * best_cy
        for ci in eval_indices:
            mid_pt = curves[ci][len(curves[ci]) // 2]
            q_id = (1 if mid_pt[0] >= ocx else 0) + (2 if mid_pt[1] >= ocy else 0)
            quads.add(q_id)
        quad_coverage = len(quads)
    else:
        dir_consistency = 0.0
        quad_coverage = 0

    eff_inlier_cnt = len(eval_indices)
    line_factor = min(1.0, max(len(inlier_indices), 1) / 10.0)
    imp_factor = min(1.0, improvement / 0.36)
    conf = 0.25 * line_factor + 0.45 * imp_factor + 0.30 * dir_consistency
    if exif_k1 is not None and (exif_k1 * best_k1 > 0):
        conf = min(0.98, conf + 0.10)
    if geo.available and abs(geo.k1_est) > 0.03 and (geo.k1_est * best_k1 > 0):
        conf = min(0.98, max(conf, geo.confidence * 0.92))

    # 严格「RANSAC 共识 + 跨象限 + 真直线否决」五重放行门限，且对现代智能手机直出进一步收紧防误弯
    modern_phone = _is_modern_precorrected_device(exif) and not cropped_mode
    k1_thresh = 0.070 if modern_phone else 0.042
    imp_thresh = 0.32 if modern_phone else 0.20
    dir_thresh = 0.80 if modern_phone else 0.75
    min_lines_req = 5 if modern_phone else 3
    min_quad_req = 1 if cropped_mode else 2

    has_real_curve_distortion = (
        not straight_veto
        and abs(best_k1) >= k1_thresh
        and eff_inlier_cnt >= min_lines_req
        and quad_coverage >= min_quad_req
        and improvement >= imp_thresh
        and dir_consistency >= dir_thresh
    )

    diag.recommended_cx = round(best_cx, 3)
    diag.recommended_cy = round(best_cy, 3)
    diag.straight_anchor_count = int(np.sum(is_straight_anchor))
    diag.inlier_count = int(np.sum(inlier_mask))
    diag.quadrant_coverage = int(quad_coverage)

    if not has_real_curve_distortion:
        diag.recommended_k1 = 0.0
        diag.recommended_k2 = 0.0
        diag.recommended_k3 = 0.0
        diag.straightness_improvement = round(improvement, 3)
        veto_note = f"（真直线保护阀已拦截 {diag.straight_anchor_count} 条原生直边防拉弯）" if straight_veto else ""

        if abs(rec_pitch) >= 1.0 or abs(rec_roll) >= 0.5 or rec_vol > 0.0:
            diag.distortion_type = "📱 原图直线已较笔直（仅需纯直线 3D 移轴扶正）"
            diag.confidence = round(max(0.75, geo.confidence if geo.available else 0.78), 2)
            diag.needs_correction = True
            face_note = "，并已开启不弯背景的「纯局部护脸」" if rec_vol_mode == "portrait_mesh" else ""
            diag.reason = (
                f"已核验 {len(curves)} 条结构边缘，原图直线本身已笔直{veto_note}（已锁定 k1=0 防反弯）；"
                f"仅需执行无弯线 3D 移轴扶正（Pitch {rec_pitch:+.1f}° / Roll {rec_roll:+.1f}°{face_note}），"
                f"扶正后横竖斜线 100% 保持笔直。"
            )
        else:
            diag.distortion_type = "画面直线笔直端正，无明显畸变"
            diag.confidence = round(max(0.78, geo.confidence if geo.available else 0.80), 2)
            diag.needs_correction = False
            diag.reason = (
                f"已核验 {len(curves)} 条结构边缘{veto_note}"
                + (f"及 {geo.summary}" if geo.available else "")
                + "，原图线条笔直端正（已锁定 k1=0 防把直线拉弯）；若某条边仍需手动拉直，可用「✏️ 画线标定」点 3 下。"
            )
    else:
        diag.recommended_k1 = round(best_k1, 3)
        diag.recommended_k2 = round(best_k2, 3)
        diag.recommended_k3 = round(best_k3, 3)
        diag.straightness_improvement = round(improvement, 3)
        diag.confidence = round(max(0.60, min(0.98, conf)), 2)
        diag.needs_correction = True
        if best_k1 <= -0.35:
            diag.distortion_type = "重度桶形 / 鱼眼弯线畸变"
        elif best_k1 <= -0.11:
            diag.distortion_type = "明显桶形弯线畸变（未预矫广角镜头）"
        elif best_k1 < 0:
            diag.distortion_type = "轻度桶形残余弯线畸变"
        else:
            diag.distortion_type = "枕形弯线畸变（长焦镜头特征）"

        crop_note = f"；已推算偏心光心 ({best_cx:.2f}, {best_cy:.2f})" if cropped_mode else ""
        geo_note = f"；{geo.summary}" if geo.available else ""
        diag.reason = (
            f"RANSAC 跨 {quad_coverage} 象限共识确认真实弯线（{eff_inlier_cnt}/{len(curves)} 条为一致结构边缘，已剔除 {len(curves) - diag.inlier_count} 条干扰），"
            f"去弯后直线度提升 {improvement * 100:.1f}%{crop_note}{geo_note}。"
        )

    # 共识内点排在前面（绿色实线），外点紧随其后（灰色虚线），方便用户在画面上直观点击剔除/启用
    ordered_idx = list(np.where(inlier_mask)[0]) + list(np.where(~inlier_mask)[0])
    top_idx = ordered_idx[:24]
    diag.detected_curves = [(curves[i] / scale).astype(np.float32) for i in top_idx]
    if not has_real_curve_distortion:
        # 锁定 k1=0 时，所有原生直边标 True 展示绿色安心线
        diag.curve_inlier_mask = [bool(is_straight_anchor[i] or inlier_mask[i]) for i in top_idx]
    else:
        diag.curve_inlier_mask = [bool(inlier_mask[i]) for i in top_idx]
    return diag


def diagnosis_to_params(
    diag: DistortionDiagnosis,
    auto_crop: bool = True,
    ensure_even_size: bool = False,
    include_upright: bool = True,
    include_volume: bool = True,
) -> UndistortParams:
    """将三引擎融合诊断结果直接转为可执行的 UndistortParams（一键全维矫正）。"""
    lf = diag.lensfun_profile
    if not diag.needs_correction and lf is None:
        return UndistortParams(auto_crop=auto_crop, ensure_even_size=ensure_even_size)

    return UndistortParams(
        k1=0.0 if lf is not None else diag.recommended_k1,
        k2=0.0 if lf is not None else diag.recommended_k2,
        k3=0.0 if lf is not None else diag.recommended_k3,
        pitch_deg=diag.recommended_pitch_deg if include_upright else 0.0,
        roll_deg=diag.recommended_roll_deg if include_upright else 0.0,
        volume_fix=diag.recommended_volume_fix if include_volume else 0.0,
        volume_mode=diag.recommended_volume_mode if include_volume else "rectilinear",
        auto_crop=auto_crop,
        ensure_even_size=ensure_even_size,
        cx_norm=diag.recommended_cx,
        cy_norm=diag.recommended_cy,
        focal_scale=diag.recommended_focal_scale,
        lensfun_model=lf.model if lf is not None else "",
        lf_a=lf.a if lf is not None else 0.0,
        lf_b=lf.b if lf is not None else 0.0,
        lf_c=lf.c if lf is not None else 0.0,
        lf_k1=lf.k1 if lf is not None else 0.0,
        lf_k2=lf.k2 if lf is not None else 0.0,
        lensfun_name=lf.display_name if lf is not None else "",
        lf_crop_ratio=lf.radius_scale if lf is not None else 1.0,
    )


# ==================== 真实 FOV 广角体积修复与 Lensfun 融合映射 ====================

def _lensfun_forward_ratio(r_half: np.ndarray, params: UndistortParams) -> np.ndarray:
    """Lensfun 正向映射 r_distorted / r_undistorted（r 以半短边归一化）。"""
    m = params.lensfun_model
    if m == "ptlens":
        return params.lf_a * (r_half ** 3) + params.lf_b * (r_half ** 2) + params.lf_c * r_half + (1.0 - params.lf_a - params.lf_b - params.lf_c)
    if m == "poly3":
        return params.lf_k1 * (r_half ** 2) + (1.0 - params.lf_k1)
    if m == "poly5":
        r2 = r_half * r_half
        return 1.0 + params.lf_k1 * r2 + params.lf_k2 * (r2 * r2)
    return np.ones_like(r_half)


def _lensfun_undistort_pixels(pts: np.ndarray, w: int, h: int, K: np.ndarray, params: UndistortParams) -> np.ndarray:
    """将原图畸变像素点按 Lensfun 实测模型（计入机身裁切系数换算）牛顿求逆回理想无畸变归一化坐标 (xu, yu)。"""
    cx, cy = K[0, 2], K[1, 2]
    f = K[0, 0]
    half_short = max(1.0, 0.5 * float(min(w, h)))
    crop_ratio = float(max(0.15, min(4.0, getattr(params, "lf_crop_ratio", 1.0))))
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rd = (np.sqrt(dx * dx + dy * dy) / half_short) * crop_ratio
    ru = rd.copy()
    for _ in range(7):
        ratio = _lensfun_forward_ratio(ru, params)
        f_val = ru * ratio - rd
        eps = 1e-4
        ratio_p = _lensfun_forward_ratio(ru + eps, params)
        df = ((ru + eps) * ratio_p - ru * ratio) / eps
        df = np.where(np.abs(df) < 0.12, np.sign(df + 1e-9) * 0.12, df)
        ru = np.clip(ru - np.clip(f_val / df, -0.35, 0.35), 0.0, 5.0)
    scale = np.where(rd > 1e-9, ru / np.maximum(rd, 1e-9), 1.0)
    ux_px = dx * scale
    uy_px = dy * scale
    return np.stack([ux_px / f, uy_px / f], axis=1)


def _forward_volume_projection(
    xr: np.ndarray,
    yr: np.ndarray,
    d: float,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """正向广角体积抗拉伸投影 (xr, yr) -> (xp, yp)。

    - rectilinear / portrait_mesh: 背景严格保持直线投影（横竖斜线 100% 不弯曲）。
    - stereographic: 球极保角投影，局部圆 100% 保持正圆，解决广角合影边缘人被拉肥拉歪。
    - dxo_adaptive: 全局 Panini + 四角收敛体积压缩（保竖线笔直但会微弯水平横线）。
    """
    if d <= 1e-4 or mode in ("rectilinear", "portrait_mesh"):
        return xr, yr

    if mode == "stereographic":
        alpha = max(0.0, min(1.0, float(d)))
        r2 = xr * xr + yr * yr
        s = 2.0 / (1.0 + np.sqrt(np.maximum(1.0 + alpha * r2, 1e-8)))
        return xr * s, yr * s

    if mode != "dxo_adaptive":
        return xr, yr

    d_clamped = max(0.0, min(0.92, float(d)))
    sec_t = np.sqrt(1.0 + xr * xr)
    cos_t = 1.0 / sec_t
    sin_t = xr * cos_t
    S = (d_clamped + 1.0) / (d_clamped + cos_t)
    xp = S * sin_t

    # DxO 风格四角纵向柔和抗拉伸因子：在中心 y≈0 处为 1.0（完全无形变），在极远四角温和回弹
    y_panini = S * yr * cos_t
    alpha_v = 0.28 * d_clamped
    v_comp = 1.0 / np.power(1.0 + alpha_v * (yr * yr) / (1.0 + 0.5 * yr * yr), 0.42)
    yp = y_panini * v_comp
    return xp, yp


def _inverse_volume_projection(
    xp: np.ndarray,
    yp: np.ndarray,
    d: float,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """高精度可逆广角体积反投影 (xp, yp) -> (xr, yr)，与正向严格互逆。"""
    if d <= 1e-4 or mode in ("rectilinear", "portrait_mesh"):
        return xp, yp

    if mode == "stereographic":
        alpha = max(0.0, min(1.0, float(d)))
        rp2 = xp * xp + yp * yp
        denom = np.maximum(0.08, 1.0 - 0.25 * alpha * rp2)
        return xp / denom, yp / denom

    if mode != "dxo_adaptive":
        return xp, yp

    d_clamped = max(0.0, min(0.92, float(d)))
    # 1. 解析求逆水平方位角 theta
    k = xp / (d_clamped + 1.0)
    k2 = k * k
    a_q = k2 + 1.0
    b_q = 2.0 * d_clamped * k2
    c_q = d_clamped * d_clamped * k2 - 1.0
    disc = np.maximum(0.0, b_q * b_q - 4.0 * a_q * c_q)
    cos_t = np.clip((-b_q + np.sqrt(disc)) / (2.0 * a_q), 0.05, 1.0)
    sin_t = k * (d_clamped + cos_t)
    xr = sin_t / cos_t
    S = (d_clamped + 1.0) / (d_clamped + cos_t)

    # 2. 4 步固定点迭代精确求逆纵向四角柔和压缩
    y_base = yp / np.maximum(S * cos_t, 1e-5)
    alpha_v = 0.28 * d_clamped
    yr = y_base.copy()
    for _ in range(4):
        y2 = yr * yr
        v_comp = 1.0 / np.power(1.0 + alpha_v * y2 / (1.0 + 0.5 * y2), 0.42)
        yr = y_base / np.maximum(v_comp, 0.25)
    return xr, yr


def _apply_portrait_conformal_mesh(
    xr: np.ndarray,
    yr: np.ndarray,
    volume_fix: float,
    projected_centers_radii: Sequence[Tuple[float, float, float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """局部人像/主体抗各向异性拉伸逆映射（背景直线完全不动，仅把边缘被广角径向拉肥的人像压缩回正圆比例）。

    数学方向：
    广角针孔边缘径向相对拉长为 sec(theta) = sqrt(1 + r_c^2) > 1，
    因此在逆映射（输出坐标 -> 源图坐标）中，必须使沿径向方向步进更密集 (lambda > 1)，
    即 sr_delta = lambda * out_delta，才能在输出画幅上将拉肥拉斜的人像真实收窄回正。
    """
    if not projected_centers_radii or volume_fix <= 1e-3:
        return xr, yr

    vf = max(0.0, min(1.0, float(volume_fix)))
    shift_x = np.zeros_like(xr, dtype=np.float64)
    shift_y = np.zeros_like(yr, dtype=np.float64)

    for (cx_c, cy_c, rx_c, ry_c) in projected_centers_radii:
        r_c = math.hypot(cx_c, cy_c)
        if r_c < 0.14:
            continue
        ux = cx_c / r_c
        uy = cy_c / r_c
        radial_stretch = math.sqrt(1.0 + r_c * r_c)
        lam = 1.0 + vf * min(0.55, radial_stretch - 1.0)
        if lam <= 1.002:
            continue

        # 覆盖头+颈+肩部，过渡光滑绝不制造局部褶皱或撕裂
        sigma_x = max(0.14, rx_c * 1.65)
        sigma_y = max(0.18, ry_c * 2.10)
        cy_body = cy_c + 0.30 * ry_c

        dx = xr - cx_c
        dy_c = yr - cy_c
        dy_body = yr - cy_body
        w = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy_body / sigma_y) ** 2))
        delta_u = dx * ux + dy_c * uy
        # lambda > 1：向径向外侧扩展采样，输出图中人脸径向宽度真实收缩 1/lambda 倍！
        factor = w * (lam - 1.0) * delta_u
        shift_x += factor * ux
        shift_y += factor * uy

    return xr + shift_x, yr + shift_y


def _project_source_pixel_to_canonical(
    pts: np.ndarray,
    w: int,
    h: int,
    K: np.ndarray,
    dist: np.ndarray,
    R: np.ndarray,
    params: UndistortParams,
) -> np.ndarray:
    """正向映射原图像素点 -> (Lensfun/全阶去畸变 -> 3D 移轴旋转 -> DxO 广角体积修复) 规范平面坐标。"""
    if params.has_lensfun():
        undist_norm = _lensfun_undistort_pixels(pts, w, h, K, params)
    else:
        undist_norm = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist).reshape(-1, 2)

    ones = np.ones((len(undist_norm), 1), dtype=np.float64)
    rays = np.hstack([undist_norm, ones])
    rot = rays @ R.T
    z = np.where(np.abs(rot[:, 2]) < 1e-4, 1e-4, rot[:, 2])
    xr = rot[:, 0] / z
    yr = rot[:, 1] / z

    xp, yp = _forward_volume_projection(xr, yr, params.volume_fix, params.volume_mode)
    return np.stack([xp, yp], axis=1)


def build_undistort_maps(
    img_shape: Tuple[int, int],
    params: UndistortParams,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], np.ndarray, np.ndarray]:
    """构建融合单次 remap 查找表（Lensfun/全阶畸变 + 3D 移轴扶正 + 真实 FOV 体积修复 + 护脸弹性场）。"""
    h, w = img_shape[:2]
    K = build_camera_matrix(w, h, params.cx_norm, params.cy_norm, params.focal_scale)
    dist = np.array([params.k1, params.k2, params.p1, params.p2, params.k3], dtype=np.float64)

    has_advanced = (
        params.has_lensfun()
        or abs(params.pitch_deg) > 1e-3
        or abs(params.yaw_deg) > 1e-3
        or abs(params.roll_deg) > 1e-3
        or (params.volume_mode != "rectilinear" and abs(params.volume_fix) > 1e-3)
        or abs(params.cx_norm - 0.5) > 0.015
        or abs(params.cy_norm - 0.5) > 0.015
        or abs(params.focal_scale - 1.0) > 0.02
    )

    if not has_advanced:
        alpha = 0.0 if params.auto_crop else float(max(0.0, min(1.0, params.zoom_balance if params.zoom_balance > 0 else 1.0)))
        new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
        map_x, map_y = cv2.initUndistortRectifyMap(K, dist, None, new_K, (w, h), cv2.CV_32FC1)
        rx, ry, rw, rh = roi
        if not params.auto_crop or rw < w * 0.35 or rh < h * 0.35:
            rx, ry, rw, rh = 0, 0, w, h
        if params.ensure_even_size:
            rw = max(2, rw - (rw % 2))
            rh = max(2, rh - (rh % 2))
        return (
            np.ascontiguousarray(map_x[ry : ry + rh, rx : rx + rw]),
            np.ascontiguousarray(map_y[ry : ry + rh, rx : rx + rw]),
            (rx, ry, rw, rh),
            K,
            new_K,
        )

    R = _rotation_matrix_3d(params.pitch_deg, params.yaw_deg, params.roll_deg)
    R_inv = R.T

    n_s = 36
    xs_b = np.linspace(0, w - 1, n_s, dtype=np.float64)
    ys_b = np.linspace(0, h - 1, n_s, dtype=np.float64)
    p_top = _project_source_pixel_to_canonical(np.stack([xs_b, np.zeros_like(xs_b)], axis=1), w, h, K, dist, R, params)
    p_bot = _project_source_pixel_to_canonical(np.stack([xs_b, np.full_like(xs_b, h - 1.0)], axis=1), w, h, K, dist, R, params)
    p_left = _project_source_pixel_to_canonical(np.stack([np.zeros_like(ys_b), ys_b], axis=1), w, h, K, dist, R, params)
    p_right = _project_source_pixel_to_canonical(np.stack([np.full_like(ys_b, w - 1.0), ys_b], axis=1), w, h, K, dist, R, params)

    if params.auto_crop:
        x_min = float(np.max(p_left[:, 0]))
        x_max = float(np.min(p_right[:, 0]))
        y_min = float(np.max(p_top[:, 1]))
        y_max = float(np.min(p_bot[:, 1]))
        all_p = np.vstack([p_top, p_bot, p_left, p_right])
        full_sx = float(np.max(all_p[:, 0]) - np.min(all_p[:, 0]))
        full_sy = float(np.max(all_p[:, 1]) - np.min(all_p[:, 1]))
        if (x_max - x_min) < full_sx * 0.25 or (y_max - y_min) < full_sy * 0.25:
            x_min, y_min = float(np.min(all_p[:, 0])), float(np.min(all_p[:, 1]))
            x_max, y_max = float(np.max(all_p[:, 0])), float(np.max(all_p[:, 1]))
    else:
        all_p = np.vstack([p_top, p_bot, p_left, p_right])
        x_min, y_min = float(np.min(all_p[:, 0])), float(np.min(all_p[:, 1]))
        x_max, y_max = float(np.max(all_p[:, 0])), float(np.max(all_p[:, 1]))

    rw = w - (w % 2) if params.ensure_even_size else w
    rh = h - (h % 2) if params.ensure_even_size else h
    span_x = max(1e-5, x_max - x_min)
    span_y = max(1e-5, y_max - y_min)

    scale_px = max(rw / span_x, rh / span_y) if params.auto_crop else min(rw / span_x, rh / span_y)
    mid_x = 0.5 * (x_min + x_max)
    mid_y = 0.5 * (y_min + y_max)

    u_grid = (np.arange(rw, dtype=np.float64) - rw * 0.5) / scale_px + mid_x
    v_grid = (np.arange(rh, dtype=np.float64) - rh * 0.5) / scale_px + mid_y
    xp, yp = np.meshgrid(u_grid, v_grid)

    # Step A：逆 DxO 广角体积修复
    xr, yr = _inverse_volume_projection(xp, yp, params.volume_fix, params.volume_mode)

    # Step A2：若开启人像局部护脸模式，先把源图人脸框精确投影到当前 (xr, yr) 规范平面后再施加方向正确的逆缩放
    if params.volume_mode == "portrait_mesh" and params.subject_boxes and params.volume_fix > 1e-3:
        proj_boxes: List[Tuple[float, float, float, float]] = []
        for (bx0, by0, bx1, by1) in params.subject_boxes:
            sample_px = np.array(
                [
                    [0.5 * (bx0 + bx1) * w, 0.5 * (by0 + by1) * h],
                    [bx0 * w, by0 * h],
                    [bx1 * w, by1 * h],
                ],
                dtype=np.float64,
            )
            p_c = _project_source_pixel_to_canonical(sample_px, w, h, K, dist, R, params)
            cx_c, cy_c = float(p_c[0, 0]), float(p_c[0, 1])
            rx_c = max(0.04, 0.5 * abs(float(p_c[2, 0] - p_c[1, 0])))
            ry_c = max(0.04, 0.5 * abs(float(p_c[2, 1] - p_c[1, 1])))
            proj_boxes.append((cx_c, cy_c, rx_c, ry_c))
        xr, yr = _apply_portrait_conformal_mesh(xr, yr, params.volume_fix, proj_boxes)

    # Step B：逆 3D 移轴旋转 R^T -> 理想无畸变归一化坐标 (xu, yu)
    vx = R_inv[0, 0] * xr + R_inv[0, 1] * yr + R_inv[0, 2]
    vy = R_inv[1, 0] * xr + R_inv[1, 1] * yr + R_inv[1, 2]
    vz = R_inv[2, 0] * xr + R_inv[2, 1] * yr + R_inv[2, 2]
    vz = np.where(np.abs(vz) < 1e-5, 1e-5, vz)
    xu = vx / vz
    yu = vy / vz

    # Step C：正向镜头畸变（Lensfun 实验室实测模型含机身裁切系数换算 或 全阶 Brown-Conrady [k1,k2,p1,p2,k3]）
    if params.has_lensfun():
        half_short = max(1.0, 0.5 * float(min(w, h)))
        crop_ratio = float(max(0.15, min(4.0, getattr(params, "lf_crop_ratio", 1.0))))
        ux_px = K[0, 0] * xu
        uy_px = K[1, 1] * yu
        r_half = (np.sqrt(ux_px * ux_px + uy_px * uy_px) / half_short) * crop_ratio
        ratio = _lensfun_forward_ratio(r_half, params)
        map_x = (ux_px * ratio + K[0, 2]).astype(np.float32)
        map_y = (uy_px * ratio + K[1, 2]).astype(np.float32)
    else:
        r2 = xu * xu + yu * yu
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6
        xd = xu * radial + 2.0 * params.p1 * xu * yu + params.p2 * (r2 + 2.0 * xu * xu)
        yd = yu * radial + params.p1 * (r2 + 2.0 * yu * yu) + 2.0 * params.p2 * xu * yu
        map_x = (K[0, 0] * xd + K[0, 2]).astype(np.float32)
        map_y = (K[1, 1] * yd + K[1, 2]).astype(np.float32)

    new_K = np.array(
        [[scale_px, 0.0, rw * 0.5 - mid_x * scale_px], [0.0, scale_px, rh * 0.5 - mid_y * scale_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return np.ascontiguousarray(map_x), np.ascontiguousarray(map_y), (0, 0, rw, rh), K, new_K


def undistort_image(
    img_bgr: np.ndarray,
    params: UndistortParams,
    use_opencl: bool = True,
) -> np.ndarray:
    """对单张图像执行单次 GPU/OpenCL 全阶去畸变 + Lensfun + 移轴扶正 + 广角体积修复。"""
    if params.is_identity():
        return img_bgr.copy()

    # 若用户启用人像护脸模式但未传人脸框，自动检测一次（4通道 BGRA 自动切前3通道）
    eff_params = params
    if params.volume_mode == "portrait_mesh" and not params.subject_boxes and params.volume_fix > 1e-3:
        bgr_for_det = img_bgr[:, :, :3] if (img_bgr.ndim == 3 and img_bgr.shape[2] == 4) else img_bgr
        boxes = detect_edge_face_boxes(bgr_for_det)
        if boxes:
            eff_params = UndistortParams(**{**params.__dict__, "subject_boxes": boxes})

    map_x, map_y, _, _, _ = build_undistort_maps(img_bgr.shape[:2], eff_params)
    if use_opencl and cv2.ocl.useOpenCL():
        u_src = cv2.UMat(img_bgr)
        u_mx = cv2.UMat(map_x)
        u_my = cv2.UMat(map_y)
        u_dst = cv2.remap(u_src, u_mx, u_my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        return u_dst.get()
    return cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def build_combined_undistort_perspective_maps(
    src_shape: Tuple[int, int],
    undistort_params: UndistortParams,
    perspective_params: PerspectiveParams,
    points_in_undistorted_space: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """将「全阶去畸变 + 四点透视拉平」融合成单张 (map_x, map_y) 查找表。"""
    h, w = src_shape[:2]
    is_id = undistort_params.is_identity()
    if is_id:
        rw = w - (w % 2) if undistort_params.ensure_even_size else w
        rh = h - (h % 2) if undistort_params.ensure_even_size else h
        umap_x, umap_y = None, None
    else:
        umap_x, umap_y, (_, _, rw, rh), _, _ = build_undistort_maps((h, w), undistort_params)

    target_shape = (rh, rw) if points_in_undistorted_space else (h, w)
    ordered = resolve_points_for_shape(perspective_params, target_shape)
    out_w, out_h = compute_output_size(
        ordered,
        target_shape,
        aspect_mode=perspective_params.aspect_mode,
        custom_width=perspective_params.custom_width,
        custom_height=perspective_params.custom_height,
        ensure_even=perspective_params.ensure_even_size or undistort_params.ensure_even_size,
    )
    dst_pts = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H_inv = cv2.getPerspectiveTransform(dst_pts, ordered).astype(np.float64)

    xs = np.arange(out_w, dtype=np.float64)
    ys = np.arange(out_h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    denom = H_inv[2, 0] * gx + H_inv[2, 1] * gy + H_inv[2, 2]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    px = ((H_inv[0, 0] * gx + H_inv[0, 1] * gy + H_inv[0, 2]) / denom).astype(np.float32)
    py = ((H_inv[1, 0] * gx + H_inv[1, 1] * gy + H_inv[1, 2]) / denom).astype(np.float32)

    if is_id or umap_x is None or umap_y is None:
        return np.ascontiguousarray(px), np.ascontiguousarray(py), (out_w, out_h)

    combined_x = cv2.remap(umap_x, px, py, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    combined_y = cv2.remap(umap_y, px, py, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(combined_x), np.ascontiguousarray(combined_y), (out_w, out_h)
