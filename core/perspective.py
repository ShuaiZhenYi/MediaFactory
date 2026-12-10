"""四点透视矫正（拍照黑板/白板/PPT/文档拍平）核心算法模块。

核心能力：
1. 四角点自动顺时针排序（左上 -> 右上 -> 右下 -> 左下），防止点错顺序导致画面扭曲
2. 基于针孔透视几何（Zhang & He 2007）估算目标真实长宽比，避免斜拍黑板被拉扁/拉长
3. 一键自动检测黑板/白板/文档四边形轮廓
4. 黑板粉笔字增强 / 白板去阴影漂白 / 投影锐化模式
5. 预计算 OpenCV remap 查找表（支持单次融合「去畸变 + 四点透视矫正」，加速视频处理并减少插值画质损失）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class PerspectiveParams:
    """四点透视矫正配置参数。"""

    # 四个角点，在参考分辨率坐标系下的像素坐标 [(x, y) * 4]
    points: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    # 比例模式: "auto" | "edge" | "16:9" | "4:3" | "a4_h" | "a4_v" | "custom"
    aspect_mode: str = "auto"
    custom_width: int = 0
    custom_height: int = 0
    # 画质增强模式: "none" | "blackboard" | "whiteboard" | "sharpen"
    enhance_mode: str = "none"
    # 视频要求偶数尺寸
    ensure_even_size: bool = False
    # 标注角点时的参考素材尺寸 (ref_w, ref_h)；批处理不同分辨率素材时自动按比例映射四点，防止取错区域或越界
    reference_size: Optional[Tuple[int, int]] = None
    # 显式标记 points 是否为 [0, 1] 归一化坐标
    normalized: bool = False


# 单张透视输出最大像素预算（6400 万像素 ≈ 512 MiB LUT float32），防止恶意或误填 8192x8192 导致 OOM
MAX_PERSPECTIVE_PIXELS = 64_000_000


def validate_quad_points(pts: Sequence[Sequence[float]], min_area: float = 16.0) -> np.ndarray:
    """校验四边形四个角点的合法性（有限数值、无重复点、非共线、有效面积），返回顺时针排序的 (4, 2) float32。"""
    arr = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(arr)):
        raise ValueError("透视四角点包含非法非有限坐标（NaN/Inf），请重新选择角点")
    # 检查重复点或近重合点
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(arr[i] - arr[j])) < 2.0:
                raise ValueError("透视四角点存在重合或距离过近的角点，请重新调整 4 个角点")

    ordered = order_quad_points(arr)
    area = float(cv2.contourArea(ordered))
    if area < min_area:
        raise ValueError(f"透视四边形面积过小或四点近共线（面积={area:.1f} px²），请重新选择 4 个角点")

    # 检查任意连续三点是否近共线
    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        p2 = ordered[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            raise ValueError("透视四边形存在零长度边，请重新选择角点")
        sin_a = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / (n1 * n2)
        if sin_a < 0.03:
            raise ValueError("透视四角点存在近似共线的角，无法构造稳健单应矩阵，请重新选择角点")
    return ordered


def resolve_points_for_shape(params: PerspectiveParams, src_shape: Tuple[int, int]) -> np.ndarray:
    """将 PerspectiveParams.points 安全映射到目标素材 (h, w) 坐标系并校验合法性。"""
    img_h, img_w = int(src_shape[0]), int(src_shape[1])
    raw = np.asarray(params.points, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(raw)):
        raise ValueError("透视四角点包含非法非有限坐标（NaN/Inf），请重新选择角点")

    # 支持显式 normalized=True 或全在 [0, 1] 区间且无 reference_size 的归一化坐标
    is_norm = bool(params.normalized) or (
        params.reference_size is None
        and img_w >= 16
        and img_h >= 16
        and float(np.min(raw)) >= 0.0
        and float(np.max(raw)) <= 1.0
    )
    if is_norm:
        raw = raw.copy()
        raw[:, 0] *= float(img_w)
        raw[:, 1] *= float(img_h)
    elif params.reference_size is not None:
        ref_w, ref_h = int(params.reference_size[0]), int(params.reference_size[1])
        if ref_w > 0 and ref_h > 0 and (ref_w != img_w or ref_h != img_h):
            sx = float(img_w) / float(ref_w)
            sy = float(img_h) / float(ref_h)
            raw = raw.copy()
            raw[:, 0] *= sx
            raw[:, 1] *= sy

    if img_w > 1 and img_h > 1:
        raw = raw.copy()
        raw[:, 0] = np.clip(raw[:, 0], 0.0, float(img_w - 1))
        raw[:, 1] = np.clip(raw[:, 1], 0.0, float(img_h - 1))
    return validate_quad_points(raw)


def order_quad_points(pts: Sequence[Sequence[float]]) -> np.ndarray:
    """将任意顺序的 4 个点按 [左上, 右上, 右下, 左下] 顺时针排序，返回 shape=(4,2) float32。"""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - center[1], arr[:, 0] - center[0])
    # 图像坐标系 y 向下：从左上角开始顺时针排序
    order = np.argsort(angles)
    ordered = arr[order]
    # 找到 (x + y) 最小的点作为左上角并循环移位
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_idx, axis=0)
    # 校验叉积方向（确保顺时针：在 y 向下坐标系中 (TR-TL) x (BL-TL) > 0）
    v1 = ordered[1] - ordered[0]
    v2 = ordered[3] - ordered[0]
    if v1[0] * v2[1] - v1[1] * v2[0] < 0:
        ordered = np.array([ordered[0], ordered[3], ordered[2], ordered[1]], dtype=np.float32)
    return ordered


def _estimate_zhang_he_aspect(ordered_pts: np.ndarray, img_w: int, img_h: int) -> Optional[float]:
    """根据针孔相机投影几何反推真实矩形宽高比 (W / H)。"""
    u0, v0 = img_w * 0.5, img_h * 0.5
    # 顺时针顺序: m1=TL, m2=TR, m4=BR, m3=BL (注意公式索引约定)
    m1 = np.array([ordered_pts[0, 0] - u0, ordered_pts[0, 1] - v0, 1.0], dtype=np.float64)
    m2 = np.array([ordered_pts[1, 0] - u0, ordered_pts[1, 1] - v0, 1.0], dtype=np.float64)
    m4 = np.array([ordered_pts[2, 0] - u0, ordered_pts[2, 1] - v0, 1.0], dtype=np.float64)
    m3 = np.array([ordered_pts[3, 0] - u0, ordered_pts[3, 1] - v0, 1.0], dtype=np.float64)

    denom = np.dot(np.cross(m1, m4), m3)
    if abs(denom) < 1e-8:
        return None
    k2 = np.dot(np.cross(m1, m4), m2) / denom
    k3 = np.dot(np.cross(m1, m4), m3) / denom  # = 1? 改用标准公式
    # 标准 Zhang-He 标量系数
    denom2 = np.dot(np.cross(m2, m4), m3)
    if abs(denom2) < 1e-8:
        return None
    k2 = np.dot(np.cross(m1, m4), m3) / denom2
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2) if abs(np.dot(np.cross(m3, m4), m2)) > 1e-8 else 0.0

    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1

    n21, n22, n23 = n2
    n31, n32, n33 = n3

    # 当透视变形极小（几乎正对拍摄）时 n23*n33 趋近于 0，直接回退边长法更稳健
    if abs(n23 * n33) < 1e-6:
        return None

    f2 = -(n21 * n31 + n22 * n32) / (n23 * n33)
    if f2 <= 0 or not math.isfinite(f2):
        return None

    num = (n21 * n21 + n22 * n22) + f2 * (n23 * n23)
    den = (n31 * n31 + n32 * n32) + f2 * (n33 * n33)
    if den <= 1e-12 or num <= 0:
        return None

    ratio = math.sqrt(num / den)
    if 0.25 <= ratio <= 5.0:
        return ratio
    return None


def compute_output_size(
    ordered_pts: np.ndarray,
    img_shape: Tuple[int, int],
    aspect_mode: str = "auto",
    custom_width: int = 0,
    custom_height: int = 0,
    ensure_even: bool = False,
) -> Tuple[int, int]:
    """根据四点坐标与比例模式计算最佳输出分辨率 (out_w, out_h)。"""
    img_h, img_w = img_shape[:2]
    top_w = float(np.linalg.norm(ordered_pts[1] - ordered_pts[0]))
    bot_w = float(np.linalg.norm(ordered_pts[2] - ordered_pts[3]))
    left_h = float(np.linalg.norm(ordered_pts[3] - ordered_pts[0]))
    right_h = float(np.linalg.norm(ordered_pts[2] - ordered_pts[1]))

    max_w = max(top_w, bot_w, 64.0)
    max_h = max(left_h, right_h, 64.0)
    edge_ratio = max_w / max_h

    if aspect_mode == "custom" and custom_width > 0 and custom_height > 0:
        out_w, out_h = int(custom_width), int(custom_height)
    else:
        fixed_ratios = {
            "16:9": 16.0 / 9.0,
            "4:3": 4.0 / 3.0,
            "a4_h": 1.41421356,
            "a4_v": 1.0 / 1.41421356,
        }
        if aspect_mode in fixed_ratios:
            target_ratio = fixed_ratios[aspect_mode]
        elif aspect_mode == "auto":
            geo_ratio = _estimate_zhang_he_aspect(ordered_pts, img_w, img_h)
            # 防止极端透视下几何反推过度偏离，限制在边长比的 0.5x~2.0x 内
            if geo_ratio is not None and (0.5 * edge_ratio <= geo_ratio <= 2.2 * edge_ratio):
                target_ratio = geo_ratio
            else:
                target_ratio = edge_ratio
        else:
            target_ratio = edge_ratio

        # 保持最高清晰度：以较长边像素密度为基准，不丢信息也不过度放大
        area_scale = max(max_w * max_h, 64.0 * 64.0)
        if target_ratio >= 1.0:
            out_w = int(round(max(max_w, math.sqrt(area_scale * target_ratio))))
            out_h = int(round(out_w / target_ratio))
        else:
            out_h = int(round(max(max_h, math.sqrt(area_scale / target_ratio))))
            out_w = int(round(out_h * target_ratio))

        # 限制单边最大分辨率防止极端输入爆内存
        max_cap = max(img_w, img_h, 4096)
        if max(out_w, out_h) > max_cap:
            scale = max_cap / float(max(out_w, out_h))
            out_w = int(round(out_w * scale))
            out_h = int(round(out_h * scale))

    out_w = max(64, out_w)
    out_h = max(64, out_h)
    if out_w * out_h > MAX_PERSPECTIVE_PIXELS:
        raise ValueError(
            f"透视输出尺寸 {out_w}×{out_h}（{out_w * out_h / 1e6:.1f} MP）超出内存安全上限"
            f"（{MAX_PERSPECTIVE_PIXELS / 1e6:.0f} MP），请调小自定义分辨率。"
        )
    if ensure_even:
        out_w = out_w - (out_w % 2)
        out_h = out_h - (out_h % 2)
    return out_w, out_h


def detect_quad_auto(img_bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """自动检测图像中的最大主体四边形（如黑板、白板、PPT屏幕、纸张文档）。

    返回 (ordered_4pts_float32, detected_flag)。若未检测到明显轮廓，返回居中默认框与 False。
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 尝试多种边缘策略（Canny 中位数自适应 + 强边缘 + 自适应阈值）以提高黑板/白板检出率
    med = float(np.median(blur))
    low1 = int(max(10, 0.55 * med))
    high1 = int(min(255, 1.35 * med))
    edge_maps = [
        cv2.Canny(blur, low1, high1),
        cv2.Canny(blur, 30, 120),
        cv2.Canny(cv2.bilateralFilter(gray, 9, 75, 75), 40, 140),
    ]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    best_quad = None
    best_score = 0.0

    for edges in edge_maps:
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        closed = cv2.dilate(closed, kernel, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / img_area
            if ratio < 0.08 or ratio > 0.96:
                continue
            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    # 评分综合面积占比与矩形规整度
                    quad = order_quad_points(approx.reshape(4, 2))
                    # 过滤极窄细条
                    w1 = np.linalg.norm(quad[1] - quad[0])
                    h1 = np.linalg.norm(quad[3] - quad[0])
                    if min(w1, h1) < min(sw, sh) * 0.12:
                        continue
                    score = ratio
                    if score > best_score:
                        best_score = score
                        best_quad = quad
                    break

    if best_quad is not None:
        return (best_quad / scale).astype(np.float32), True

    # 未检出明显矩形时，返回柔和的默认选区，方便用户直接拖动微调
    mx, my = w * 0.12, h * 0.12
    default_quad = np.array(
        [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]],
        dtype=np.float32,
    )
    return default_quad, False


def enhance_board_image(img_bgr: np.ndarray, mode: str) -> np.ndarray:
    """对拍平后的黑板/白板/PPT 画面进行专项画质增强（支持 3 通道 BGR 与 4 通道 BGRA）。"""
    if not mode or mode == "none":
        return img_bgr

    if img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        enhanced_bgr = enhance_board_image(img_bgr[:, :, :3], mode)
        return np.dstack([enhanced_bgr, img_bgr[:, :, 3]])

    if mode == "blackboard":
        # 黑板增强：LAB 空间 CLAHE 抑制灯光反光并提升粉笔字对比度 + 轻度 USM 锐化
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        merged = cv2.merge([l_enh, a_ch, b_ch])
        res = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(res, (0, 0), 1.4)
        return cv2.addWeighted(res, 1.38, blur, -0.38, 0)

    if mode == "whiteboard":
        # 白板/纸质文档去阴影漂白：大尺度背景光照估计归一化 + 对比度增强
        h, w = img_bgr.shape[:2]
        ksize = max(31, int(min(h, w) * 0.06) | 1)
        # 在降采样图上估背景光照场以实现毫秒级速度
        scale = min(1.0, 600.0 / max(h, w))
        small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
        sk = max(15, int(ksize * scale) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        bg_small = cv2.GaussianBlur(bg_small, (sk, sk), 0)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else bg_small

        norm = np.clip((img_bgr.astype(np.float32) + 1.0) / (bg.astype(np.float32) + 1.0) * 248.0, 0, 255).astype(np.uint8)
        # 轻度拉深笔迹对比度
        lut = np.clip((np.arange(256, dtype=np.float32) - 18.0) * (255.0 / 225.0), 0, 255).astype(np.uint8)
        res = cv2.LUT(norm, lut)
        blur = cv2.GaussianBlur(res, (0, 0), 1.0)
        return cv2.addWeighted(res, 1.25, blur, -0.25, 0)

    if mode == "sharpen":
        blur = cv2.GaussianBlur(img_bgr, (0, 0), 1.5)
        return cv2.addWeighted(img_bgr, 1.45, blur, -0.45, 0)

    return img_bgr


def build_perspective_maps(
    src_shape: Tuple[int, int],
    params: PerspectiveParams,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """预计算四点透视矫正的 (map_x, map_y) 查找表与输出尺寸，便于视频逐帧零开销 GPU remap。"""
    ordered = resolve_points_for_shape(params, src_shape)
    out_w, out_h = compute_output_size(
        ordered,
        src_shape,
        aspect_mode=params.aspect_mode,
        custom_width=params.custom_width,
        custom_height=params.custom_height,
        ensure_even=params.ensure_even_size,
    )
    dst_pts = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    # 反向单应性矩阵：从输出平面坐标映射回原图坐标（全流程使用 float32 避免 64MP LUT 977MiB 峰值内存）
    max_pixels = 80_000_000
    if int(out_w) * int(out_h) > max_pixels:
        raise ValueError(f"透视输出尺寸过大 ({out_w}×{out_h})，超出单帧内存安全上限 ({max_pixels // 1_000_000} MP)")

    H_inv = cv2.getPerspectiveTransform(dst_pts, ordered).astype(np.float32)

    xs = np.arange(out_w, dtype=np.float32)
    ys = np.arange(out_h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    denom = H_inv[2, 0] * grid_x + H_inv[2, 1] * grid_y + H_inv[2, 2]
    denom = np.where(np.abs(denom) < np.float32(1e-7), np.float32(1e-7), denom)
    map_x = ((H_inv[0, 0] * grid_x + H_inv[0, 1] * grid_y + H_inv[0, 2]) / denom).astype(np.float32)
    map_y = ((H_inv[1, 0] * grid_x + H_inv[1, 1] * grid_y + H_inv[1, 2]) / denom).astype(np.float32)
    return map_x, map_y, (out_w, out_h)


def warp_perspective_image(
    img_bgr: np.ndarray,
    params: PerspectiveParams,
    use_opencl: bool = True,
) -> np.ndarray:
    """对单张图像执行四点透视拉平与可选画质增强。"""
    ordered = resolve_points_for_shape(params, img_bgr.shape[:2])
    out_w, out_h = compute_output_size(
        ordered,
        img_bgr.shape[:2],
        aspect_mode=params.aspect_mode,
        custom_width=params.custom_width,
        custom_height=params.custom_height,
        ensure_even=params.ensure_even_size,
    )
    dst_pts = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(ordered, dst_pts)

    if use_opencl and cv2.ocl.useOpenCL():
        u_src = cv2.UMat(img_bgr)
        u_dst = cv2.warpPerspective(u_src, H, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped = u_dst.get()
    else:
        warped = cv2.warpPerspective(img_bgr, H, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    return enhance_board_image(warped, params.enhance_mode)
