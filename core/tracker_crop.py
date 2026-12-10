"""人物 / 物品智能跟随剪切核心引擎（Smart Follow-Crop Engine v2）。

核心特性：
1. 自动人物/人脸一键检测（OpenCV Haar 人脸 + HOG 行人检测），支持鼠标任意框选人物或物品
2. 多通道频域相关滤波追踪器 + 永久身份证全画面重捕获（Global Re-Acquisition）：
   - 目标短暂遮挡或【完全离开镜头后再次回到画面任意位置】时，自动冻结模板防止漂移，
     通过全画面多尺度模板匹配 + HSV 色彩直方图校验 + 频域 PSR 复核 + 连续 2 帧确认自动重新锁定！
3. 影视级超平稳云台轨迹（离线去毛刺 -> 出画段智能停稳/缓动衔接 -> 云台死区 Deadband ->
   零相位双阶高斯平滑 -> 速度/加速度限幅）
4. 亚像素级 `cv2.warpAffine` 裁剪（OpenCL GPU 加速），彻底消除慢速跟拍时的 1 像素阶梯跳动！
5. 支持视频 NVENC 硬编码直出（保留原音轨）以及单张图片智能主角构图裁切
"""

from __future__ import annotations

import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .atomic_io import staged_output_path
from .hardware import (
    CREATE_NO_WINDOW,
    HardwareSettings,
    apply_opencl_setting,
    detect_hardware,
)
from .media_info import imread_unicode, imwrite_unicode, probe_media
from .video_io import (
    StderrDrainer,
    VideoFrameStream,
    adapt_encoder_for_hdr,
    build_color_metadata_args,
    drain_queue,
    get_with_abort,
    put_with_abort,
    resolve_container_video_codec,
    select_container_audio_args,
    terminate_process_safely,
)

ProgressCallback = Callable[[float, str], None]

# (x, y, w, h) 原图坐标
BBox = Tuple[float, float, float, float]
# (x, y, w, h) 亚像素浮点裁切窗口
CropRectF = Tuple[float, float, float, float]


@dataclass
class TrackCropParams:
    """人物/物品跟随剪切参数。"""

    # 初始选框 (x, y, w, h)，原图坐标
    init_bbox: BBox
    # 初始选框所在的视频帧号（图片为 0）
    init_frame_idx: int = 0
    # 初始选框所在的视频源时间戳（秒）；VFR 素材上优先按时间戳映射至 CFR 帧号，杜绝锚点错帧 (REG-05)
    init_time_sec: Optional[float] = None
    # 可选中途手动纠偏关键帧 {frame_idx: (x, y, w, h)}
    keyframes: Dict[int, BBox] = field(default_factory=dict)
    # 可选关键帧时间戳映射 {time_sec: (x, y, w, h)}，在 VFR 重采样流上精准对齐
    keyframe_times: Dict[float, BBox] = field(default_factory=dict)
    # 目标输出比例: "9:16" | "1:1" | "16:9" | "4:3" | "3:4" | "free"
    aspect_mode: str = "9:16"
    # 构图缩放/留白倍率
    view_scale: float = 2.4
    # 构图垂直偏置（-0.15 ~ +0.15，负数让人物头顶留白更舒适）
    vertical_bias: float = -0.04
    # 云台平滑阻尼: "tight" (紧跟) | "balanced" (标准云台) | "cinematic" (电影柔和) | "tripod" (三脚架死区极稳)
    smooth_level: str = "balanced"
    # 是否启用动态跟焦缩放（False 锁定统一裁切框最稳如滑轨）
    dynamic_zoom: bool = False
    # 目标离开镜头（出画/遮挡）时启用全画面主动重捕获
    enable_redetect: bool = True
    # 视频编码设置
    output_format: str = "mp4"
    video_codec: str = "h264"
    quality_crf: int = 20
    audio_mode: str = "copy"
    # 图片质量
    image_quality: int = 94


@dataclass
class TrackTrajectoryReport:
    """整段视频追踪统计信息（供界面直观反馈出画/重捕获情况）。"""

    total_frames: int = 0
    lost_frames: int = 0
    reacquired_count: int = 0


def detect_subject_boxes(img_bgr: np.ndarray) -> List[Tuple[BBox, str]]:
    """自动检测画面中的人物（优先人脸扩肩胸框，其次 HOG 全身行人，若环境缺级联分类器则启用肤色与轮廓启发式兜底）。"""
    h, w = img_bgr.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    results: List[Tuple[BBox, str]] = []

    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            face_cls = cv2.CascadeClassifier(cascade_path)
            faces = face_cls.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(28, 28))
            for fx, fy, fw, fh in faces:
                bx = max(0.0, (fx - fw * 0.65) / scale)
                by = max(0.0, (fy - fh * 0.45) / scale)
                bw = min(float(w) - bx, (fw * 2.3) / scale)
                bh = min(float(h) - by, (fh * 2.8) / scale)
                results.append(((bx, by, bw, bh), "检测到人物(人脸)"))

    if not results:
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            rects, weights = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.06)
            for (rx, ry, rw, rh), wt in zip(rects, weights):
                if float(wt) < 0.35:
                    continue
                bx = max(0.0, rx / scale)
                by = max(0.0, ry / scale)
                bw = min(float(w) - bx, rw / scale)
                bh = min(float(h) - by, rh / scale)
                results.append(((bx, by, bw, bh), "检测到人物(全身)"))
        except Exception:
            pass

    if not results:
        # OpenCV 5.0 等环境缺少 CascadeClassifier 时的轻量 YCrCb 肤色轮廓兜底检测
        try:
            ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, np.array([30, 133, 77], dtype=np.uint8), np.array([245, 175, 128], dtype=np.uint8))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = float(sw * sh) * 0.012
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
                area = float(cv2.contourArea(cnt))
                if area < min_area:
                    continue
                fx, fy, fw, fh = cv2.boundingRect(cnt)
                ar = fw / max(1.0, float(fh))
                if not (0.45 <= ar <= 1.6):
                    continue
                bx = max(0.0, (fx - fw * 0.55) / scale)
                by = max(0.0, (fy - fh * 0.30) / scale)
                bw = min(float(w) - bx, (fw * 2.1) / scale)
                bh = min(float(h) - by, (fh * 2.4) / scale)
                results.append(((bx, by, bw, bh), "检测到人物(轮廓估计)"))
                break
        except Exception:
            pass

    results.sort(key=lambda item: item[0][2] * item[0][3], reverse=True)
    return results


def _compute_hsv_hist(patch_bgr: np.ndarray) -> Optional[np.ndarray]:
    if patch_bgr is None or patch_bgr.size == 0 or patch_bgr.shape[0] < 4 or patch_bgr.shape[1] < 4:
        return None
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 12], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
    return hist


class SmartHybridTracker:
    """多通道频域相关滤波追踪器 + 离开镜头全画面重捕获（Global Re-Acquisition）。"""

    def __init__(self, template_size: int = 80, context_factor: float = 2.2) -> None:
        self.ts = template_size
        self.ctx = context_factor
        self.cx = 0.0
        self.cy = 0.0
        self.bw = 10.0
        self.bh = 10.0
        self.init_bw = 10.0
        self.init_bh = 10.0
        self.vx = 0.0
        self.vy = 0.0

        han_1d = np.hanning(self.ts).astype(np.float32)
        self.window = np.outer(han_1d, han_1d)
        yy, xx = np.meshgrid(np.arange(self.ts) - self.ts * 0.5, np.arange(self.ts) - self.ts * 0.5, indexing="ij")
        sigma = self.ts / 14.0
        g = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma)).astype(np.float32)
        g = np.fft.fftshift(g)
        self.G = np.fft.rfft2(g)

        self.A: Optional[np.ndarray] = None
        self.B: Optional[np.ndarray] = None
        self.init_A: Optional[np.ndarray] = None
        self.init_B: Optional[np.ndarray] = None

        # 永久外观身份证（用于目标彻底出画后在全画面任意角落重新认出来！）
        self.init_patch_bgr: Optional[np.ndarray] = None
        self.init_hist: Optional[np.ndarray] = None
        self.lost_frames = 0
        self.is_lost = False
        self.reacquired_events = 0
        # 连续命中候选点确认（防路过相似物体瞬间误锁）
        self._pending_reacq: Optional[Tuple[float, float, float, float]] = None

    def _extract_features(self, img_bgr: np.ndarray, cx: float, cy: float, rw: float, rh: float) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        rw = max(16.0, rw)
        rh = max(16.0, rh)
        x1 = int(round(cx - rw * 0.5))
        y1 = int(round(cy - rh * 0.5))
        x2 = int(round(cx + rw * 0.5))
        y2 = int(round(cy + rh * 0.5))

        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - w)
        pad_b = max(0, y2 - h)

        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        crop = img_bgr[sy1:sy2, sx1:sx2]
        if crop.size == 0:
            return np.zeros((3, self.ts, self.ts), dtype=np.float32)
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

        resized = cv2.resize(crop, (self.ts, self.ts), interpolation=cv2.INTER_LINEAR)
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)

        feats = np.empty((3, self.ts, self.ts), dtype=np.float32)
        for ch in range(3):
            plane = lab[:, :, ch]
            plane = (plane - plane.mean()) / (plane.std() + 1e-4)
            feats[ch] = plane * self.window
        return feats

    def init(self, img_bgr: np.ndarray, bbox: BBox) -> None:
        h, w = img_bgr.shape[:2]
        x, y, bw, bh = bbox
        self.bw = max(16.0, float(bw))
        self.bh = max(16.0, float(bh))
        self.init_bw = self.bw
        self.init_bh = self.bh
        self.cx = float(x) + self.bw * 0.5
        self.cy = float(y) + self.bh * 0.5
        self.vx = 0.0
        self.vy = 0.0
        self.lost_frames = 0
        self.is_lost = False
        self._pending_reacq = None

        feats = self._extract_features(img_bgr, self.cx, self.cy, self.bw * self.ctx, self.bh * self.ctx)
        F = np.fft.rfft2(feats, axes=(1, 2))
        self.A = self.G[None, :, :] * np.conj(F)
        self.B = np.sum(F * np.conj(F), axis=0) + 0.08
        self.init_A = self.A.copy()
        self.init_B = self.B.copy()

        # 保存紧密外观块 + HSV 颜色直方图作为永久身份证
        x1 = max(0, int(round(x)))
        y1 = max(0, int(round(y)))
        x2 = min(w, int(round(x + self.bw)))
        y2 = min(h, int(round(y + self.bh)))
        patch = img_bgr[y1:y2, x1:x2]
        if patch.size > 0 and patch.shape[0] >= 8 and patch.shape[1] >= 8:
            self.init_patch_bgr = patch.copy()
            self.init_hist = _compute_hsv_hist(patch)
        else:
            self.init_patch_bgr = None
            self.init_hist = None

    def _correlate(self, feats: np.ndarray, A: np.ndarray, B: np.ndarray) -> Tuple[float, float, float]:
        F = np.fft.rfft2(feats, axes=(1, 2))
        R = np.sum(A * F, axis=0) / (B + 1e-6)
        resp = np.fft.irfft2(R, s=(self.ts, self.ts))

        idx = int(np.argmax(resp))
        py, px = divmod(idx, self.ts)
        peak = float(resp[py, px])

        mask = np.ones((self.ts, self.ts), dtype=bool)
        r_excl = 6
        for dy_i in range(-r_excl, r_excl + 1):
            for dx_i in range(-r_excl, r_excl + 1):
                mask[(py + dy_i) % self.ts, (px + dx_i) % self.ts] = False
        sidelobe = resp[mask]
        psr = (peak - float(sidelobe.mean())) / (float(sidelobe.std()) + 1e-5)

        dy_sub = 0.0
        dx_sub = 0.0
        y_prev, y_next = (py - 1) % self.ts, (py + 1) % self.ts
        x_prev, x_next = (px - 1) % self.ts, (px + 1) % self.ts
        denom_y = resp[y_prev, px] - 2.0 * peak + resp[y_next, px]
        denom_x = resp[py, x_prev] - 2.0 * peak + resp[py, x_next]
        if abs(denom_y) > 1e-6:
            dy_sub = max(-0.5, min(0.5, 0.5 * (resp[y_prev, px] - resp[y_next, px]) / denom_y))
        if abs(denom_x) > 1e-6:
            dx_sub = max(-0.5, min(0.5, 0.5 * (resp[py, x_prev] - resp[py, x_next]) / denom_x))

        dy = (py - self.ts if py > self.ts // 2 else py) + dy_sub
        dx = (px - self.ts if px > self.ts // 2 else px) + dx_sub
        return float(dy), float(dx), float(psr)

    def _global_redetect(self, img_bgr: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
        """当目标完全离开镜头后再回来时，在全画面任意位置重捕目标。

        采用三重防误锁校验：多尺度归一化模板匹配 (NCC) + HSV 色彩直方图相似度 + 初始频域 PSR 复核。
        返回 (cx, cy, bw, bh, psr) 或 None。
        """
        if self.init_patch_bgr is None or self.init_A is None or self.init_B is None:
            return None
        h, w = img_bgr.shape[:2]
        # 缩放到 ~320px 宽进行极速全图扫描（每帧仅 ~1.5ms）
        scan_scale = min(1.0, 320.0 / float(max(w, h)))
        sw = max(48, int(round(w * scan_scale)))
        sh = max(48, int(round(h * scan_scale)))
        scan_img = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scan_scale < 1.0 else img_bgr

        best_cand: Optional[Tuple[float, float, float, float, float]] = None
        best_score = 0.0

        for sc in (0.90, 1.0, 1.12):
            tw = int(round(self.init_bw * sc * scan_scale))
            th = int(round(self.init_bh * sc * scan_scale))
            if tw < 10 or th < 10 or tw >= sw - 4 or th >= sh - 4:
                continue
            tpl = cv2.resize(self.init_patch_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(scan_img, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) < 0.56:
                continue

            cand_bw = self.init_bw * sc
            cand_bh = self.init_bh * sc
            cand_cx = (max_loc[0] + tw * 0.5) / scan_scale
            cand_cy = (max_loc[1] + th * 0.5) / scan_scale

            # 校验 2：HSV 颜色直方图相似度（防止把颜色不同的相似几何形状误认成目标）
            hist_sim = 1.0
            if self.init_hist is not None:
                rx1 = max(0, int(round(cand_cx - cand_bw * 0.5)))
                ry1 = max(0, int(round(cand_cy - cand_bh * 0.5)))
                rx2 = min(w, int(round(cand_cx + cand_bw * 0.5)))
                ry2 = min(h, int(round(cand_cy + cand_bh * 0.5)))
                cand_hist = _compute_hsv_hist(img_bgr[ry1:ry2, rx1:rx2])
                if cand_hist is not None:
                    hist_sim = float(cv2.compareHist(self.init_hist, cand_hist, cv2.HISTCMP_CORREL))
                if hist_sim < 0.45:
                    continue

            # 校验 3：用初始频域相关滤波器精修位置并验证 PSR 置信度
            feats_c = self._extract_features(img_bgr, cand_cx, cand_cy, cand_bw * self.ctx, cand_bh * self.ctx)
            dy_c, dx_c, psr_c = self._correlate(feats_c, self.init_A, self.init_B)
            if psr_c < 6.4:
                continue

            ref_cx = max(0.0, min(float(w - 1), cand_cx + dx_c * (cand_bw * self.ctx / self.ts)))
            ref_cy = max(0.0, min(float(h - 1), cand_cy + dy_c * (cand_bh * self.ctx / self.ts)))
            score = float(max_val) * 0.55 + max(0.0, hist_sim) * 0.25 + min(1.0, psr_c / 15.0) * 0.20
            if score > best_score:
                best_score = score
                best_cand = (ref_cx, ref_cy, cand_bw, cand_bh, psr_c)

        return best_cand

    def update(self, img_bgr: np.ndarray, allow_scale: bool = True, enable_redetect: bool = True) -> Tuple[BBox, float]:
        """更新一帧目标位置，返回 (bbox, psr_confidence)，同步维护 self.is_lost 状态。"""
        assert self.A is not None and self.B is not None and self.init_A is not None and self.init_B is not None
        h, w = img_bgr.shape[:2]

        # 已经处于丢失/出画状态时，停止胡乱惯性漂移，专注原地守候 + 全画面重捕！
        if self.is_lost:
            self.lost_frames += 1
            # 先尝试在最后已知位置扩大局部搜索（应对短暂遮挡原位复现）
            wide_rw = self.init_bw * self.ctx * 1.55
            wide_rh = self.init_bh * self.ctx * 1.55
            feats_w = self._extract_features(img_bgr, self.cx, self.cy, wide_rw, wide_rh)
            dy_w, dx_w, psr_w = self._correlate(feats_w, self.init_A, self.init_B)
            if psr_w > 7.6:
                new_cx = max(0.0, min(float(w - 1), self.cx + dx_w * (wide_rw / self.ts)))
                new_cy = max(0.0, min(float(h - 1), self.cy + dy_w * (wide_rh / self.ts)))
                self.cx, self.cy = new_cx, new_cy
                self.vx, self.vy = 0.0, 0.0
                self.is_lost = False
                self.lost_frames = 0
                self._pending_reacq = None
                self.reacquired_events += 1
                self.A = self.init_A.copy()
                self.B = self.init_B.copy()
                return (self.cx - self.bw * 0.5, self.cy - self.bh * 0.5, self.bw, self.bh), psr_w

            # 全画面重捕获（每 2 帧扫一次，发现目标从画面任意角落走回来立刻重新锁定！）
            if enable_redetect and (self.lost_frames % 2 == 0 or self._pending_reacq is not None):
                cand = self._global_redetect(img_bgr)
                if cand is not None:
                    ccx, ccy, cbw, cbh, cpsr = cand
                    # 连续 2 帧位置吻合（或超高置信度）才确认重新入画，杜绝误锁跳帧！
                    confirmed = cpsr >= 10.5
                    if not confirmed and self._pending_reacq is not None:
                        px, py, _, _ = self._pending_reacq
                        if math.hypot(ccx - px, ccy - py) <= max(cbw, cbh) * 0.9:
                            confirmed = True
                    if confirmed:
                        self.cx, self.cy = ccx, ccy
                        self.bw, self.bh = cbw, cbh
                        self.vx, self.vy = 0.0, 0.0
                        self.is_lost = False
                        self.lost_frames = 0
                        self._pending_reacq = None
                        self.reacquired_events += 1
                        self.A = self.init_A.copy()
                        self.B = self.init_B.copy()
                        return (self.cx - self.bw * 0.5, self.cy - self.bh * 0.5, self.bw, self.bh), cpsr
                    self._pending_reacq = (ccx, ccy, cbw, cbh)
                else:
                    self._pending_reacq = None

            # 目标仍在镜头外：稳稳停在最后位置（不漂移）
            self.vx *= 0.5
            self.vy *= 0.5
            return (self.cx - self.bw * 0.5, self.cy - self.bh * 0.5, self.bw, self.bh), psr_w

        # 正常跟踪路径
        pred_cx = max(0.0, min(float(w - 1), self.cx + self.vx * 0.50))
        pred_cy = max(0.0, min(float(h - 1), self.cy + self.vy * 0.50))

        scales = (1.0, 0.96, 1.04) if allow_scale else (1.0,)
        best_psr = -1e9
        best_move = (0.0, 0.0, 1.0)

        for sc in scales:
            rw = self.bw * self.ctx * sc
            rh = self.bh * self.ctx * sc
            feats = self._extract_features(img_bgr, pred_cx, pred_cy, rw, rh)
            dy, dx, psr = self._correlate(feats, self.A, self.B)
            score = psr * (1.0 if sc == 1.0 else 0.965)
            if score > best_psr:
                best_psr = score
                best_move = (dy * (rh / self.ts), dx * (rw / self.ts), sc)

        # 检查是否发生出画/遮挡丢失
        if best_psr < 5.5:
            self.lost_frames += 1
            wide_rw = self.bw * self.ctx * 1.45
            wide_rh = self.bh * self.ctx * 1.45
            feats_w = self._extract_features(img_bgr, pred_cx, pred_cy, wide_rw, wide_rh)
            dy_w, dx_w, psr_w = self._correlate(feats_w, self.init_A, self.init_B)
            if psr_w > 7.2:
                shift_y = dy_w * (wide_rh / self.ts)
                shift_x = dx_w * (wide_rw / self.ts)
                new_cx = max(0.0, min(float(w - 1), pred_cx + shift_x))
                new_cy = max(0.0, min(float(h - 1), pred_cy + shift_y))
                self.vx = (new_cx - self.cx) * 0.35
                self.vy = (new_cy - self.cy) * 0.35
                self.cx, self.cy = new_cx, new_cy
                self.lost_frames = 0
                best_psr = psr_w
            else:
                self.vx *= 0.65
                self.vy *= 0.65
                if self.lost_frames >= 3:
                    # 确认目标已离开镜头或完全遮挡，进入稳停 + 全画面重捕模式！
                    self.is_lost = True
                    self.vx, self.vy = 0.0, 0.0
                    self._pending_reacq = None
        else:
            self.lost_frames = 0
            shift_y, shift_x, best_sc = best_move
            new_cx = max(0.0, min(float(w - 1), pred_cx + shift_x))
            new_cy = max(0.0, min(float(h - 1), pred_cy + shift_y))

            # 若紧贴画面边缘且置信度偏弱，提前警惕出画避免把黑边背景学进模板
            near_edge = (
                new_cx < self.bw * 0.18 or new_cx > w - self.bw * 0.18
                or new_cy < self.bh * 0.18 or new_cy > h - self.bh * 0.18
            )
            self.vx = 0.65 * self.vx + 0.35 * (new_cx - self.cx)
            self.vy = 0.65 * self.vy + 0.35 * (new_cy - self.cy)
            self.cx, self.cy = new_cx, new_cy

            if allow_scale and not near_edge and abs(best_sc - 1.0) > 1e-3:
                self.bw = max(16.0, min(float(w) * 0.92, self.bw * (0.88 + 0.12 * best_sc)))
                self.bh = max(16.0, min(float(h) * 0.92, self.bh * (0.88 + 0.12 * best_sc)))

            if best_psr >= 7.8 and not near_edge:
                lr = 0.075
                feats_new = self._extract_features(img_bgr, self.cx, self.cy, self.bw * self.ctx, self.bh * self.ctx)
                F_new = np.fft.rfft2(feats_new, axes=(1, 2))
                new_A = self.G[None, :, :] * np.conj(F_new)
                new_B = np.sum(F_new * np.conj(F_new), axis=0) + 0.08
                self.A = (1.0 - lr) * self.A + lr * new_A
                self.B = (1.0 - lr) * self.B + lr * new_B
                self.A = 0.965 * self.A + 0.035 * self.init_A
                self.B = 0.965 * self.B + 0.035 * self.init_B

        return (self.cx - self.bw * 0.5, self.cy - self.bh * 0.5, self.bw, self.bh), best_psr


def _aspect_ratio_value(mode: str, bbox_w: float, bbox_h: float) -> float:
    mapping = {
        "9:16": 9.0 / 16.0,
        "3:4": 3.0 / 4.0,
        "1:1": 1.0,
        "4:3": 4.0 / 3.0,
        "16:9": 16.0 / 9.0,
    }
    if mode in mapping:
        return mapping[mode]
    return max(0.25, min(4.0, bbox_w / max(1.0, bbox_h)))


def compute_crop_box_float(
    cx: float,
    cy: float,
    crop_w: float,
    crop_h: float,
    img_w: int,
    img_h: int,
    vertical_bias: float = -0.04,
) -> CropRectF:
    """计算严格不越界的亚像素浮点裁切框 (x1, y1, cw, ch)。"""
    cw = max(32.0, min(float(img_w), float(crop_w)))
    ch = max(32.0, min(float(img_h), float(crop_h)))
    adj_cy = cy - vertical_bias * ch
    x1 = max(0.0, min(float(img_w) - cw, cx - cw * 0.5))
    y1 = max(0.0, min(float(img_h) - ch, adj_cy - ch * 0.5))
    return float(x1), float(y1), float(cw), float(ch)


def compute_crop_box_for_frame(
    cx: float,
    cy: float,
    crop_w: float,
    crop_h: float,
    img_w: int,
    img_h: int,
    vertical_bias: float = -0.04,
) -> Tuple[int, int, int, int]:
    """根据目标中心点与裁切尺寸计算严格不越界的整数 (x, y, w, h) 裁切矩形（向后兼容接口）。"""
    x1, y1, cw, ch = compute_crop_box_float(cx, cy, crop_w, crop_h, img_w, img_h, vertical_bias)
    return int(round(x1)), int(round(y1)), int(round(cw)), int(round(ch))


def compute_target_crop_dimensions(
    src_w: int,
    src_h: int,
    ref_bw: float,
    ref_bh: float,
    aspect_mode: str,
    view_scale: float,
    ensure_even: bool = True,
) -> Tuple[int, int]:
    ratio = _aspect_ratio_value(aspect_mode, ref_bw, ref_bh)
    des_w = max(ref_bw * view_scale, ref_bh * view_scale * ratio)
    des_h = des_w / ratio

    if des_w > src_w:
        des_w = float(src_w)
        des_h = des_w / ratio
    if des_h > src_h:
        des_h = float(src_h)
        des_w = des_h * ratio

    cw = max(64, int(round(des_w)))
    ch = max(64, int(round(des_h)))
    if ensure_even:
        cw = max(64, cw - (cw % 2))
        ch = max(64, ch - (ch % 2))
    return cw, ch


def _median_filter_1d(arr: np.ndarray, k: int = 5) -> np.ndarray:
    n = len(arr)
    if n <= k or k <= 1:
        return arr.copy()
    r = k // 2
    padded = np.pad(arr.astype(np.float64), (r, r), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1)


def _gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """零相位双向高斯平滑（无延迟、边缘镜像延拓无端头畸变）。"""
    n = len(arr)
    if n <= 3 or sigma <= 0.5:
        return arr.copy()
    radius = max(1, min(n - 1, int(round(sigma * 3.0))))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x * x) / (sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(arr.astype(np.float64), (radius, radius), mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _bridge_lost_segments(arr: np.ndarray, lost_flags: List[bool], fps: float) -> np.ndarray:
    """对目标离开镜头/遮挡的片段做离线智能衔接：

    - 短暂出画 (< 2.2s): 余弦 S 曲线平滑滑向重入画位置；
    - 长时间出画 (>= 2.2s): 镜头原地稳稳停住等待，在目标重入画前 ~0.75s 才丝滑启动迎接！
    """
    n = len(arr)
    out = arr.copy().astype(np.float64)
    if not lost_flags or len(lost_flags) != n:
        return out

    short_limit = int(round(2.2 * max(10.0, fps)))
    lead_in = max(6, int(round(0.75 * max(10.0, fps))))

    i = 0
    while i < n:
        if not lost_flags[i]:
            i += 1
            continue
        start = i
        while i < n and lost_flags[i]:
            i += 1
        end = i  # 第一个重新找回的帧号（或 n）
        seg_len = end - start

        left_val = out[start - 1] if start > 0 else (out[end] if end < n else out[start])
        if end >= n:
            # 直到视频结束都没再出现 -> 镜头优雅定格在离开前位置，不乱漂！
            out[start:end] = left_val
        elif start == 0:
            # 开头尚未入画 -> 静待目标出现位置
            out[start:end] = out[end]
        else:
            right_val = out[end]
            if seg_len <= short_limit:
                # 余弦缓入缓出丝滑桥接
                t = np.linspace(0.0, 1.0, seg_len + 2)[1:-1]
                s = 0.5 - 0.5 * np.cos(math.pi * t)
                out[start:end] = left_val + (right_val - left_val) * s
            else:
                # 前段稳稳原地守候，重入画前 lead_in 帧才平滑滑动去迎接
                hold_end = max(start, end - lead_in)
                out[start:hold_end] = left_val
                move_len = end - hold_end
                t = np.linspace(0.0, 1.0, move_len + 2)[1:-1]
                s = 0.5 - 0.5 * np.cos(math.pi * t)
                out[hold_end:end] = left_val + (right_val - left_val) * s
    return out


def _apply_gimbal_deadband(arr: np.ndarray, deadband_px: float) -> np.ndarray:
    """零相位双向云台死区（Deadband）：目标小幅原地微晃时镜头纹丝不动，大步移动时平滑跟上。"""
    n = len(arr)
    if n <= 3 or deadband_px <= 0.5:
        return arr.copy()

    def _pass(seq: np.ndarray) -> np.ndarray:
        res = np.empty_like(seq)
        cam = float(seq[0])
        res[0] = cam
        for k in range(1, n):
            diff = float(seq[k]) - cam
            if abs(diff) > deadband_px:
                cam += diff - math.copysign(deadband_px, diff)
            res[k] = cam
        return res

    # 正向 + 反向取平均，保持零相位无延迟！
    fwd = _pass(arr)
    bwd = _pass(arr[::-1])[::-1]
    return 0.5 * (fwd + bwd)


def smooth_crop_trajectory_float(
    raw_boxes: List[BBox],
    src_w: int,
    src_h: int,
    params: TrackCropParams,
    fps: float = 30.0,
    lost_flags: Optional[List[bool]] = None,
) -> Tuple[List[CropRectF], Tuple[int, int]]:
    """影视级超平稳亚像素裁切轨迹（去毛刺 -> 出画桥接 -> 云台死区 -> 零相位双阶高斯平滑）。"""
    n = len(raw_boxes)
    if n == 0:
        return [], (src_w, src_h)

    arr = np.asarray(raw_boxes, dtype=np.float64)
    cxs = arr[:, 0] + arr[:, 2] * 0.5
    cys = arr[:, 1] + arr[:, 3] * 0.5
    bws = arr[:, 2]
    bhs = arr[:, 3]

    # 有效帧用于计算稳定的参考目标框尺寸（排除丢失期间异常尺寸）
    if lost_flags and len(lost_flags) == n:
        valid_mask = np.array([not f for f in lost_flags], dtype=bool)
        if np.any(valid_mask):
            ref_bw = float(np.median(bws[valid_mask]))
            ref_bh = float(np.median(bhs[valid_mask]))
        else:
            ref_bw, ref_bh = float(np.median(bws)), float(np.median(bhs))
        cxs = _bridge_lost_segments(cxs, lost_flags, fps)
        cys = _bridge_lost_segments(cys, lost_flags, fps)
    else:
        ref_bw, ref_bh = float(np.median(bws)), float(np.median(bhs))

    out_w, out_h = compute_target_crop_dimensions(
        src_w, src_h, ref_bw, ref_bh, params.aspect_mode, params.view_scale, ensure_even=True
    )

    # 1. 轻量 5 帧中值滤波剔除单帧抖动毛刺
    cxs = _median_filter_1d(cxs, 5)
    cys = _median_filter_1d(cys, 5)

    # 2. 按平滑档位配置（死区占裁切框比例, 高斯时间常数秒）
    #    - tight: 快速跟拍，微死区
    #    - balanced: 标准云台（明显比旧版稳重，日常最推荐）
    #    - cinematic: 电影柔和跟拍，大死区 + 强平滑
    #    - tripod: 三脚架死区锁稳（小幅原地晃动完全静止不动，走远才平稳跟过去）
    preset_cfg = {
        "tight": (0.025, 0.20),
        "balanced": (0.070, 0.55),
        "cinematic": (0.115, 0.90),
        "tripod": (0.165, 1.25),
    }
    db_ratio, sigma_sec = preset_cfg.get(params.smooth_level, (0.070, 0.55))
    sigma_frames = max(1.0, sigma_sec * max(10.0, fps))

    # 3. 云台死区锁稳 -> 双阶零相位高斯平滑（产生极顺滑的 S-Curve 缓启缓停，无任何急刹顿挫）
    cxs_db = _apply_gimbal_deadband(cxs, out_w * db_ratio)
    cys_db = _apply_gimbal_deadband(cys, out_h * db_ratio)

    sm_cx = _gaussian_smooth_1d(_gaussian_smooth_1d(cxs_db, sigma_frames * 0.72), sigma_frames * 0.72)
    sm_cy = _gaussian_smooth_1d(_gaussian_smooth_1d(cys_db, sigma_frames * 0.72), sigma_frames * 0.72)

    if params.dynamic_zoom:
        sm_bw = _gaussian_smooth_1d(_median_filter_1d(bws, 7), sigma_frames * 2.0)
        sm_bh = _gaussian_smooth_1d(_median_filter_1d(bhs, 7), sigma_frames * 2.0)
        crops: List[CropRectF] = []
        for i in range(n):
            cw_i, ch_i = compute_target_crop_dimensions(
                src_w, src_h, float(sm_bw[i]), float(sm_bh[i]), params.aspect_mode, params.view_scale, ensure_even=False
            )
            crops.append(compute_crop_box_float(sm_cx[i], sm_cy[i], cw_i, ch_i, src_w, src_h, params.vertical_bias))
    else:
        crops = [
            compute_crop_box_float(sm_cx[i], sm_cy[i], out_w, out_h, src_w, src_h, params.vertical_bias)
            for i in range(n)
        ]

    return crops, (out_w, out_h)


def smooth_crop_trajectory(
    raw_boxes: List[BBox],
    src_w: int,
    src_h: int,
    params: TrackCropParams,
    fps: float = 30.0,
    lost_flags: Optional[List[bool]] = None,
) -> Tuple[List[Tuple[int, int, int, int]], Tuple[int, int]]:
    """整数坐标平滑裁切轨迹（向后兼容接口，底层采用新版影视级死区云台平滑）。"""
    crops_f, out_sz = smooth_crop_trajectory_float(raw_boxes, src_w, src_h, params, fps=fps, lost_flags=lost_flags)
    crops_i = [(int(round(x)), int(round(y)), int(round(w)), int(round(h))) for (x, y, w, h) in crops_f]
    return crops_i, out_sz


def track_video_trajectory_with_status(
    video_path: str,
    params: TrackCropParams,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    track_max_width: int = 640,
    prefix_mem_budget_bytes: int = 96 * 1024 * 1024,
    prefix_disk_budget_bytes: int = 512 * 1024 * 1024,
) -> Tuple[List[BBox], List[bool], TrackTrajectoryReport, Tuple[int, int, float]]:
    """高速扫描整段视频生成逐帧目标追踪框 + 丢失状态标记 + 重捕获统计。

    内存安全保证：
    - 锚点在首帧 (anchor_idx == 0)：单遍流式前向，O(1) 内存。
    - 锚点在视频中间 (anchor_idx > 0)：
      * 锚点之后的整段视频采用纯流式前向追踪，0 帧缓存在内存；
      * 锚点之前的前缀段超过 `prefix_mem_budget_bytes` (默认 96 MiB) 时自动溢出至临时 JPEG 缓冲目录，
        倒序回溯完毕立即清理，彻底杜绝长视频内存爆炸，同时避免 seek 漂移。
    """
    caps = detect_hardware()
    info = probe_media(video_path)

    with VideoFrameStream(
        video_path,
        info,
        ffmpeg_path=caps.ffmpeg_path,
        prefer_16bit_hdr=False,
    ) as stream:
        src_w, src_h = stream.width, stream.height
        fps = stream.fps
        total = stream.estimated_frames or info.frame_count

        scale = min(1.0, float(track_max_width) / float(max(1, src_w)))
        small_w = max(64, int(round(src_w * scale)))
        small_h = max(64, int(round(src_h * scale)))

        key_map: Dict[int, BBox] = dict(params.keyframes)
        if params.keyframe_times and fps > 0:
            for t_sec, kbox in params.keyframe_times.items():
                mapped_idx = max(0, int(round(float(t_sec) * fps)))
                key_map[mapped_idx] = kbox
        if params.init_time_sec is not None and fps > 0:
            anchor_idx = max(0, int(round(float(params.init_time_sec) * fps)))
        else:
            anchor_idx = max(0, int(params.init_frame_idx))
        key_map[anchor_idx] = params.init_bbox

        def _scale_box(b: BBox, s: float) -> BBox:
            return (b[0] * s, b[1] * s, b[2] * s, b[3] * s)

        def _resize_small(frame: np.ndarray) -> np.ndarray:
            return cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame

        # 锚点在开头：单遍流式前向追踪，O(1) 内存
        if anchor_idx == 0:
            tracker = SmartHybridTracker()
            boxes: List[BBox] = []
            lost_flags: List[bool] = []
            idx = 0
            last_report = time.perf_counter()
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                ok, frame = stream.read()
                if not ok or frame is None:
                    break
                small = _resize_small(frame)
                if idx in key_map:
                    sb = _scale_box(key_map[idx], scale)
                    tracker.init(small, sb)
                    boxes.append(key_map[idx])
                    lost_flags.append(False)
                else:
                    sb, _ = tracker.update(small, allow_scale=params.dynamic_zoom, enable_redetect=params.enable_redetect)
                    boxes.append(_scale_box(sb, 1.0 / scale))
                    lost_flags.append(tracker.is_lost)
                idx += 1
                now = time.perf_counter()
                if progress_cb and (now - last_report >= 0.2):
                    last_report = now
                    pct = min(45.0, (idx / max(1, total)) * 45.0) if total > 0 else 20.0
                    re_note = f" · 重捕获 {tracker.reacquired_events} 次" if tracker.reacquired_events > 0 else ""
                    progress_cb(pct, f"智能追踪目标 ({idx}/{total if total > 0 else '?'} 帧{re_note})")

            report = TrackTrajectoryReport(
                total_frames=len(boxes),
                lost_frames=sum(1 for f in lost_flags if f),
                reacquired_count=tracker.reacquired_events,
            )
            return boxes, lost_flags, report, (src_w, src_h, fps)

        # 锚点在视频中间：前缀有界内存/临时磁盘缓冲 + 锚点后纯流式前向 + 前缀倒序回溯
        small_frame_bytes = max(1, small_w * small_h * 3)
        use_disk_prefix = (anchor_idx + 1) * small_frame_bytes > max(small_frame_bytes, int(prefix_mem_budget_bytes))
        prefix_tmp_dir: Optional[Path] = Path(tempfile.mkdtemp(prefix="mf_trk_pre_")) if use_disk_prefix else None
        prefix_disk_used = 0
        prefix_disk_limit = max(1024, int(prefix_disk_budget_bytes))
        prefix_mem: List[np.ndarray] = []
        anchor_small: Optional[np.ndarray] = None
        last_small: Optional[np.ndarray] = None

        boxes = []
        lost_flags = []
        fwd = SmartHybridTracker()
        fwd_initialized = False
        idx = 0
        last_report = time.perf_counter()

        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                ok, frame = stream.read()
                if not ok or frame is None:
                    break
                small = _resize_small(frame)
                last_small = small

                if idx < anchor_idx:
                    if prefix_tmp_dir is not None:
                        jpg_p = prefix_tmp_dir / f"{idx:07d}.jpg"
                        ok_w = cv2.imwrite(str(jpg_p), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if not ok_w:
                            raise IOError(f"写入追踪前缀缓存帧失败: {idx}")
                        try:
                            prefix_disk_used += jpg_p.stat().st_size
                        except OSError:
                            pass
                        if prefix_disk_used > prefix_disk_limit:
                            raise RuntimeError(
                                f"追踪前缀磁盘缓存超过配额上限 ({prefix_disk_limit // (1024 * 1024)} MiB)，请将锚点移近视频开头或先裁剪片段。"
                            )
                    else:
                        prefix_mem.append(small)
                    boxes.append(params.init_bbox)
                    lost_flags.append(False)
                elif idx == anchor_idx:
                    anchor_small = small
                    fwd.init(small, _scale_box(key_map[anchor_idx], scale))
                    fwd_initialized = True
                    boxes.append(key_map[anchor_idx])
                    lost_flags.append(False)
                else:
                    # 锚点之后纯流式前向，不缓存任何帧
                    if idx in key_map:
                        fwd.init(small, _scale_box(key_map[idx], scale))
                        boxes.append(key_map[idx])
                        lost_flags.append(False)
                    else:
                        sb, _ = fwd.update(small, allow_scale=params.dynamic_zoom, enable_redetect=params.enable_redetect)
                        boxes.append(_scale_box(sb, 1.0 / scale))
                        lost_flags.append(fwd.is_lost)

                idx += 1
                now = time.perf_counter()
                if progress_cb and (now - last_report >= 0.2):
                    last_report = now
                    pct = min(32.0, (idx / max(1, total)) * 32.0) if total > 0 else 18.0
                    progress_cb(pct, f"双向流式追踪（前向 {idx}/{total if total > 0 else '?'} 帧）")

            n_frames = len(boxes)
            if n_frames == 0:
                return [], [], TrackTrajectoryReport(), (src_w, src_h, fps)

            # 若 anchor_idx 超出实际可解码帧数（锚点帧缺失），严禁静默套用旧框到尾帧，要求用户重新确认
            if not fwd_initialized or anchor_small is None:
                raise ValueError(
                    f"锚点帧 #{anchor_idx} 超出视频实际可读帧数 ({n_frames})，请重新定位有效画面帧并确认目标框。"
                )

            eff_anchor = anchor_idx
            reacq_total = fwd.reacquired_events
            if eff_anchor > 0 and anchor_small is not None:
                bwd = SmartHybridTracker()
                anchor_box = key_map.get(eff_anchor, params.init_bbox)
                bwd.init(anchor_small, _scale_box(anchor_box, scale))
                bwd_last_rep = time.perf_counter()
                bwd_done = 0
                for bi in range(eff_anchor - 1, -1, -1):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("任务已取消")
                    if prefix_tmp_dir is not None:
                        sm_b = cv2.imread(str(prefix_tmp_dir / f"{bi:07d}.jpg"), cv2.IMREAD_COLOR)
                        if sm_b is None:
                            raise IOError(f"读取追踪前缀缓存帧失败: {bi}")
                    else:
                        sm_b = prefix_mem[bi]

                    if bi in key_map:
                        bwd.init(sm_b, _scale_box(key_map[bi], scale))
                        boxes[bi] = key_map[bi]
                        lost_flags[bi] = False
                    else:
                        sb, _ = bwd.update(sm_b, allow_scale=params.dynamic_zoom, enable_redetect=params.enable_redetect)
                        boxes[bi] = _scale_box(sb, 1.0 / scale)
                        lost_flags[bi] = bwd.is_lost
                    bwd_done += 1
                    now_b = time.perf_counter()
                    if progress_cb and (now_b - bwd_last_rep >= 0.2 or bwd_done == eff_anchor):
                        bwd_last_rep = now_b
                        pct_b = 32.0 + min(13.0, (bwd_done / max(1, eff_anchor)) * 13.0)
                        progress_cb(pct_b, f"双向流式追踪（反向回溯 {bwd_done}/{eff_anchor} 帧）")
                reacq_total += bwd.reacquired_events

            report = TrackTrajectoryReport(
                total_frames=n_frames,
                lost_frames=sum(1 for f in lost_flags if f),
                reacquired_count=reacq_total,
            )
            if progress_cb:
                progress_cb(45.0, f"双向追踪完成 ({n_frames} 帧 · 重捕获 {reacq_total} 次)")
            return boxes, lost_flags, report, (src_w, src_h, fps)
        finally:
            prefix_mem.clear()
            if prefix_tmp_dir is not None:
                shutil.rmtree(prefix_tmp_dir, ignore_errors=True)


def track_video_trajectory(
    video_path: str,
    params: TrackCropParams,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    track_max_width: int = 640,
) -> Tuple[List[BBox], Tuple[int, int, float]]:
    """高速扫描整段视频生成逐帧目标追踪框序列（向后兼容接口）。"""
    boxes, _, _, meta = track_video_trajectory_with_status(
        video_path, params, progress_cb=progress_cb, cancel_event=cancel_event, track_max_width=track_max_width
    )
    return boxes, meta


def crop_single_image_subject(
    input_path: str,
    output_path: str,
    params: TrackCropParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("任务已取消")
    if progress_cb:
        progress_cb(20.0, "读取图像并计算主体构图")
    img = imread_unicode(input_path, preserve_alpha=True)
    h, w = img.shape[:2]
    bx, by, bw, bh = params.init_bbox
    cx, cy = bx + bw * 0.5, by + bh * 0.5
    cw, ch = compute_target_crop_dimensions(w, h, bw, bh, params.aspect_mode, params.view_scale, ensure_even=False)
    x1, y1, cw, ch = compute_crop_box_for_frame(cx, cy, cw, ch, w, h, params.vertical_bias)
    cropped = img[y1 : y1 + ch, x1 : x1 + cw]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with staged_output_path(output_path) as staged_out:
        imwrite_unicode(staged_out, cropped, quality=params.image_quality)
    if progress_cb:
        progress_cb(100.0, f"完成 ({cw}×{ch})")
    return "Smart Subject Crop"


def _extract_subpixel_patch(
    frame_bgr: np.ndarray,
    rect_f: CropRectF,
    out_w: int,
    out_h: int,
    use_ocl: bool,
) -> np.ndarray:
    """使用亚像素仿射重采样 (cv2.warpAffine) 提取裁切窗口，彻底消除慢速平移时的 1 像素阶梯抖动！"""
    x1, y1, cw, ch = rect_f
    sx = float(out_w) / max(1.0, cw)
    sy = float(out_h) / max(1.0, ch)
    M = np.array([[sx, 0.0, -x1 * sx], [0.0, sy, -y1 * sy]], dtype=np.float32)
    if use_ocl and frame_bgr.dtype == np.uint8:
        u_out = cv2.warpAffine(
            cv2.UMat(frame_bgr), M, (out_w, out_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        return u_out.get()
    return cv2.warpAffine(
        frame_bgr, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def process_video_track_crop(
    input_path: str,
    output_path: str,
    params: TrackCropParams,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """执行完整「人物/物品跟随剪切」视频管线（流式追踪+出画重捕 -> 死区稳重云台平滑 -> VFR/HDR 亚像素裁剪 + 原子发布）。"""
    caps = detect_hardware()
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    use_ocl = apply_opencl_setting(hw_settings.use_opencl)
    info = probe_media(input_path)
    t0 = time.perf_counter()

    # Pass 1: 高速目标追踪 + 出画全画面重捕获
    raw_boxes, lost_flags, report, (src_w, src_h, fps) = track_video_trajectory_with_status(
        input_path, params, progress_cb=progress_cb, cancel_event=cancel_event
    )
    if not raw_boxes:
        raise RuntimeError("视频未读取到任何有效帧")

    # Pass 2: 云台死区 + 出画智能桥接 + 零相位双阶平滑（亚像素浮点坐标）
    if progress_cb:
        re_txt = f"（出画自动重捕获 {report.reacquired_count} 次）" if report.reacquired_count > 0 else ""
        progress_cb(48.0, f"执行影视级死区云台平滑{re_txt}...")
    crop_rects_f, (out_w, out_h) = smooth_crop_trajectory_float(
        raw_boxes, src_w, src_h, params, fps=fps, lost_flags=lost_flags
    )

    # Pass 3: 无死锁异步读帧 + VFR/16-bit HDR 保留 + 亚像素防抖裁剪 + 原子发布
    with VideoFrameStream(
        input_path,
        info,
        ffmpeg_path=ff,
        prefer_16bit_hdr=True,
    ) as stream:
        preserve_hdr = bool(stream.hdr_preserved or stream.is_16bit)
        eff_codec = resolve_container_video_codec(params.output_format, params.video_codec)
        enc = adapt_encoder_for_hdr(
            eff_codec,
            info,
            preserve_hdr=preserve_hdr,
            caps=caps,
            hw_settings=hw_settings,
            quality_crf=params.quality_crf,
        )
        color_args = build_color_metadata_args(info, preserve_hdr=preserve_hdr)

        frame_q: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=8)
        stop_reader = threading.Event()
        reader_err: List[BaseException] = []

        def _is_aborted() -> bool:
            return stop_reader.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _reader() -> None:
            idx = 0
            try:
                while not _is_aborted() and idx < len(crop_rects_f):
                    ok, fr = stream.read()
                    if not ok or fr is None:
                        break
                    if not put_with_abort(frame_q, (idx, fr), _is_aborted):
                        break
                    idx += 1
            except BaseException as exc:
                reader_err.append(exc)
                stop_reader.set()
            finally:
                put_with_abort(frame_q, None, _is_aborted)

        engine_tag = f"FollowTrack + {enc['label']}"
        processed = 0
        total_n = len(crop_rects_f)
        last_rep = time.perf_counter()

        proc: Optional[subprocess.Popen] = None
        stderr_drainer: Optional[StderrDrainer] = None
        rt = threading.Thread(target=_reader, daemon=True)

        try:
            with staged_output_path(output_path) as staged_out:
                cmd = [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-pix_fmt", stream.raw_pix_fmt,
                    "-s", f"{out_w}x{out_h}",
                    "-r", f"{stream.fps:.6f}",
                    "-i", "-",
                ]
                fmt_low = params.output_format.lower()
                has_audio = params.audio_mode != "mute" and info.audio_state != "absent"
                has_subs = fmt_low == "mkv" and bool(info.has_subtitles)
                if has_audio or has_subs:
                    expected_dur = (total_n / stream.fps) if (total_n > 0 and stream.fps > 0) else info.duration_sec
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
                    # 根据源/目标容器安全选择音频参数且不加 -shortest，避免短音轨截断尾部或跨容器 copy 崩溃
                    cmd += select_container_audio_args(input_path, params.output_format, params.audio_mode)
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
                    bufsize=16 * 1024 * 1024,
                    creationflags=CREATE_NO_WINDOW,
                )
                stderr_drainer = StderrDrainer(proc.stderr, max_lines=40)
                rt.start()

                assert proc.stdin is not None
                expected_dtype = np.uint16 if stream.is_16bit else np.uint8
                while True:
                    if cancel_event and cancel_event.is_set():
                        stop_reader.set()
                        raise InterruptedError("任务已取消")
                    got, item = get_with_abort(frame_q, _is_aborted)
                    if not got or item is None:
                        break
                    idx, fr = item
                    patch = _extract_subpixel_patch(
                        fr, crop_rects_f[idx], out_w, out_h, use_ocl=(use_ocl and not stream.is_16bit)
                    )
                    if patch.dtype != expected_dtype:
                        patch = patch.astype(expected_dtype)
                    try:
                        proc.stdin.write(memoryview(np.ascontiguousarray(patch)))
                    except (BrokenPipeError, OSError):
                        stop_reader.set()
                        break
                    processed += 1
                    now = time.perf_counter()
                    if progress_cb and (now - last_rep >= 0.25):
                        last_rep = now
                        pct = 50.0 + min(49.0, (processed / max(1, total_n)) * 49.0)
                        spd = processed / max(0.01, now - t0)
                        progress_cb(pct, f"{engine_tag} · {spd:.1f} fps")

                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("任务已取消")
                if reader_err:
                    raise reader_err[0]

                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass
                rc = proc.wait()
                stderr_msg = stderr_drainer.join(timeout=2.0) if stderr_drainer else ""
                if rc != 0:
                    raise RuntimeError(f"跟随剪切视频编码失败 (code={rc}): {stderr_msg[-400:]}")
                if processed <= 0:
                    raise RuntimeError("跟随剪切未编码任何有效帧")

            elapsed = max(0.01, time.perf_counter() - t0)
            if progress_cb:
                progress_cb(100.0, f"完成 ({elapsed:.1f}s · {out_w}×{out_h} · {engine_tag})")
            return engine_tag
        except BaseException:
            stop_reader.set()
            stream.abort()
            drain_queue(frame_q)
            terminate_process_safely(proc)
            raise
        finally:
            stop_reader.set()
            stream.abort()
            drain_queue(frame_q)
            if rt.is_alive():
                rt.join(timeout=5.0)
            terminate_process_safely(proc)
            if stderr_drainer is not None:
                stderr_drainer.join(timeout=1.0)
