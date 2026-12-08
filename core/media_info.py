"""媒体文件探测、Unicode 安全读写与 EXIF 元数据提取模块。"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from .hardware import CREATE_NO_WINDOW, detect_hardware

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".ico", ".jfif",
}
VIDEO_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts", ".mpg", ".mpeg", ".3gp",
}


@dataclass
class ExifLensInfo:
    camera_make: str = ""
    camera_model: str = ""
    lens_model: str = ""
    focal_length_mm: Optional[float] = None
    focal_length_35mm: Optional[float] = None

    @property
    def summary(self) -> str:
        parts = []
        cam = " ".join(x for x in (self.camera_make, self.camera_model) if x).strip()
        if cam:
            parts.append(cam)
        if self.lens_model:
            parts.append(self.lens_model)
        if self.focal_length_35mm:
            parts.append(f"等效 {self.focal_length_35mm:.0f}mm")
        elif self.focal_length_mm:
            parts.append(f"焦距 {self.focal_length_mm:.1f}mm")
        return " | ".join(parts) if parts else "无相机 EXIF 镜头信息"


@dataclass
class MediaInfo:
    path: str
    media_type: str  # "image" | "video" | "unknown"
    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    duration_sec: float = 0.0
    has_audio: bool = False
    video_codec: str = ""
    exif: Optional[ExifLensInfo] = None

    @property
    def resolution_text(self) -> str:
        if self.width > 0 and self.height > 0:
            return f"{self.width}×{self.height}"
        return "未知"

    @property
    def size_text(self) -> str:
        size = float(self.file_size_bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
            size /= 1024.0
        return "0 B"

    @property
    def detail_text(self) -> str:
        if self.media_type == "image":
            return f"{self.resolution_text} · {self.size_text}"
        if self.media_type == "video":
            mins, secs = divmod(int(self.duration_sec), 60)
            dur = f"{mins:02d}:{secs:02d}"
            fps_txt = f"{self.fps:.1f}fps" if self.fps > 0 else ""
            return f"{self.resolution_text} · {dur} · {fps_txt} · {self.size_text}"
        return self.size_text


def classify_media(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return "unknown"


def _to_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        if isinstance(val, tuple) and len(val) == 2 and val[1]:
            return float(val[0]) / float(val[1])
        return float(val)
    except Exception:
        return None


def extract_exif_lens_info(path: str) -> ExifLensInfo:
    info = ExifLensInfo()
    try:
        with Image.open(path) as img:
            exif_raw = img.getexif()
            if not exif_raw:
                return info
            tag_map = {}
            for k, v in exif_raw.items():
                name = ExifTags.TAGS.get(k, str(k))
                tag_map[name] = v
            # 读取 Exif 子 IFD（焦距和镜头型号常在 0x8769 ExifIFD 中）
            try:
                sub_ifd = exif_raw.get_ifd(0x8769)
                for k, v in sub_ifd.items():
                    name = ExifTags.TAGS.get(k, str(k))
                    tag_map[name] = v
            except Exception:
                pass

            info.camera_make = str(tag_map.get("Make", "")).strip("\x00 ").strip()
            info.camera_model = str(tag_map.get("Model", "")).strip("\x00 ").strip()
            info.lens_model = str(tag_map.get("LensModel", "")).strip("\x00 ").strip()
            info.focal_length_mm = _to_float(tag_map.get("FocalLength"))
            info.focal_length_35mm = _to_float(tag_map.get("FocalLengthIn35mmFilm"))
    except Exception:
        pass
    return info


def imread_unicode(path: str, apply_exif_orientation: bool = True) -> np.ndarray:
    """支持 Windows 中文/特殊字符路径读取图像为 OpenCV BGR uint8 数组，并自动纠正 EXIF 旋转。"""
    if apply_exif_orientation:
        try:
            with Image.open(path) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                if pil_img.mode == "RGBA":
                    arr = np.array(pil_img)
                    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                arr = np.array(pil_img)
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像文件: {path}")
    return img


def imwrite_unicode(path: str, img_bgr: np.ndarray, quality: int = 92) -> None:
    """支持 Windows 中文路径与多格式高质量保存图像。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.lower()

    if ext in (".ico", ".tif", ".tiff"):
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if ext == ".ico":
            pil_img.save(path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (32, 32)])
        else:
            pil_img.save(path)
        return

    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(max(10, min(100, quality)))]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(max(10, min(100, quality)))]
    elif ext == ".png":
        # PNG 压缩级别 0-9，quality 越低压缩率略高，默认 3 兼顾速度与体积
        comp = 3 if quality >= 80 else 6
        params = [cv2.IMWRITE_PNG_COMPRESSION, comp]

    ok, buf = cv2.imencode(ext if ext else ".png", img_bgr, params)
    if not ok:
        raise IOError(f"图像编码失败: {path}")
    buf.tofile(path)


def extract_video_frame(path: str, position_ratio: float = 0.15) -> Tuple[np.ndarray, float]:
    """从视频中按比例抽取一帧（BGR）用于交互预览与智能分析，返回 (frame, timestamp_sec)。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        target_idx = int(max(0, min(max(0, total - 1), total * position_ratio)))
        if target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"无法读取视频帧: {path}")
        ts = target_idx / fps if fps > 0 else 0.0
        return frame, ts
    finally:
        cap.release()


def probe_media(path: str) -> MediaInfo:
    """读取图片或视频的核心元信息。"""
    p = Path(path)
    size = p.stat().st_size if p.exists() else 0
    mtype = classify_media(path)
    info = MediaInfo(path=str(p), media_type=mtype, file_size_bytes=size)

    if mtype == "image":
        try:
            with Image.open(path) as img:
                img_t = ImageOps.exif_transpose(img)
                info.width, info.height = img_t.size
        except Exception:
            try:
                arr = imread_unicode(path, apply_exif_orientation=False)
                info.height, info.width = arr.shape[:2]
            except Exception:
                pass
        info.exif = extract_exif_lens_info(path)
        return info

    if mtype == "video":
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            info.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            info.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            info.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            info.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if info.fps > 0 and info.frame_count > 0:
                info.duration_sec = info.frame_count / info.fps
            cap.release()

        # 用 ffmpeg -i 补充音轨检测、视频编码与精准时长
        ff = detect_hardware().ffmpeg_path
        if ff:
            try:
                res = subprocess.run(
                    [ff, "-hide_banner", "-i", path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=5,
                    creationflags=CREATE_NO_WINDOW,
                )
                stderr = res.stderr
                info.has_audio = "Audio:" in stderr
                m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
                if m_dur:
                    h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
                    info.duration_sec = h * 3600 + m * 60 + s
                    if info.fps > 0 and info.frame_count <= 0:
                        info.frame_count = int(info.duration_sec * info.fps)
                m_codec = re.search(r"Video:\s*([a-zA-Z0-9_]+)", stderr)
                if m_codec:
                    info.video_codec = m_codec.group(1)
            except Exception:
                pass
        return info

    return info
