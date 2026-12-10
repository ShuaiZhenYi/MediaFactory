"""媒体文件探测、Unicode 安全读写与 EXIF 元数据提取模块。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from .atomic_io import cleanup_temp_file, make_staging_path, publish_staged_file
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
    has_audio: Optional[bool] = None
    audio_state: str = "unknown"  # "present" | "absent" | "unknown"
    audio_probed: bool = False
    has_subtitles: bool = False
    audio_duration_sec: float = 0.0
    video_duration_sec: float = 0.0
    video_codec: str = ""
    exif: Optional[ExifLensInfo] = None
    has_alpha: bool = False
    bit_depth: int = 8
    pix_fmt: str = ""
    color_space: str = ""
    color_primaries: str = ""
    color_trc: str = ""
    is_10bit: bool = False
    is_hdr: bool = False
    avg_fps: float = 0.0
    r_fps: float = 0.0
    is_vfr: bool = False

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


def _read_exif_orientation(path: str) -> int:
    """读取图像 EXIF Orientation 标签（1..8）；无 EXIF 或读取失败返回 1。"""
    try:
        with Image.open(path) as pil_img:
            exif = pil_img.getexif()
            return int(exif.get(274, 1)) if exif else 1
    except Exception:
        return 1


def _apply_exif_orientation_cv2(img: np.ndarray, orientation: int) -> np.ndarray:
    """按 EXIF Orientation 对 ndarray 无损转正（兼容 uint16 与灰度/BGRA 通道）。"""
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(img, 0)
    if orientation == 5:
        return cv2.transpose(img)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def extract_image_metadata(path: str) -> Dict[str, Optional[bytes]]:
    """提取源图像的 ICC 色彩配置文件与已复位方向的 EXIF 二进制块，以便导出保真透传。"""
    meta: Dict[str, Optional[bytes]] = {"icc_profile": None, "exif": None}
    try:
        with Image.open(path) as pil_img:
            icc = pil_img.info.get("icc_profile")
            if isinstance(icc, (bytes, bytearray)) and len(icc) > 0:
                meta["icc_profile"] = bytes(icc)
            exif_obj = pil_img.getexif()
            if exif_obj:
                if 274 in exif_obj and exif_obj[274] != 1:
                    # 导出像素已完成方向转正，必须将 Orientation 复位为 1，防止查看器二次旋转
                    exif_obj[274] = 1
                exif_bytes = exif_obj.tobytes()
                if exif_bytes:
                    meta["exif"] = exif_bytes
            else:
                raw_exif = pil_img.info.get("exif")
                if isinstance(raw_exif, (bytes, bytearray)) and len(raw_exif) > 0:
                    meta["exif"] = bytes(raw_exif)
    except Exception:
        pass
    return meta


def imread_unicode(
    path: str,
    apply_exif_orientation: bool = True,
    preserve_alpha: bool = False,
    preserve_bitdepth: bool = False,
    preserve_grayscale: bool = False,
) -> np.ndarray:
    """支持 Windows 中文/特殊字符路径读取图像（保留 16-bit 色深/Alpha/单通道灰度），并纠正 EXIF 旋转。"""
    if preserve_bitdepth:
        try:
            raw_bytes = np.fromfile(path, dtype=np.uint8)
            raw_img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
            if raw_img is not None and raw_img.dtype == np.uint16:
                if apply_exif_orientation:
                    raw_img = _apply_exif_orientation_cv2(raw_img, _read_exif_orientation(path))
                if raw_img.ndim == 2:
                    return raw_img if preserve_grayscale else raw_img
                if not preserve_alpha and raw_img.ndim == 3 and raw_img.shape[2] == 4:
                    return raw_img[:, :, :3]
                return raw_img
        except Exception:
            pass

    if apply_exif_orientation:
        try:
            with Image.open(path) as pil_img:
                has_trans = (
                    pil_img.mode in ("RGBA", "LA", "PA")
                    or ("transparency" in pil_img.info and pil_img.mode in ("P", "L", "RGB"))
                )
                pil_img = ImageOps.exif_transpose(pil_img)
                if preserve_grayscale and not has_trans and pil_img.mode in ("L", "1", "LA"):
                    if pil_img.mode != "L":
                        pil_img = pil_img.convert("L")
                    return np.array(pil_img, dtype=np.uint8)
                if preserve_alpha and has_trans:
                    if pil_img.mode != "RGBA":
                        pil_img = pil_img.convert("RGBA")
                    arr = np.array(pil_img)
                    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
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
    flag = cv2.IMREAD_UNCHANGED if (preserve_alpha or preserve_grayscale) else cv2.IMREAD_COLOR
    img = cv2.imdecode(data, flag)
    if img is None:
        raise ValueError(f"无法读取图像文件: {path}")
    if img.ndim == 2:
        if preserve_grayscale:
            return img
        if preserve_alpha:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not preserve_alpha and img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3]
    return img


def _flatten_bgra_to_bgr(img_bgra: np.ndarray, bg_color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """将 4 通道 BGRA 安全合成为 3 通道 BGR（用于 JPG/BMP 等不支持透明通道的格式）。"""
    alpha = img_bgra[:, :, 3:4].astype(np.float32) / 255.0
    bgr = img_bgra[:, :, :3].astype(np.float32)
    bg = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
    out = bgr * alpha + bg * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def imwrite_unicode(
    path: str,
    img_bgr: np.ndarray,
    quality: int = 92,
    metadata: Optional[Dict[str, Optional[bytes]]] = None,
    allow_overwrite: bool = True,
) -> None:
    """支持 Windows 中文路径、Alpha 透明通道、单通道灰度、16-bit 色深、ICC/EXIF 透传与原子落盘的图像保存函数。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = dst.suffix.lower() or ".png"
    has_alpha = img_bgr.ndim == 3 and img_bgr.shape[2] == 4
    is_u16 = img_bgr.dtype == np.uint16
    icc_bytes = metadata.get("icc_profile") if metadata else None
    exif_bytes = metadata.get("exif") if metadata else None
    tmp_path = make_staging_path(dst)

    try:
        # 16-bit PNG / TIFF 原生通过 OpenCV 无损写出 16-bit 位深
        if is_u16 and ext in (".png", ".tif", ".tiff"):
            ok, buf = cv2.imencode(ext, img_bgr)
            if not ok:
                raise IOError(f"16-bit 图像编码失败: {path}")
            buf.tofile(str(tmp_path))
            publish_staged_file(tmp_path, dst, allow_overwrite=allow_overwrite)
            return

        work_img = (img_bgr >> 8).astype(np.uint8) if is_u16 else img_bgr
        is_gray = work_img.ndim == 2

        if ext in (".ico", ".tif", ".tiff"):
            if is_gray:
                pil_img = Image.fromarray(work_img, mode="L")
                if ext == ".ico":
                    pil_img = pil_img.convert("RGB")
            elif has_alpha:
                pil_img = Image.fromarray(cv2.cvtColor(work_img, cv2.COLOR_BGRA2RGBA))
            else:
                pil_img = Image.fromarray(cv2.cvtColor(work_img, cv2.COLOR_BGR2RGB))
            if ext == ".ico":
                pil_img.save(str(tmp_path), format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (32, 32)])
            else:
                save_kw = {}
                if icc_bytes:
                    save_kw["icc_profile"] = icc_bytes
                if exif_bytes:
                    save_kw["exif"] = exif_bytes
                pil_img.save(str(tmp_path), **save_kw)
            publish_staged_file(tmp_path, dst, allow_overwrite=allow_overwrite)
            return

        save_img = work_img
        if has_alpha and ext not in (".png", ".webp"):
            save_img = _flatten_bgra_to_bgr(work_img)
            has_alpha = False

        # 若存在 ICC 或 EXIF 元数据且目标格式支持透传，优先使用 Pillow 写出以完整保留元数据
        if (icc_bytes or exif_bytes) and ext in (".jpg", ".jpeg", ".png", ".webp"):
            if save_img.ndim == 2:
                pil_out = Image.fromarray(save_img, mode="L")
            elif has_alpha:
                pil_out = Image.fromarray(cv2.cvtColor(save_img, cv2.COLOR_BGRA2RGBA))
            else:
                pil_out = Image.fromarray(cv2.cvtColor(save_img, cv2.COLOR_BGR2RGB))
            save_kw = {}
            q_val = int(max(10, min(100, quality)))
            if ext in (".jpg", ".jpeg"):
                save_kw["format"] = "JPEG"
                save_kw["quality"] = q_val
            elif ext == ".webp":
                save_kw["format"] = "WEBP"
                save_kw["quality"] = q_val
            elif ext == ".png":
                save_kw["format"] = "PNG"
                save_kw["compress_level"] = 3 if quality >= 80 else 6
            if icc_bytes:
                save_kw["icc_profile"] = icc_bytes
            if exif_bytes:
                save_kw["exif"] = exif_bytes
            pil_out.save(str(tmp_path), **save_kw)
            publish_staged_file(tmp_path, dst, allow_overwrite=allow_overwrite)
            return

        params = []
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, int(max(10, min(100, quality)))]
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, int(max(10, min(100, quality)))]
        elif ext == ".png":
            comp = 3 if quality >= 80 else 6
            params = [cv2.IMWRITE_PNG_COMPRESSION, comp]

        ok, buf = cv2.imencode(ext, save_img, params)
        if not ok:
            raise IOError(f"图像编码失败: {path}")
        buf.tofile(str(tmp_path))
        publish_staged_file(tmp_path, dst, allow_overwrite=allow_overwrite)
    except BaseException:
        cleanup_temp_file(tmp_path)
        raise


def extract_video_frame(path: str, position_ratio: float = 0.15) -> Tuple[np.ndarray, float]:
    """从视频中按比例抽取一帧（BGR）用于交互预览与智能分析，返回 (frame, actual_timestamp_sec)。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        target_idx = int(max(0, min(max(0, total - 1), total * position_ratio)))
        actual_idx = target_idx
        if target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            actual_idx = 0
        if not ok or frame is None:
            raise ValueError(f"无法读取视频帧: {path}")
        ts = actual_idx / fps if fps > 0 else 0.0
        return frame, ts
    finally:
        cap.release()


def _find_ffprobe(ffmpeg_path: Optional[str]) -> Optional[str]:
    if ffmpeg_path:
        ff_p = Path(ffmpeg_path)
        for cand_name in ("ffprobe.exe", "ffprobe"):
            cand = ff_p.parent / cand_name
            if cand.is_file():
                return str(cand)
    return shutil.which("ffprobe")


def _parse_ratio_str(val: Optional[str]) -> float:
    if not val:
        return 0.0
    try:
        if "/" in val:
            num, den = val.split("/", 1)
            d = float(den)
            return float(num) / d if d != 0 else 0.0
        return float(val)
    except Exception:
        return 0.0


def _sample_pts_vfr(cap: cv2.VideoCapture, frame_count: int) -> bool:
    """从视频开头、50% 中段与 85% 尾段多点抽样检测 PTS 帧间间隔离散度，消除尾段 VFR 盲区。"""
    anchors = [0]
    if frame_count >= 60:
        anchors.extend([max(0, int(frame_count * 0.50)), max(0, int(frame_count * 0.85))])
    for start_idx in anchors:
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        dts = []
        prev_ms = None
        for _ in range(25):
            ok_s, _ = cap.read()
            if not ok_s:
                break
            cur_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if prev_ms is not None and cur_ms > prev_ms:
                dts.append(cur_ms - prev_ms)
            prev_ms = cur_ms
        if len(dts) >= 6:
            arr_dt = np.asarray(dts, dtype=np.float64)
            med_dt = float(np.median(arr_dt))
            if med_dt > 1.0:
                rel_spread = float(np.max(np.abs(arr_dt - med_dt)) / med_dt)
                if rel_spread > 0.22:
                    return True
    return False


def probe_media(path: str) -> MediaInfo:
    """读取图片或视频的核心元信息（优先 ffprobe JSON 结构化探测，兼容回退 ffmpeg -i）。"""
    p = Path(path)
    size = p.stat().st_size if p.exists() else 0
    mtype = classify_media(path)
    info = MediaInfo(path=str(p), media_type=mtype, file_size_bytes=size)

    if mtype == "image":
        try:
            with Image.open(path) as img:
                info.has_alpha = (
                    img.mode in ("RGBA", "LA", "PA")
                    or ("transparency" in img.info and img.mode in ("P", "L", "RGB"))
                )
                img_t = ImageOps.exif_transpose(img)
                info.width, info.height = img_t.size
        except Exception:
            try:
                arr = imread_unicode(path, apply_exif_orientation=False, preserve_alpha=True, preserve_grayscale=True)
                info.height, info.width = arr.shape[:2]
                info.has_alpha = arr.ndim == 3 and arr.shape[2] == 4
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
                info.video_duration_sec = info.duration_sec
            try:
                if info.frame_count >= 12 and info.fps > 1.0:
                    if _sample_pts_vfr(cap, info.frame_count):
                        info.is_vfr = True
            except Exception:
                pass
            cap.release()

        ff = detect_hardware().ffmpeg_path
        ffp = _find_ffprobe(ff)
        probed_ok = False

        if ffp:
            try:
                r_json = subprocess.run(
                    [ffp, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=6,
                    creationflags=CREATE_NO_WINDOW,
                )
                if r_json.returncode == 0 and r_json.stdout.strip():
                    data = json.loads(r_json.stdout)
                    streams = data.get("streams") or []
                    fmt_obj = data.get("format") or {}
                    fmt_dur = float(fmt_obj.get("duration") or 0.0)
                    v_streams = [s for s in streams if s.get("codec_type") == "video"]
                    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
                    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

                    info.has_audio = len(a_streams) > 0
                    info.audio_state = "present" if a_streams else "absent"
                    info.audio_probed = True
                    info.has_subtitles = len(s_streams) > 0
                    if a_streams:
                        a_durs = []
                        for a_s in a_streams:
                            try:
                                if a_s.get("duration") is not None:
                                    a_durs.append(float(a_s["duration"]))
                            except Exception:
                                pass
                        info.audio_duration_sec = max(a_durs) if a_durs else fmt_dur

                    if v_streams:
                        vs = v_streams[0]
                        info.video_codec = str(vs.get("codec_name") or info.video_codec)
                        info.pix_fmt = str(vs.get("pix_fmt") or "").strip().lower()
                        if any(tok in info.pix_fmt for tok in ("10le", "10be", "p010", "12le", "12be", "16le", "16be")):
                            info.is_10bit = True
                        info.color_space = str(vs.get("color_space") or "").lower()
                        info.color_primaries = str(vs.get("color_primaries") or "").lower()
                        info.color_trc = str(vs.get("color_transfer") or "").lower()
                        if (
                            info.color_trc in ("smpte2084", "arib-std-b67")
                            or "bt2020" in info.color_primaries
                        ):
                            info.is_hdr = True
                        v_dur = 0.0
                        try:
                            v_dur = float(vs.get("duration") or 0.0)
                        except Exception:
                            v_dur = 0.0
                        eff_dur = v_dur if v_dur > 0 else fmt_dur
                        if v_dur > 0:
                            info.video_duration_sec = v_dur
                        if eff_dur > 0:
                            info.duration_sec = eff_dur
                        avg_r = _parse_ratio_str(vs.get("avg_frame_rate"))
                        r_r = _parse_ratio_str(vs.get("r_frame_rate"))
                        if avg_r > 0:
                            info.avg_fps = avg_r
                            if info.fps <= 0:
                                info.fps = avg_r
                        if r_r > 0:
                            info.r_fps = r_r
                            if info.fps <= 0:
                                info.fps = r_r
                        if avg_r > 0 and r_r > 0 and abs(avg_r - r_r) / max(avg_r, r_r) > 0.03:
                            info.is_vfr = True
                        if info.fps > 0 and info.frame_count <= 0 and info.duration_sec > 0:
                            info.frame_count = int(info.duration_sec * info.fps)
                    elif fmt_dur > 0:
                        info.duration_sec = fmt_dur
                    probed_ok = True
            except Exception:
                probed_ok = False

        if not probed_ok and ff:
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
                recognized = ("Input #" in stderr) or ("Stream #" in stderr)
                if recognized:
                    has_a = "Audio:" in stderr
                    info.has_audio = has_a
                    info.audio_state = "present" if has_a else "absent"
                    info.audio_probed = True
                    info.has_subtitles = "Subtitle:" in stderr
                else:
                    info.has_audio = None
                    info.audio_state = "unknown"
                    info.audio_probed = False
                m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
                if m_dur:
                    h, m, s = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
                    container_dur = h * 3600 + m * 60 + s
                    if info.video_duration_sec > 0 and container_dur > info.video_duration_sec + 0.15 and info.has_audio:
                        # 容器总时长大于视频流时长（典型场景：长音轨挂短视频），保留真实视频时长并记录音轨时长
                        info.audio_duration_sec = max(info.audio_duration_sec, container_dur)
                        info.duration_sec = info.video_duration_sec
                    else:
                        info.duration_sec = container_dur
                        if info.video_duration_sec <= 0:
                            info.video_duration_sec = container_dur
                    if info.fps > 0 and info.frame_count <= 0:
                        info.frame_count = int(info.duration_sec * info.fps)

                v_line = ""
                for ln in stderr.splitlines():
                    if "Stream #" in ln and "Video:" in ln:
                        v_line = ln
                        break
                if v_line:
                    m_codec = re.search(r"Video:\s*([a-zA-Z0-9_]+)", v_line)
                    if m_codec:
                        info.video_codec = m_codec.group(1)

                    m_pix = re.search(
                        r"Video:\s*[^,]+,\s*([a-z0-9_]+)(?:\(([^)]*)\))?",
                        v_line,
                    )
                    if m_pix:
                        info.pix_fmt = m_pix.group(1).strip().lower()
                        color_meta = (m_pix.group(2) or "").lower()
                        if any(tok in info.pix_fmt for tok in ("10le", "10be", "p010", "12le", "12be", "16le", "16be")):
                            info.is_10bit = True
                        m_triple = re.search(r"([a-z0-9_-]+)/([a-z0-9_-]+)/([a-z0-9_-]+)", color_meta)
                        if m_triple:
                            info.color_space = m_triple.group(1)
                            info.color_primaries = m_triple.group(2)
                            info.color_trc = m_triple.group(3)
                        elif "bt709" in color_meta:
                            info.color_space = "bt709"
                            info.color_primaries = "bt709"
                            info.color_trc = "bt709"
                        if (
                            info.color_trc in ("smpte2084", "arib-std-b67")
                            or "bt2020" in info.color_primaries
                            or "smpte2084" in color_meta
                            or "arib-std-b67" in color_meta
                        ):
                            info.is_hdr = True

                    m_fps = re.search(r"([\d.]+)\s*fps", v_line)
                    m_tbr = re.search(r"([\d.]+)\s*tbr", v_line)
                    if m_fps:
                        info.avg_fps = float(m_fps.group(1))
                        if info.fps <= 0:
                            info.fps = info.avg_fps
                    if m_tbr:
                        info.r_fps = float(m_tbr.group(1))
                        if info.fps <= 0:
                            info.fps = info.r_fps
                    if info.avg_fps > 0 and info.r_fps > 0:
                        rel_diff = abs(info.avg_fps - info.r_fps) / max(info.avg_fps, info.r_fps)
                        if rel_diff > 0.03:
                            info.is_vfr = True
            except Exception:
                pass
        return info

    return info
