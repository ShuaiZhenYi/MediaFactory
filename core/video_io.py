"""视频管线通用基础原语：无死锁队列、VFR 时间轴对齐读帧、HDR 10/16-bit 色彩保留与安全子进程回收。"""

from __future__ import annotations

import queue
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .hardware import (
    CREATE_NO_WINDOW,
    HardwareCapabilities,
    HardwareSettings,
    resolve_video_encoder,
)
from .media_info import MediaInfo


def put_with_abort(
    q: "queue.Queue[Any]",
    item: Any,
    is_aborted: Callable[[], bool],
    timeout: float = 0.1,
) -> bool:
    """可中断的队列写入：队列满时定时检查中止标志，彻底杜绝生产者死锁。"""
    while True:
        if is_aborted():
            return False
        try:
            q.put(item, timeout=timeout)
            return True
        except queue.Full:
            continue


def get_with_abort(
    q: "queue.Queue[Any]",
    is_aborted: Callable[[], bool],
    timeout: float = 0.1,
) -> Tuple[bool, Any]:
    """可中断的队列读取：队列空时定时检查中止标志，返回 (got_item, item)。"""
    while True:
        if is_aborted():
            return False, None
        try:
            return True, q.get(timeout=timeout)
        except queue.Empty:
            continue


def drain_queue(q: "queue.Queue[Any]", on_drop: Optional[Callable[[Any], None]] = None) -> None:
    """非阻塞排空队列并可选释放残留资源。"""
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            break
        if on_drop is not None and item is not None:
            try:
                on_drop(item)
            except Exception:
                pass


class StderrDrainer:
    """后台持续排空子进程 stderr，防止 Windows 管道缓冲区写满死锁。"""

    def __init__(self, pipe, max_lines: int = 40) -> None:
        self._pipe = pipe
        self._max_lines = max_lines
        self._lines: List[str] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        if pipe is not None:
            self._thread.start()

    def _run(self) -> None:
        try:
            for raw in self._pipe:
                if isinstance(raw, bytes):
                    txt = raw.decode("utf-8", errors="ignore").strip()
                else:
                    txt = str(raw).strip()
                if txt:
                    with self._lock:
                        self._lines.append(txt)
                        if len(self._lines) > self._max_lines:
                            self._lines.pop(0)
        except Exception:
            pass

    def join(self, timeout: float = 2.0) -> str:
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._lock:
            return "\n".join(self._lines)


def terminate_process_safely(proc: Optional[subprocess.Popen]) -> None:
    """安全终止并回收子进程：先 terminate/kill 并等待退出，再关闭管道，避免句柄阻塞死锁。"""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
    except Exception:
        pass
    for pipe in (proc.stdin, proc.stderr, proc.stdout):
        try:
            if pipe is not None and not pipe.closed:
                pipe.close()
        except Exception:
            pass


def resolve_container_video_codec(output_format: str, requested_codec: str) -> str:
    """按目标封装格式归一化视频编码器（防止 WebM 容器误配 H.264 导致封装写头崩溃）。"""
    fmt = (output_format or "").lower().lstrip(".")
    codec = (requested_codec or "h264").lower()
    if fmt == "webm" and codec not in ("vp9", "av1"):
        return "vp9"
    return codec


def select_container_audio_args(
    input_path: str,
    output_format: str,
    audio_mode: str,
    audio_bitrate: str = "192k",
) -> List[str]:
    """根据源路径与目标容器安全选择音频编码参数，防止跨容器 -c:a copy 失败。"""
    if audio_mode == "mute":
        return ["-an"]
    dst_fmt = (output_format or "").lower().lstrip(".")
    src_ext = Path(input_path).suffix.lower().lstrip(".")
    if dst_fmt == "webm":
        if audio_mode == "copy" and src_ext == "webm":
            return ["-c:a", "copy"]
        return ["-c:a", "libopus", "-b:a", "128k"]
    if audio_mode == "copy":
        if dst_fmt == "mkv" or src_ext in ("mp4", "mov", "m4v"):
            return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", audio_bitrate]


def _safe_yuv_colorspace(cs: str) -> str:
    low = (cs or "").strip().lower()
    if not low or low in ("gbr", "rgb", "unknown", "reserved", "ycgco"):
        return ""
    return low


def _safe_color_tag(val: str) -> str:
    low = (val or "").strip().lower()
    if not low or low in ("unknown", "reserved"):
        return ""
    return low


def build_color_metadata_args(info: MediaInfo, preserve_hdr: bool) -> List[str]:
    """根据源视频色彩信息构造 FFmpeg 输出色彩标签，防止静默丢失 HDR/BT.709 元数据及误传 RGB(gbr) 导致 YUV 编码失败。"""
    args: List[str] = []
    if info.is_hdr and preserve_hdr:
        cs = _safe_yuv_colorspace(info.color_space) or "bt2020nc"
        cp = _safe_color_tag(info.color_primaries) or "bt2020"
        trc = _safe_color_tag(info.color_trc) or "smpte2084"
        args += ["-colorspace", cs, "-color_primaries", cp, "-color_trc", trc]
        return args

    if info.is_hdr and not preserve_hdr:
        # 经过 HDR->SDR 色调映射后显式标注标准 BT.709 SDR
        args += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        return args

    cs = _safe_yuv_colorspace(info.color_space)
    cp = _safe_color_tag(info.color_primaries)
    trc = _safe_color_tag(info.color_trc)
    if cs:
        args += ["-colorspace", cs]
    elif (info.color_space or "").strip().lower() in ("gbr", "rgb"):
        # 源视频为 RGB/gbr 但管线输出 YUV 时显式标为 bt709，避免部分硬件编码器拒绝 gbr
        args += ["-colorspace", "bt709"]
    if cp:
        args += ["-color_primaries", cp]
    if trc:
        args += ["-color_trc", trc]
    return args


def adapt_encoder_for_hdr(
    codec_family: str,
    info: MediaInfo,
    preserve_hdr: bool,
    caps: HardwareCapabilities,
    hw_settings: HardwareSettings,
    quality_crf: int,
) -> dict:
    """解析编码器参数；当需要保留 10-bit/HDR 时自动升级为 10-bit 像素格式编码配置。"""
    wants_10bit = preserve_hdr and (info.is_hdr or info.is_10bit)
    eff_codec = codec_family
    if wants_10bit and codec_family.lower() == "h264":
        # H.264 硬件编码普遍不支持 10-bit HDR，优先切换 HEVC 以完整保留 10-bit HDR
        if caps.nvenc_hevc or caps.qsv_hevc or caps.amf_hevc:
            eff_codec = "hevc"

    enc = resolve_video_encoder(eff_codec, caps, hw_settings, quality_crf=quality_crf)
    if not wants_10bit:
        return enc

    args = list(enc["args"])
    encoder_name = str(enc["encoder"])
    label = str(enc["label"])

    def _replace_pix_fmt(arg_list: List[str], new_fmt: str) -> List[str]:
        out = list(arg_list)
        if "-pix_fmt" in out:
            i = out.index("-pix_fmt")
            if i + 1 < len(out):
                out[i + 1] = new_fmt
                return out
        out += ["-pix_fmt", new_fmt]
        return out

    if encoder_name == "hevc_nvenc":
        args = _replace_pix_fmt(args, "p010le")
        if "-profile:v" not in args:
            args += ["-profile:v", "main10"]
        if info.is_hdr:
            # hevc_nvenc 不会自动将顶层 -color_primaries/-color_trc 写入 SPS VUI，需通过 hevc_metadata bsf 注入
            cp_map = {"bt709": 1, "bt2020": 9}
            trc_map = {"bt709": 1, "smpte2084": 16, "arib-std-b67": 18}
            cs_map = {"bt709": 1, "bt2020nc": 9, "bt2020c": 10}
            cp_code = cp_map.get(_safe_color_tag(info.color_primaries), 9)
            trc_code = trc_map.get(_safe_color_tag(info.color_trc), 16)
            cs_code = cs_map.get(_safe_yuv_colorspace(info.color_space), 9)
            args += [
                "-bsf:v",
                f"hevc_metadata=colour_primaries={cp_code}:transfer_characteristics={trc_code}:matrix_coefficients={cs_code}",
            ]
        label = f"{label} 10-bit HDR"
    elif encoder_name in ("libx265", "libx264", "libvpx-vp9"):
        args = _replace_pix_fmt(args, "yuv420p10le")
        if encoder_name == "libx265" and info.is_hdr:
            cs = info.color_space or "bt2020nc"
            cp = info.color_primaries or "bt2020"
            trc = info.color_trc or "smpte2084"
            vui_str = f"repeat-headers=1:colorprim={cp}:transfer={trc}:colormatrix={cs}"
            if "-x265-params" in args:
                xi = args.index("-x265-params")
                if xi + 1 < len(args):
                    args[xi + 1] = f"{args[xi + 1]}:{vui_str}"
            else:
                args += ["-x265-params", vui_str]
        label = f"{label} 10-bit HDR"
    elif "nvenc" in encoder_name or "qsv" in encoder_name or "amf" in encoder_name:
        # 不支持 10-bit 的硬编器回退至 libx265 10-bit 以保 HDR 精度
        cpu_enc = resolve_video_encoder(
            "hevc",
            caps,
            HardwareSettings(preferred_backend="cpu", use_opencl=hw_settings.use_opencl),
            quality_crf=quality_crf,
        )
        args = _replace_pix_fmt(list(cpu_enc["args"]), "yuv420p10le")
        if info.is_hdr:
            cs = info.color_space or "bt2020nc"
            cp = info.color_primaries or "bt2020"
            trc = info.color_trc or "smpte2084"
            args += ["-x265-params", f"repeat-headers=1:colorprim={cp}:transfer={trc}:colormatrix={cs}"]
        encoder_name = str(cpu_enc["encoder"])
        label = f"{cpu_enc['label']} 10-bit HDR"

    return {
        "encoder": encoder_name,
        "args": args,
        "label": label,
        "is_hw": enc.get("is_hw", False) and encoder_name == enc["encoder"],
    }


def choose_output_fps(info: MediaInfo, cap_fps: float = 0.0) -> float:
    """选择最稳健的输出帧率：优先有效平均帧率，避免 VFR 时被极端标称值误导。"""
    if info.is_vfr and info.avg_fps > 1.0:
        return float(info.avg_fps)
    for cand in (cap_fps, info.avg_fps, info.fps, info.r_fps):
        if cand and 1.0 <= float(cand) <= 240.0:
            return float(cand)
    return 25.0


_FFMPEG_FEAT_LOCK = threading.Lock()
_FFMPEG_FEAT_CACHE: Dict[str, Dict[str, bool]] = {}


def probe_ffmpeg_features(ffmpeg_path: str) -> Dict[str, bool]:
    """探测 FFmpeg 版本与可用滤镜特性（如 fps_mode、zscale+tonemap、colorspace），按路径缓存。"""
    key = str(ffmpeg_path)
    with _FFMPEG_FEAT_LOCK:
        cached = _FFMPEG_FEAT_CACHE.get(key)
        if cached is not None:
            return dict(cached)

    feats = {
        "fps_mode": True,
        "zscale_tonemap": False,
        "colorspace": False,
    }
    try:
        r_help = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-h", "full"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=5.0,
            creationflags=CREATE_NO_WINDOW,
        )
        help_txt = (r_help.stdout or "") + "\n" + (r_help.stderr or "")
        if "fps_mode" in help_txt:
            feats["fps_mode"] = True
        elif "vsync" in help_txt:
            feats["fps_mode"] = False
    except Exception:
        pass

    try:
        r_flt = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=5.0,
            creationflags=CREATE_NO_WINDOW,
        )
        flt_txt = (r_flt.stdout or "") + "\n" + (r_flt.stderr or "")
        feats["zscale_tonemap"] = ("zscale" in flt_txt) and ("tonemap" in flt_txt)
        feats["colorspace"] = "colorspace" in flt_txt
    except Exception:
        pass

    with _FFMPEG_FEAT_LOCK:
        _FFMPEG_FEAT_CACHE[key] = dict(feats)
    return feats


class VideoFrameStream:
    """统一视频帧流读取器：自动按需切换极速 OpenCV 解码与 FFmpeg VFR/HDR 精确管线解码。

    - 普通 8-bit CFR 视频：直接使用 cv2.VideoCapture，开销最低。
    - VFR 变帧率视频：通过 FFmpeg `fps=<target_fps>` 按每帧原始 PTS 同步重采样为严格 CFR 帧序列，
      确保逐帧处理后写回音轨 0 漂移。
    - HDR / 10-bit 视频：
      * `prefer_16bit_hdr=True` 时以 `bgr48le` (uint16) 解码，保留 10-bit/HDR 完整动态范围。
      * `prefer_16bit_hdr=False` 时（如 AI 超分/黑板增强等 8-bit 算子）通过 FFmpeg `zscale+tonemap`
        正确色调映射到 BT.709 `bgr24`，不产生发灰错色画面。
    """

    def __init__(
        self,
        video_path: str,
        info: MediaInfo,
        ffmpeg_path: Optional[str],
        start_sec: float = 0.0,
        end_sec: float = 0.0,
        prefer_16bit_hdr: bool = False,
        force_ffmpeg_cfr: bool = False,
    ) -> None:
        self.video_path = video_path
        self.info = info
        self.ffmpeg_path = ffmpeg_path
        self.start_sec = max(0.0, float(start_sec))
        self.end_sec = max(0.0, float(end_sec))
        self._cap: Optional[cv2.VideoCapture] = None
        self._cap_lock = threading.Lock()
        self._aborted = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._stderr: Optional[StderrDrainer] = None

        self.width = int(info.width or 0)
        self.height = int(info.height or 0)
        self.fps = choose_output_fps(info)
        self.is_16bit = False
        self.hdr_preserved = False
        self.tonemapped_to_sdr = False
        self.raw_pix_fmt = "bgr24"
        self._frame_bytes = 0
        self._target_frames = 0
        self._read_idx = 0

        need_hdr_pipe = bool(info.is_hdr or info.is_10bit)
        need_vfr_pipe = bool(info.is_vfr or force_ffmpeg_cfr)
        use_ffmpeg = bool(ffmpeg_path and (need_hdr_pipe or need_vfr_pipe))

        # 若尚未获知宽高，先快速用 OpenCV 读一次元数据
        if self.width <= 0 or self.height <= 0:
            probe_cap = cv2.VideoCapture(video_path)
            if probe_cap.isOpened():
                self.width = int(probe_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.width)
                self.height = int(probe_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.height)
                cap_fps = float(probe_cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if not info.is_vfr and cap_fps > 1.0:
                    self.fps = cap_fps
                probe_cap.release()

        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"无法读取视频分辨率: {video_path}")

        if use_ffmpeg and ffmpeg_path:
            self._open_ffmpeg(ffmpeg_path, prefer_16bit_hdr=prefer_16bit_hdr, need_hdr_pipe=need_hdr_pipe)
        else:
            self._open_opencv()

    def _open_opencv(self) -> None:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {self.video_path}")
        self._cap = cap
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.width)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.height)
        cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = choose_output_fps(self.info, cap_fps=cap_fps)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or self.info.frame_count or 0)

        start_frame = int(max(0, round(self.start_sec * self.fps)))
        if self.end_sec > self.start_sec:
            end_frame = int(round(self.end_sec * self.fps))
            if total > 0:
                end_frame = min(end_frame, total)
            self._target_frames = max(1, end_frame - start_frame)
        else:
            self._target_frames = max(0, total - start_frame) if total > 0 else 0

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        self.is_16bit = False
        self.raw_pix_fmt = "bgr24"
        self._frame_bytes = self.width * self.height * 3

    def _open_ffmpeg(self, ffmpeg_path: str, prefer_16bit_hdr: bool, need_hdr_pipe: bool) -> None:
        feats = probe_ffmpeg_features(ffmpeg_path)
        cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
        if self.start_sec > 0:
            cmd += ["-ss", f"{self.start_sec:.3f}"]
        if self.end_sec > self.start_sec:
            cmd += ["-t", f"{self.end_sec - self.start_sec:.3f}"]
        cmd += ["-i", self.video_path]

        vf_parts: List[str] = []
        if self.info.is_vfr or self.fps > 0:
            vf_parts.append(f"fps={self.fps:.6f}")

        if need_hdr_pipe and prefer_16bit_hdr:
            self.is_16bit = True
            self.hdr_preserved = bool(self.info.is_hdr)
            self.raw_pix_fmt = "bgr48le"
            self._frame_bytes = self.width * self.height * 3 * 2
        elif self.info.is_hdr and not prefer_16bit_hdr:
            # 将 HDR (PQ/HLG) 尽量色调映射至 8-bit BT.709 SDR；若精简构建缺失 zscale 则安全降级
            if feats["zscale_tonemap"]:
                vf_parts.append(
                    "zscale=t=linear:npl=100,format=gbrpf32le,"
                    "zscale=p=bt709,tonemap=hable:desat=0,"
                    "zscale=t=bt709:m=bt709:r=tv,format=bgr24"
                )
            elif feats["colorspace"]:
                vf_parts.append("colorspace=all=bt709:iall=bt2020:fast=0,format=bgr24")
            else:
                vf_parts.append("format=bgr24")
            self.is_16bit = False
            self.tonemapped_to_sdr = True
            self.raw_pix_fmt = "bgr24"
            self._frame_bytes = self.width * self.height * 3
        else:
            self.is_16bit = False
            self.raw_pix_fmt = "bgr24"
            self._frame_bytes = self.width * self.height * 3

        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts)]

        sync_args = ["-fps_mode", "cfr"] if feats["fps_mode"] else ["-vsync", "cfr"]
        cmd += sync_args + [
            "-f", "rawvideo",
            "-pix_fmt", self.raw_pix_fmt,
            "-an", "-sn", "-dn",
            "-",
        ]

        dur = self.info.duration_sec
        if self.end_sec > self.start_sec:
            dur = self.end_sec - self.start_sec
        elif self.start_sec > 0 and dur > self.start_sec:
            dur = dur - self.start_sec
        self._target_frames = max(0, int(round(dur * self.fps))) if dur > 0 else 0

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=max(1024 * 1024, self._frame_bytes * 2),
            creationflags=CREATE_NO_WINDOW,
        )
        self._stderr = StderrDrainer(self._proc.stderr)

    @property
    def estimated_frames(self) -> int:
        return self._target_frames

    def abort(self) -> None:
        """线程安全地中止流读取：唤醒阻塞中的 FFmpeg 管道并标记中止，不强夺 OpenCV 锁。"""
        self._aborted.set()
        proc = self._proc
        if proc is not None:
            terminate_process_safely(proc)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._aborted.is_set():
            return False, None
        if self._cap is not None:
            with self._cap_lock:
                cap = self._cap
                if cap is None or self._aborted.is_set():
                    return False, None
                if self._target_frames > 0 and self._read_idx >= self._target_frames:
                    return False, None
                ok, frame = cap.read()
                if not ok or frame is None:
                    return False, None
                self._read_idx += 1
                return True, frame

        proc = self._proc
        if proc is None or proc.stdout is None:
            return False, None

        buf = bytearray()
        need = self._frame_bytes
        while len(buf) < need:
            if self._aborted.is_set():
                return False, None
            chunk = proc.stdout.read(need - len(buf))
            if not chunk:
                break
            buf.extend(chunk)

        if self._aborted.is_set():
            return False, None

        if len(buf) == 0:
            try:
                rc = proc.wait(timeout=5.0)
            except Exception:
                rc = proc.poll()
            if rc not in (0, None):
                err_txt = self._stderr.join(timeout=1.0) if self._stderr else ""
                raise RuntimeError(f"视频解码进程异常退出 (code={rc}): {err_txt[-400:]}")
            return False, None

        if len(buf) < need:
            try:
                rc = proc.wait(timeout=3.0)
            except Exception:
                rc = proc.poll()
            err_txt = self._stderr.join(timeout=1.0) if self._stderr else ""
            raise RuntimeError(
                f"视频解码流意外截断（预期 {need} 字节，实收 {len(buf)} 字节，code={rc}）: {err_txt[-300:]}"
            )

        self._read_idx += 1
        dtype = np.uint16 if self.is_16bit else np.uint8
        arr = np.frombuffer(buf, dtype=dtype).reshape((self.height, self.width, 3)).copy()
        return True, arr

    def close(self) -> None:
        self._aborted.set()
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
        if self._proc is not None:
            terminate_process_safely(self._proc)
            if self._stderr is not None:
                self._stderr.join(timeout=1.0)
            self._proc = None
            self._stderr = None

    def __enter__(self) -> "VideoFrameStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
