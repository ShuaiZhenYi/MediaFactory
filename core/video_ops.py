"""高性能视频处理引擎（FFmpeg NVENC/QSV 硬件加速 + OpenCV OpenCL 单次 remap 流水线）。

两大处理管线：
1. FFmpeg 硬件直通管线：格式转换、压缩、分辨率缩放、片段剪辑、倍速、提取音频、高质量色板 GIF。
   自动优先 NVIDIA NVENC (H.264/HEVC/AV1) / Intel QSV / AMD AMF，异常自动回退 CPU。
2. 零临时文件视觉算子管线：视频四点透视拉平 / 视频智能去畸变 / 联合去畸变+透视。
   预计算一次 (map_x, map_y) 上传至 OpenCL GPU 显存，逐帧极速 remap 并流式喂给 FFmpeg NVENC 硬编码，
   同时直接无损复用原视频音轨 (-c:a copy)。
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .hardware import (
    CREATE_NO_WINDOW,
    HardwareCapabilities,
    HardwareSettings,
    apply_opencl_setting,
    detect_hardware,
    resolve_video_encoder,
)
from .media_info import probe_media
from .perspective import PerspectiveParams, build_perspective_maps, enhance_board_image
from .undistort import (
    UndistortParams,
    auto_estimate_distortion,
    build_combined_undistort_perspective_maps,
    build_undistort_maps,
    diagnosis_to_params,
)

ProgressCallback = Callable[[float, str], None]


@dataclass
class VideoProcessOptions:
    """视频处理统一配置参数。"""

    # 模式: "convert" | "extract_audio" | "to_gif" | "visual_pipeline"
    mode: str = "convert"
    output_format: str = "mp4"   # mp4 / mkv / mov / avi / webm / gif / mp3 / aac / wav / flac
    video_codec: str = "h264"    # h264 / hevc / av1 / vp9
    quality_crf: int = 22        # 16(极高) ~ 32(高压缩)
    # 分辨率调整: 0 表示保持原分辨率
    scale_height: int = 0        # 例如 1080 / 720 / 480 / 0(原画)
    target_fps: float = 0.0      # 0 表示保持原帧率
    # 剪辑与倍速
    start_sec: float = 0.0
    end_sec: float = 0.0         # 0 表示到结尾
    speed_factor: float = 1.0    # 0.5 ~ 4.0
    # 音频设置
    audio_mode: str = "copy"     # copy / aac / mute
    audio_bitrate: str = "192k"
    # GIF 设置
    gif_fps: int = 12
    gif_width: int = 640
    # 视觉算子（用于 mode == "visual_pipeline"）
    enable_undistort: bool = False
    auto_detect_undistort: bool = False
    undistort: Optional[UndistortParams] = None
    enable_perspective: bool = False
    perspective: Optional[PerspectiveParams] = None


def _parse_ffmpeg_time(line: str) -> Optional[float]:
    m = re.search(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", line)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _parse_ffmpeg_speed(line: str) -> str:
    parts = []
    m_fps = re.search(r"fps=\s*([\d.]+)", line)
    if m_fps and float(m_fps.group(1)) > 0:
        parts.append(f"{float(m_fps.group(1)):.0f} fps")
    m_spd = re.search(r"speed=\s*([\d.]+x)", line)
    if m_spd:
        parts.append(m_spd.group(1))
    return " · ".join(parts)


def _run_ffmpeg_with_progress(
    cmd: List[str],
    total_duration: float,
    engine_label: str,
    progress_cb: Optional[ProgressCallback],
    cancel_event: Optional[threading.Event],
) -> Tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1,
        creationflags=CREATE_NO_WINDOW,
    )
    stderr_tail: List[str] = []
    try:
        assert proc.stderr is not None
        for line in proc.stderr:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                raise InterruptedError("任务已取消")

            stripped = line.strip()
            if stripped:
                stderr_tail.append(stripped)
                if len(stderr_tail) > 25:
                    stderr_tail.pop(0)

            cur_t = _parse_ffmpeg_time(stripped)
            if cur_t is not None and total_duration > 0.05 and progress_cb:
                pct = min(99.0, max(1.0, (cur_t / total_duration) * 100.0))
                spd = _parse_ffmpeg_speed(stripped)
                msg = f"{engine_label} ({spd})" if spd else engine_label
                progress_cb(pct, msg)

        rc = proc.wait()
        return rc, "\n".join(stderr_tail[-8:])
    finally:
        if proc.poll() is None:
            proc.kill()


def _build_atempo_filters(speed: float) -> List[str]:
    """构建合法的 FFmpeg atempo 滤镜链（单个 atempo 仅支持 0.5~2.0）。"""
    filters = []
    rem = float(speed)
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    filters.append(f"atempo={rem:.4f}")
    return filters


def _process_video_ffmpeg_direct(
    input_path: str,
    output_path: str,
    options: VideoProcessOptions,
    caps: HardwareCapabilities,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback],
    cancel_event: Optional[threading.Event],
) -> str:
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    info = probe_media(input_path)
    total_dur = info.duration_sec
    if options.end_sec > options.start_sec > 0:
        total_dur = options.end_sec - options.start_sec
    elif options.end_sec > 0:
        total_dur = min(total_dur, options.end_sec) if total_dur > 0 else options.end_sec
    elif options.start_sec > 0 and total_dur > options.start_sec:
        total_dur = total_dur - options.start_sec

    if abs(options.speed_factor - 1.0) > 1e-3:
        total_dur = total_dur / max(0.25, options.speed_factor)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. 提取音频模式
    if options.mode == "extract_audio":
        cmd = [ff, "-y", "-hide_banner"]
        if options.start_sec > 0:
            cmd += ["-ss", f"{options.start_sec:.3f}"]
        cmd += ["-i", input_path]
        if options.end_sec > options.start_sec:
            cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
        cmd += ["-vn"]
        fmt = options.output_format.lower()
        if fmt == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", options.audio_bitrate]
        elif fmt == "aac" or fmt == "m4a":
            cmd += ["-c:a", "aac", "-b:a", options.audio_bitrate]
        elif fmt == "flac":
            cmd += ["-c:a", "flac"]
        else:
            cmd += ["-c:a", "pcm_s16le"]
        cmd.append(output_path)

        rc, err = _run_ffmpeg_with_progress(cmd, total_dur, "音频提取", progress_cb, cancel_event)
        if rc != 0:
            raise RuntimeError(f"音频提取失败:\n{err}")
        if progress_cb:
            progress_cb(100.0, "完成 (音频提取)")
        return "FFmpeg Audio"

    # 2. 高质量色板 GIF 模式
    if options.mode == "to_gif" or options.output_format.lower() == "gif":
        vf = (
            f"fps={max(5, min(30, options.gif_fps))},"
            f"scale={max(160, options.gif_width)}:-1:flags=lanczos,"
            "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer"
        )
        cmd = [ff, "-y", "-hide_banner"]
        if options.start_sec > 0:
            cmd += ["-ss", f"{options.start_sec:.3f}"]
        cmd += ["-i", input_path]
        if options.end_sec > options.start_sec:
            cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
        cmd += ["-vf", vf, "-loop", "0", output_path]

        rc, err = _run_ffmpeg_with_progress(cmd, total_dur, "高质量色板 GIF", progress_cb, cancel_event)
        if rc != 0:
            raise RuntimeError(f"GIF 转换失败:\n{err}")
        if progress_cb:
            progress_cb(100.0, "完成 (高质量 GIF)")
        return "FFmpeg GIF"

    # 3. 常规视频转换 / 压缩 / 剪辑 / 倍速
    codec_family = "vp9" if options.output_format.lower() == "webm" else options.video_codec
    enc = resolve_video_encoder(codec_family, caps, hw_settings, quality_crf=options.quality_crf)

    def _build_convert_cmd(use_hw_dec: bool, enc_info: dict) -> List[str]:
        cmd = [ff, "-y", "-hide_banner"]
        if use_hw_dec and hw_settings.use_hw_decode and caps.cuda_hwaccel and "nvenc" in str(enc_info["encoder"]):
            cmd += ["-hwaccel", "cuda"]
        if options.start_sec > 0:
            cmd += ["-ss", f"{options.start_sec:.3f}"]
        cmd += ["-i", input_path]
        if options.end_sec > options.start_sec:
            cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]

        vfilters: List[str] = []
        if options.scale_height > 0:
            vfilters.append(f"scale=-2:{options.scale_height}")
        if abs(options.speed_factor - 1.0) > 1e-3:
            vfilters.append(f"setpts={1.0 / options.speed_factor:.5f}*PTS")
        if options.target_fps > 0:
            vfilters.append(f"fps={options.target_fps:.2f}")
        if vfilters:
            cmd += ["-vf", ",".join(vfilters)]

        cmd += list(enc_info["args"])

        # 音频处理
        if options.audio_mode == "mute" or not info.has_audio:
            cmd += ["-an"]
        elif abs(options.speed_factor - 1.0) > 1e-3:
            afilters = _build_atempo_filters(options.speed_factor)
            cmd += ["-af", ",".join(afilters), "-c:a", "aac", "-b:a", options.audio_bitrate]
        elif options.audio_mode == "copy" and options.output_format.lower() in ("mp4", "mkv", "mov"):
            cmd += ["-c:a", "copy"]
        elif options.output_format.lower() == "webm":
            cmd += ["-c:a", "libopus", "-b:a", "128k"]
        else:
            cmd += ["-c:a", "aac", "-b:a", options.audio_bitrate]

        if options.output_format.lower() in ("mp4", "mov"):
            cmd += ["-movflags", "+faststart"]

        cmd.append(output_path)
        return cmd

    t0 = time.perf_counter()
    # 先尝试硬件解码+硬件编码，如果遇到冷门像素格式无法硬解，自动回退软解+硬编，再兜底 CPU
    cmd = _build_convert_cmd(use_hw_dec=True, enc_info=enc)
    rc, err = _run_ffmpeg_with_progress(cmd, total_dur, str(enc["label"]), progress_cb, cancel_event)

    if rc != 0 and hw_settings.use_hw_decode and "nvenc" in str(enc["encoder"]):
        cmd = _build_convert_cmd(use_hw_dec=False, enc_info=enc)
        rc, err = _run_ffmpeg_with_progress(cmd, total_dur, f"{enc['label']} (软解)", progress_cb, cancel_event)

    if rc != 0 and str(enc["encoder"]) not in ("libx264", "libx265", "libvpx-vp9"):
        cpu_fallback = resolve_video_encoder(
            codec_family,
            caps,
            HardwareSettings(preferred_backend="cpu", use_opencl=hw_settings.use_opencl),
            quality_crf=options.quality_crf,
        )
        cmd = _build_convert_cmd(use_hw_dec=False, enc_info=cpu_fallback)
        rc, err = _run_ffmpeg_with_progress(cmd, total_dur, f"{cpu_fallback['label']} (自动回退)", progress_cb, cancel_event)
        enc = cpu_fallback

    if rc != 0:
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        raise RuntimeError(f"视频转码失败:\n{err}")

    elapsed = max(0.01, time.perf_counter() - t0)
    if progress_cb:
        progress_cb(100.0, f"完成 ({elapsed:.1f}s · {enc['label']})")
    return str(enc["label"])


def _process_video_visual_pipeline(
    input_path: str,
    output_path: str,
    options: VideoProcessOptions,
    caps: HardwareCapabilities,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback],
    cancel_event: Optional[threading.Event],
) -> str:
    """视频逐帧视觉算子管线（OpenCL 预计算 LUT 单次 remap + FFmpeg NVENC 管道 + 原音轨直通）。"""
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    use_ocl = apply_opencl_setting(hw_settings.use_opencl)
    info = probe_media(input_path)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {input_path}")

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or info.width)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or info.height)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or info.fps or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or info.frame_count or 0)

        start_frame = int(max(0, options.start_sec * fps))
        end_frame = int(options.end_sec * fps) if options.end_sec > options.start_sec else total_frames
        if end_frame <= 0 or end_frame > total_frames > 0:
            end_frame = total_frames
        target_frames = max(1, end_frame - start_frame) if total_frames > 0 else 0

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # 读取首帧用于必要时的智能畸变自动检测
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError("视频读取首帧失败")

        u_params = options.undistort
        if options.enable_undistort and options.auto_detect_undistort:
            if progress_cb:
                progress_cb(2.0, "GeoCalib AI 多帧联合标定镜头焦距与畸变...")
            diag = auto_estimate_distortion(first_frame, file_path=input_path)
            u_params = diagnosis_to_params(
                diag,
                auto_crop=u_params.auto_crop if u_params else True,
                ensure_even_size=True,
                include_upright=not options.enable_perspective,
                include_volume=not options.enable_perspective,
            )

        # 预计算整段视频唯一的 (map_x, map_y) 查找表！
        enhance_mode = "none"
        if options.enable_undistort and options.enable_perspective and u_params and options.perspective:
            u_params.ensure_even_size = True
            options.perspective.ensure_even_size = True
            map_x, map_y, (out_w, out_h) = build_combined_undistort_perspective_maps(
                (src_h, src_w), u_params, options.perspective, points_in_undistorted_space=True
            )
            enhance_mode = options.perspective.enhance_mode
        elif options.enable_perspective and options.perspective:
            options.perspective.ensure_even_size = True
            map_x, map_y, (out_w, out_h) = build_perspective_maps((src_h, src_w), options.perspective)
            enhance_mode = options.perspective.enhance_mode
        elif options.enable_undistort and u_params:
            u_params.ensure_even_size = True
            map_x, map_y, (_, _, out_w, out_h), _, _ = build_undistort_maps((src_h, src_w), u_params)
        else:
            # 无需 remap 时退回恒等尺寸
            map_x, map_y = None, None
            out_w, out_h = src_w - (src_w % 2), src_h - (src_h % 2)

        # 若指定了目标高度缩放，对齐偶数尺寸
        resize_after: Optional[Tuple[int, int]] = None
        if options.scale_height > 0 and out_h != options.scale_height:
            ratio = options.scale_height / float(out_h)
            rw = max(2, int(round(out_w * ratio)))
            rh = max(2, int(options.scale_height))
            rw -= rw % 2
            rh -= rh % 2
            resize_after = (rw, rh)
            out_w, out_h = rw, rh

        # 确保 FFmpeg 编码宽高为偶数
        out_w = max(2, out_w - (out_w % 2))
        out_h = max(2, out_h - (out_h % 2))

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        enc = resolve_video_encoder(options.video_codec, caps, hw_settings, quality_crf=options.quality_crf)

        def _launch_encoder(enc_info: dict) -> subprocess.Popen:
            cmd = [
                ff,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}",
                "-r", f"{fps:.4f}",
                "-i", "-",
            ]
            # 无损复用原视频音轨
            has_audio_map = info.has_audio and options.audio_mode != "mute"
            if has_audio_map:
                if options.start_sec > 0:
                    cmd += ["-ss", f"{options.start_sec:.3f}"]
                cmd += ["-i", input_path]
                if options.end_sec > options.start_sec:
                    cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
                cmd += ["-map", "0:v:0", "-map", "1:a:0?"]

            cmd += list(enc_info["args"])
            if has_audio_map:
                cmd += ["-c:a", "copy", "-shortest"]
            else:
                cmd += ["-an"]

            if options.output_format.lower() in ("mp4", "mov"):
                cmd += ["-movflags", "+faststart"]
            cmd.append(output_path)

            return subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=16 * 1024 * 1024,
                creationflags=CREATE_NO_WINDOW,
            )

        proc = _launch_encoder(enc)
        # 提前把 remap 查找表上传至 OpenCL 显存，整个视频只上传 1 次
        u_mx = cv2.UMat(map_x) if (use_ocl and map_x is not None) else None
        u_my = cv2.UMat(map_y) if (use_ocl and map_y is not None) else None

        # 异步读帧队列，把磁盘/解码 I/O 与 GPU remap + NVENC 编码重叠执行
        frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=12)
        stop_reader = threading.Event()

        def _reader_worker() -> None:
            try:
                frame_q.put(first_frame)
                idx = 1
                while not stop_reader.is_set():
                    if target_frames > 0 and idx >= target_frames:
                        break
                    ok_r, fr = cap.read()
                    if not ok_r or fr is None:
                        break
                    frame_q.put(fr)
                    idx += 1
            finally:
                frame_q.put(None)

        reader_thread = threading.Thread(target=_reader_worker, daemon=True)
        reader_thread.start()

        engine_tag = f"{'OpenCL' if use_ocl else 'CPU'} + {enc['label']}"
        t0 = time.perf_counter()
        processed = 0
        last_report = t0

        try:
            assert proc.stdin is not None
            while True:
                if cancel_event and cancel_event.is_set():
                    stop_reader.set()
                    proc.terminate()
                    raise InterruptedError("任务已取消")

                frame = frame_q.get()
                if frame is None:
                    break

                if map_x is not None and map_y is not None:
                    if use_ocl and u_mx is not None and u_my is not None:
                        out_frame = cv2.remap(
                            cv2.UMat(frame),
                            u_mx,
                            u_my,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                        ).get()
                    else:
                        out_frame = cv2.remap(
                            frame,
                            map_x,
                            map_y,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                        )
                else:
                    out_frame = frame

                if enhance_mode != "none":
                    out_frame = enhance_board_image(out_frame, enhance_mode)

                if resize_after is not None:
                    out_frame = cv2.resize(out_frame, resize_after, interpolation=cv2.INTER_AREA)

                # 确保严格符合管道尺寸
                if out_frame.shape[1] != out_w or out_frame.shape[0] != out_h:
                    out_frame = out_frame[:out_h, :out_w]

                try:
                    proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))
                except BrokenPipeError:
                    break

                processed += 1
                now = time.perf_counter()
                if progress_cb and (now - last_report >= 0.25):
                    last_report = now
                    speed_fps = processed / max(0.01, now - t0)
                    pct = min(99.0, (processed / target_frames) * 100.0) if target_frames > 0 else 50.0
                    progress_cb(pct, f"{engine_tag} · {speed_fps:.1f} fps")

            try:
                proc.stdin.close()
            except Exception:
                pass
            stderr_msg = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"视频编码管道异常 (code={rc}): {stderr_msg[-400:]}")

            elapsed = max(0.01, time.perf_counter() - t0)
            avg_fps = processed / elapsed
            if progress_cb:
                progress_cb(100.0, f"完成 ({elapsed:.1f}s · 平均 {avg_fps:.1f} fps · {engine_tag})")
            return engine_tag
        except Exception:
            stop_reader.set()
            if proc.poll() is None:
                proc.kill()
            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except OSError:
                    pass
            raise
        finally:
            stop_reader.set()
            reader_thread.join(timeout=2.0)
    finally:
        cap.release()


def process_video_file(
    input_path: str,
    output_path: str,
    options: VideoProcessOptions,
    hw_settings: HardwareSettings,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """视频处理统一入口：自动分流至 FFmpeg 硬件直通管线或 OpenCL+NVENC 视觉算子管线。"""
    caps = detect_hardware()
    needs_visual = options.mode == "visual_pipeline" or options.enable_undistort or options.enable_perspective
    if needs_visual:
        return _process_video_visual_pipeline(
            input_path, output_path, options, caps, hw_settings, progress_cb, cancel_event
        )
    return _process_video_ffmpeg_direct(
        input_path, output_path, options, caps, hw_settings, progress_cb, cancel_event
    )
