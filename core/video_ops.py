"""高性能视频处理引擎（FFmpeg NVENC/QSV 硬件加速 + OpenCV OpenCL 单次 remap 流水线）。

两大处理管线：
1. FFmpeg 硬件直通管线：格式转换、压缩、分辨率缩放、片段剪辑、倍速、提取音频、高质量色板 GIF。
   - 输入侧精确区间截断（-ss / -t 位于 -i 之前），剪辑叠加倍速区间 100% 精准。
   - 原子暂存发布，失败/取消绝不误删已有成品。
2. 零临时文件视觉算子管线：视频四点透视拉平 / 视频智能去畸变 / 联合去畸变+透视。
   - 自动检测 VFR 变帧率并同步至严格 CFR 时间轴，移除 `-shortest` 避免短音轨截断画面尾部。
   - 对 10-bit/HDR 视频在无 8-bit 板书增强时走 16-bit bgr48le 全程 HDR 保留管线并透传色彩元数据；
     走 8-bit 增强时自动执行正确的 HDR->SDR 色调映射。
   - 无死锁中断队列 + 异步 stderr 排空 + 原子发布。
"""

from __future__ import annotations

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

from .atomic_io import staged_output_path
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


@dataclass
class VideoProcessOptions:
    """视频处理统一配置参数。"""

    mode: str = "convert"
    output_format: str = "mp4"
    video_codec: str = "h264"
    quality_crf: int = 22
    scale_height: int = 0
    target_fps: float = 0.0
    start_sec: float = 0.0
    end_sec: float = 0.0
    speed_factor: float = 1.0
    audio_mode: str = "copy"
    audio_bitrate: str = "192k"
    gif_fps: int = 12
    gif_width: int = 640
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1,
        creationflags=CREATE_NO_WINDOW,
    )
    stderr_tail: List[str] = []
    done_ev = threading.Event()

    def _watch_cancel() -> None:
        while not done_ev.is_set():
            if cancel_event is not None and cancel_event.is_set():
                terminate_process_safely(proc)
                return
            done_ev.wait(timeout=0.08)

    watcher: Optional[threading.Thread] = None
    if cancel_event is not None:
        watcher = threading.Thread(target=_watch_cancel, daemon=True)
        watcher.start()

    try:
        assert proc.stderr is not None
        for line in proc.stderr:
            if cancel_event and cancel_event.is_set():
                terminate_process_safely(proc)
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

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("任务已取消")
        rc = proc.wait()
        return rc, "\n".join(stderr_tail[-8:])
    finally:
        done_ev.set()
        terminate_process_safely(proc)
        if watcher is not None and watcher.is_alive():
            watcher.join(timeout=1.0)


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
    if options.end_sec > options.start_sec:
        total_dur = options.end_sec - options.start_sec
    elif options.start_sec > 0 and total_dur > options.start_sec:
        total_dur = total_dur - options.start_sec

    if abs(options.speed_factor - 1.0) > 1e-3:
        total_dur = total_dur / max(0.25, options.speed_factor)

    # 1. 提取音频模式
    if options.mode == "extract_audio":
        with staged_output_path(output_path) as staged_out:
            cmd = [ff, "-y", "-hide_banner"]
            if options.start_sec > 0:
                cmd += ["-ss", f"{options.start_sec:.3f}"]
            if options.end_sec > options.start_sec:
                cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
            cmd += ["-i", input_path, "-vn"]
            fmt = options.output_format.lower()
            if fmt == "mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", options.audio_bitrate]
            elif fmt == "aac" or fmt == "m4a":
                cmd += ["-c:a", "aac", "-b:a", options.audio_bitrate]
            elif fmt == "flac":
                cmd += ["-c:a", "flac"]
            else:
                cmd += ["-c:a", "pcm_s16le"]
            cmd.append(staged_out)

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
        with staged_output_path(output_path) as staged_out:
            cmd = [ff, "-y", "-hide_banner"]
            if options.start_sec > 0:
                cmd += ["-ss", f"{options.start_sec:.3f}"]
            if options.end_sec > options.start_sec:
                cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
            cmd += ["-i", input_path, "-vf", vf, "-loop", "0", staged_out]

            rc, err = _run_ffmpeg_with_progress(cmd, total_dur, "高质量色板 GIF", progress_cb, cancel_event)
            if rc != 0:
                raise RuntimeError(f"GIF 转换失败:\n{err}")
        if progress_cb:
            progress_cb(100.0, "完成 (高质量 GIF)")
        return "FFmpeg GIF"

    # 3. 常规视频转换 / 压缩 / 剪辑 / 倍速（输入侧 -ss/-t 确保剪辑叠加倍速严格只取原片区间）
    codec_family = "vp9" if options.output_format.lower() == "webm" else options.video_codec
    preserve_hdr = bool(info.is_hdr or info.is_10bit)
    enc = adapt_encoder_for_hdr(
        codec_family, info, preserve_hdr=preserve_hdr, caps=caps, hw_settings=hw_settings, quality_crf=options.quality_crf
    )
    color_args = build_color_metadata_args(info, preserve_hdr=preserve_hdr)

    def _build_convert_cmd(use_hw_dec: bool, enc_info: dict, dst_path: str) -> List[str]:
        cmd = [ff, "-y", "-hide_banner"]
        if (
            use_hw_dec
            and not preserve_hdr
            and hw_settings.use_hw_decode
            and caps.cuda_hwaccel
            and "nvenc" in str(enc_info["encoder"])
        ):
            cmd += ["-hwaccel", "cuda"]
        if options.start_sec > 0:
            cmd += ["-ss", f"{options.start_sec:.3f}"]
        # 关键修复：将 -t 放在 -i 之前作为输入侧截断，防止 setpts/atempo 倍速把输出时长拉长并吃进区间外画面
        if options.end_sec > options.start_sec:
            cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
        cmd += ["-i", input_path]

        vfilters: List[str] = []
        if options.scale_height > 0:
            vfilters.append(f"scale=-2:{options.scale_height}")
        if abs(options.speed_factor - 1.0) > 1e-3:
            vfilters.append(f"setpts={1.0 / options.speed_factor:.6f}*PTS")
        if options.target_fps > 0:
            vfilters.append(f"fps={options.target_fps:.2f}")
        if vfilters:
            cmd += ["-vf", ",".join(vfilters)]

        cmd += list(enc_info["args"])
        cmd += color_args

        # 音频/字幕处理：按容器选择合法编码器，叠加倍速滤镜，兼容音轨三态，且裁剪超长音轨
        fmt_low = options.output_format.lower()
        audio_allowed = options.audio_mode != "mute" and info.audio_state != "absent"
        has_sub_map = fmt_low == "mkv" and bool(info.has_subtitles)
        if audio_allowed:
            cmd += ["-map", "0:v:0", "-map", "0:a?"]
        else:
            cmd += ["-map", "0:v:0", "-an"]
        if has_sub_map:
            cmd += ["-map", "0:s?", "-c:s", "copy"]

        if options.end_sec <= options.start_sec and info.duration_sec > 0 and info.audio_duration_sec > info.duration_sec + 0.15:
            out_t_limit = info.duration_sec / max(0.25, float(options.speed_factor))
            cmd += ["-t", f"{out_t_limit:.3f}"]

        if audio_allowed:
            if fmt_low == "webm":
                audio_enc_args = ["-c:a", "libopus", "-b:a", "128k"]
            else:
                audio_enc_args = ["-c:a", "aac", "-b:a", options.audio_bitrate]

            if abs(options.speed_factor - 1.0) > 1e-3:
                afilters = _build_atempo_filters(options.speed_factor)
                cmd += ["-af", ",".join(afilters)] + audio_enc_args
            elif options.audio_mode == "copy" and fmt_low in ("mp4", "mkv", "mov"):
                cmd += ["-c:a", "copy"]
            else:
                cmd += audio_enc_args

        if options.output_format.lower() in ("mp4", "mov"):
            cmd += ["-movflags", "+faststart"]

        cmd.append(dst_path)
        return cmd

    t0 = time.perf_counter()
    with staged_output_path(output_path) as staged_out:
        cmd = _build_convert_cmd(use_hw_dec=True, enc_info=enc, dst_path=staged_out)
        rc, err = _run_ffmpeg_with_progress(cmd, total_dur, str(enc["label"]), progress_cb, cancel_event)

        if rc != 0 and hw_settings.use_hw_decode and "nvenc" in str(enc["encoder"]):
            cmd = _build_convert_cmd(use_hw_dec=False, enc_info=enc, dst_path=staged_out)
            rc, err = _run_ffmpeg_with_progress(cmd, total_dur, f"{enc['label']} (软解)", progress_cb, cancel_event)

        if rc != 0 and str(enc["encoder"]) not in ("libx264", "libx265", "libvpx-vp9"):
            cpu_fallback = adapt_encoder_for_hdr(
                codec_family,
                info,
                preserve_hdr=preserve_hdr,
                caps=caps,
                hw_settings=HardwareSettings(preferred_backend="cpu", use_opencl=hw_settings.use_opencl),
                quality_crf=options.quality_crf,
            )
            cmd = _build_convert_cmd(use_hw_dec=False, enc_info=cpu_fallback, dst_path=staged_out)
            rc, err = _run_ffmpeg_with_progress(
                cmd, total_dur, f"{cpu_fallback['label']} (自动回退)", progress_cb, cancel_event
            )
            enc = cpu_fallback

        if rc != 0:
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
    """视频逐帧视觉算子管线（VFR 同步 + 16-bit HDR 透传 + OpenCL LUT 单次 remap + 无死锁队列 + 原子发布）。"""
    ff = caps.ffmpeg_path
    if not ff:
        raise RuntimeError("未找到可用的 FFmpeg 可执行文件")

    use_ocl = apply_opencl_setting(hw_settings.use_opencl)
    info = probe_media(input_path)

    enhance_mode_req = options.perspective.enhance_mode if (options.enable_perspective and options.perspective) else "none"
    # 黑板/白板增强仅支持 8-bit，因此无板书增强时可全程 16-bit 保留 HDR/10-bit
    prefer_16bit_hdr = (enhance_mode_req == "none")

    with VideoFrameStream(
        input_path,
        info,
        ffmpeg_path=ff,
        start_sec=options.start_sec,
        end_sec=options.end_sec,
        prefer_16bit_hdr=prefer_16bit_hdr,
    ) as stream:
        src_w, src_h = stream.width, stream.height
        fps = stream.fps
        target_frames = stream.estimated_frames

        ok, first_frame = stream.read()
        if not ok or first_frame is None:
            raise ValueError("视频读取首帧失败")

        first_u8 = (first_frame >> 8).astype(np.uint8) if stream.is_16bit else first_frame

        u_params = options.undistort
        if options.enable_undistort and options.auto_detect_undistort:
            if progress_cb:
                progress_cb(2.0, "GeoCalib AI 多帧联合标定镜头焦距与畸变...")
            diag = auto_estimate_distortion(first_u8, file_path=input_path)
            u_params = diagnosis_to_params(
                diag,
                auto_crop=u_params.auto_crop if u_params else True,
                ensure_even_size=True,
                include_upright=not options.enable_perspective,
                include_volume=not options.enable_perspective,
            )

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
            map_x, map_y = None, None
            out_w, out_h = src_w - (src_w % 2), src_h - (src_h % 2)

        resize_after: Optional[Tuple[int, int]] = None
        if options.scale_height > 0 and out_h != options.scale_height:
            ratio = options.scale_height / float(out_h)
            rw = max(2, int(round(out_w * ratio)))
            rh = max(2, int(options.scale_height))
            rw -= rw % 2
            rh -= rh % 2
            resize_after = (rw, rh)
            out_w, out_h = rw, rh

        out_w = max(2, out_w - (out_w % 2))
        out_h = max(2, out_h - (out_h % 2))

        preserve_hdr = bool(stream.hdr_preserved or stream.is_16bit)
        eff_codec = resolve_container_video_codec(options.output_format, options.video_codec)
        enc = adapt_encoder_for_hdr(
            eff_codec,
            info,
            preserve_hdr=preserve_hdr,
            caps=caps,
            hw_settings=hw_settings,
            quality_crf=options.quality_crf,
        )
        color_args = build_color_metadata_args(info, preserve_hdr=preserve_hdr)

        frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=8)
        stop_reader = threading.Event()
        reader_err: List[BaseException] = []

        def _is_aborted() -> bool:
            return stop_reader.is_set() or (cancel_event is not None and cancel_event.is_set())

        def _reader_worker() -> None:
            try:
                if not put_with_abort(frame_q, first_frame, _is_aborted):
                    return
                while not _is_aborted():
                    ok_r, fr = stream.read()
                    if not ok_r or fr is None:
                        break
                    if not put_with_abort(frame_q, fr, _is_aborted):
                        break
            except BaseException as exc:
                reader_err.append(exc)
                stop_reader.set()
            finally:
                put_with_abort(frame_q, None, _is_aborted)

        # OpenCL 16-bit remap 兼容：8-bit 走 OpenCL，16-bit 用 CPU SIMD（避免部分显卡 OpenCL 驱动不兼容 uint16）
        use_ocl_now = bool(use_ocl and not stream.is_16bit)
        u_mx = cv2.UMat(map_x) if (use_ocl_now and map_x is not None) else None
        u_my = cv2.UMat(map_y) if (use_ocl_now and map_y is not None) else None

        engine_tag = f"{'OpenCL' if use_ocl_now else 'CPU'} + {enc['label']}"
        t0 = time.perf_counter()
        processed = 0
        last_report = t0

        proc: Optional[subprocess.Popen] = None
        stderr_drainer: Optional[StderrDrainer] = None
        reader_thread = threading.Thread(target=_reader_worker, daemon=True)

        try:
            with staged_output_path(output_path) as staged_out:
                cmd = [
                    ff,
                    "-y",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", stream.raw_pix_fmt,
                    "-s", f"{out_w}x{out_h}",
                    "-r", f"{fps:.6f}",
                    "-i", "-",
                ]
                fmt_low = options.output_format.lower()
                has_audio_map = options.audio_mode != "mute" and info.audio_state != "absent"
                has_sub_map = fmt_low == "mkv" and bool(info.has_subtitles)
                need_src_input = has_audio_map or has_sub_map
                if need_src_input:
                    if options.start_sec > 0:
                        cmd += ["-ss", f"{options.start_sec:.3f}"]
                    if options.end_sec > options.start_sec:
                        cmd += ["-t", f"{options.end_sec - options.start_sec:.3f}"]
                    else:
                        vid_dur = (target_frames / fps) if (target_frames > 0 and fps > 0) else (info.video_duration_sec or info.duration_sec)
                        if vid_dur > 0:
                            cmd += ["-t", f"{vid_dur:.3f}"]
                    cmd += ["-i", input_path, "-map", "0:v:0"]
                    if has_audio_map:
                        cmd += ["-map", "1:a?"]
                    if has_sub_map:
                        cmd += ["-map", "1:s?", "-c:s", "copy"]

                cmd += list(enc["args"])
                cmd += color_args
                if has_audio_map:
                    # 根据源/目标容器安全选择音频参数且不加 -shortest，避免短音轨截断尾部或跨容器 copy 崩溃
                    cmd += select_container_audio_args(input_path, options.output_format, options.audio_mode, options.audio_bitrate)
                else:
                    cmd += ["-an"]

                if options.output_format.lower() in ("mp4", "mov"):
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
                reader_thread.start()

                assert proc.stdin is not None
                expected_dtype = np.uint16 if stream.is_16bit else np.uint8
                while True:
                    if cancel_event and cancel_event.is_set():
                        stop_reader.set()
                        raise InterruptedError("任务已取消")

                    got, frame = get_with_abort(frame_q, _is_aborted)
                    if not got or frame is None:
                        break

                    if map_x is not None and map_y is not None:
                        if use_ocl_now and u_mx is not None and u_my is not None:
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

                    if enhance_mode != "none" and not stream.is_16bit:
                        out_frame = enhance_board_image(out_frame, enhance_mode)

                    if resize_after is not None:
                        out_frame = cv2.resize(out_frame, resize_after, interpolation=cv2.INTER_AREA)

                    if out_frame.shape[1] != out_w or out_frame.shape[0] != out_h:
                        out_frame = out_frame[:out_h, :out_w]
                    if out_frame.dtype != expected_dtype:
                        out_frame = out_frame.astype(expected_dtype)

                    try:
                        proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))
                    except (BrokenPipeError, OSError):
                        stop_reader.set()
                        break

                    processed += 1
                    now = time.perf_counter()
                    if progress_cb and (now - last_report >= 0.25):
                        last_report = now
                        speed_fps = processed / max(0.01, now - t0)
                        pct = min(99.0, (processed / target_frames) * 100.0) if target_frames > 0 else 50.0
                        progress_cb(pct, f"{engine_tag} · {speed_fps:.1f} fps")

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
                    raise RuntimeError(f"视频编码管道异常 (code={rc}): {stderr_msg[-400:]}")
                if processed <= 0:
                    raise RuntimeError("视频视觉管线未编码任何有效帧")

            elapsed = max(0.01, time.perf_counter() - t0)
            avg_fps = processed / elapsed
            if progress_cb:
                progress_cb(100.0, f"完成 ({elapsed:.1f}s · 平均 {avg_fps:.1f} fps · {engine_tag})")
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
            if reader_thread.is_alive():
                reader_thread.join(timeout=5.0)
            terminate_process_safely(proc)
            if stderr_drainer is not None:
                stderr_drainer.join(timeout=1.0)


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
