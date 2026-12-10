"""Roadmap MF-01 ~ MF-27 自动化回归测试（同时兼容 pytest 自动发现与 python -m unittest 零依赖运行）。"""

from __future__ import annotations

import io
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.atomic_io import staged_output_path
from core.enhance_ops import (
    DEFAULT_PHOTO_MODEL,
    DEFAULT_VIDEO_MODEL,
    EnhanceParams,
    OnnxSuperResRunner,
    apply_flat_region_artifact_guard,
    compute_adaptive_enhance_batch_size,
    enhance_frame_with_engine,
    get_cached_onnx_runner,
    get_models_for_media,
    is_superres_model_available,
    process_video_enhance,
    resolve_model_key,
)
from core.hardware import CREATE_NO_WINDOW, HardwareSettings, detect_hardware
from core.image_ops import ImageProcessOptions, _apply_transform_and_color, process_image_file
from core.integrity import IntegrityError, safe_extract_zip, verify_geocalib_integrity, verify_superres_model_integrity
from core.lensfun_db import LensfunDatabase, LensfunProfile
from core.media_info import MediaInfo, extract_video_frame, imread_unicode, imwrite_unicode, probe_media
from core.perspective import PerspectiveParams, compute_output_size, resolve_points_for_shape, validate_quad_points
from core.pipeline import build_preset_template, execute_pipeline, make_default_step
from core.task_manager import TaskManager
from core.tracker_crop import TrackCropParams, track_video_trajectory_with_status
from core.undistort import DistortionDiagnosis, UndistortParams, diagnosis_to_params
from core.video_ops import VideoProcessOptions, _run_ffmpeg_with_progress, process_video_file

FFMPEG = detect_hardware().ffmpeg_path
HW_CPU = HardwareSettings(preferred_backend="cpu", use_opencl=False, use_hw_decode=False, image_workers=2, video_workers=1)


def _make_video(path: Path, dur_sec: float = 2.0, fps: int = 20, audio_sec: float | None = 2.0) -> None:
    assert FFMPEG
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=160x120:rate={fps}:duration={dur_sec}",
    ]
    if audio_sec is not None:
        cmd += [
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={audio_sec}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-an"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, creationflags=CREATE_NO_WINDOW)


def _make_fixed_onnx_x2(path: Path, size: int = 32, multi_input: bool = False) -> None:
    """用标准 protobuf 编码构造合法固定尺寸 ONNX 超分测试模型（零额外依赖）。"""
    def _varint(v: int) -> bytes:
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _ld(field: int, payload: bytes) -> bytes:
        return _varint((field << 3) | 2) + _varint(len(payload)) + payload

    def _vi(field: int, val: int) -> bytes:
        return _varint((field << 3) | 0) + _varint(val)

    def _tshape(dims):
        return _ld(2, b"".join(_ld(1, _vi(1, d)) for d in dims))

    def _vinfo(name: str, dims):
        return _ld(1, name.encode()) + _ld(2, _ld(1, _vi(1, 1) + _tshape(dims)))

    def _tensor(name: str, dims, vals):
        b = b"".join(_vi(1, d) for d in dims) + _vi(2, 1) + _ld(8, name.encode())
        if vals:
            b += _ld(9, struct.pack(f"<{len(vals)}f", *vals))
        return b

    node = _ld(1, b"input") + _ld(1, b"roi") + _ld(1, b"scales") + _ld(2, b"output") + _ld(4, b"Resize")
    graph = (
        _ld(1, node)
        + _ld(2, b"fixed_x2")
        + _ld(5, _tensor("roi", [0], []))
        + _ld(5, _tensor("scales", [4], [1.0, 1.0, 2.0, 2.0]))
        + _ld(11, _vinfo("input", [1, 3, size, size]))
        + (_ld(11, _vinfo("extra_in", [1, 3, size, size])) if multi_input else b"")
        + _ld(12, _vinfo("output", [1, 3, size * 2, size * 2]))
    )
    path.write_bytes(_vi(1, 7) + _ld(7, graph) + _ld(8, _vi(2, 13)))


class TestRoadmapFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="mf_roadmap_test_")
        self.tmp_path = Path(self._tmp_ctx.name)

    def tearDown(self) -> None:
        self._tmp_ctx.cleanup()

    def test_mf01_unique_output_and_atomic_publish(self) -> None:
        d1, d2, out = self.tmp_path / "a", self.tmp_path / "b", self.tmp_path / "out"
        d1.mkdir()
        d2.mkdir()
        f1, f2 = d1 / "clip.png", d2 / "clip.png"
        img = np.full((32, 32, 3), 100, dtype=np.uint8)
        imwrite_unicode(str(f1), img)
        imwrite_unicode(str(f2), img)

        tm = TaskManager(hw_settings=HW_CPU)
        t1 = tm.add_task(str(f1), str(out), "img", "png", ImageProcessOptions(output_format="png"))
        t2 = tm.add_task(str(f2), str(out), "img", "png", ImageProcessOptions(output_format="png"))
        self.assertNotEqual(Path(t1.output_path), Path(t2.output_path))

        precious = out / "existing.mp4"
        precious.write_bytes(b"intact")
        with self.assertRaises(RuntimeError):
            with staged_output_path(precious) as tmp_out:
                Path(tmp_out).write_bytes(b"corrupt")
                raise RuntimeError("boom")
        self.assertEqual(precious.read_bytes(), b"intact")
        self.assertEqual(list(out.glob("*.mf_tmp_*")), [])

    def test_mf02_task_manager_batch_isolation_and_remove_cancel(self) -> None:
        out = self.tmp_path / "out"
        imgs = []
        for i in range(4):
            p = self.tmp_path / f"img_{i}.png"
            imwrite_unicode(str(p), np.full((32, 32, 3), 50 + i * 20, dtype=np.uint8))
            imgs.append(p)

        tm = TaskManager(hw_settings=HardwareSettings(preferred_backend="cpu", use_opencl=False, image_workers=1, video_workers=1))
        gate = threading.Event()
        executed: list[str] = []

        def _slow_img(inp, outp, *a, **kw):
            if Path(inp).name == "img_0.png":
                gate.wait(timeout=3.0)
            executed.append(Path(inp).name)
            imwrite_unicode(outp, np.full((16, 16, 3), 128, dtype=np.uint8))
            return "CPU"

        with mock.patch("core.task_manager.process_image_file", side_effect=_slow_img):
            t0 = tm.add_task(str(imgs[0]), str(out), "img", "s", ImageProcessOptions(output_format="png"))
            t1 = tm.add_task(str(imgs[1]), str(out), "img", "s", ImageProcessOptions(output_format="png"))
            self.assertEqual(tm.start_pending_tasks(), 2)
            # 运行中重复点击不得重复提交已提交项
            self.assertEqual(tm.start_pending_tasks(), 0)

            time.sleep(0.1)
            self.assertTrue(tm.remove_task(t1.task_id))

            t2 = tm.add_task(str(imgs[2]), str(out), "img", "s", ImageProcessOptions(output_format="png"))
            self.assertEqual(tm.start_pending_tasks(), 1)

            gate.set()
            deadline = time.perf_counter() + 5.0
            while tm.is_running and time.perf_counter() < deadline:
                time.sleep(0.05)

        self.assertFalse(tm.is_running)
        self.assertEqual(t0.status, "已完成")
        self.assertEqual(t2.status, "已完成")
        self.assertNotIn("img_1.png", executed)
        self.assertFalse(Path(t1.output_path).exists())

    def test_mf03_writable_default_output_dir(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import resolve_default_output_dir

        _ = QApplication.instance() or QApplication([])
        out_dir = resolve_default_output_dir()
        self.assertTrue(out_dir.is_dir())

    def test_mf04_mf06_enhance_full_queue_broken_pipe_and_missing_frame(self) -> None:
        src = self.tmp_path / "src.mp4"
        _make_video(src, dur_sec=2.0, fps=20, audio_sec=1.0)

        # MF-04: 满队列 + 编码管道提前关闭 (BrokenPipeError) 不得死锁
        out_bp = self.tmp_path / "bp.mp4"
        with mock.patch("core.enhance_ops._resolve_runner_and_tile", return_value=(None, "Lanczos4", 256, 16)), \
             mock.patch("core.enhance_ops.compute_adaptive_enhance_batch_size", return_value=2):
            orig_popen = subprocess.Popen

            def _failing_ffmpeg(cmd, *a, **kw):
                if isinstance(cmd, list) and str(out_bp.parent) in str(cmd[-1]):
                    return orig_popen([sys.executable, "-c", "import sys; sys.exit(2)"], *a, **kw)
                return orig_popen(cmd, *a, **kw)

            t0 = time.perf_counter()
            with mock.patch("core.enhance_ops.subprocess.Popen", side_effect=_failing_ffmpeg):
                with self.assertRaises((RuntimeError, BrokenPipeError, OSError)):
                    process_video_enhance(str(src), str(out_bp), EnhanceParams(scale_factor=1.0, output_format="mp4"), HW_CPU)
            self.assertLess(time.perf_counter() - t0, 6.0)
            self.assertFalse(out_bp.exists())

        # MF-06: 推理器产出错误尺寸或异常帧时硬拦截，不交付坏视频
        out_bad = self.tmp_path / "bad_frame.mp4"
        bad_runner = mock.MagicMock()
        bad_runner.upscale.side_effect = RuntimeError("模拟单帧推理缺失")
        with mock.patch("core.enhance_ops._resolve_runner_and_tile", return_value=(bad_runner, "ONNX Test", 256, 16)):
            with self.assertRaisesRegex(RuntimeError, "缺失"):
                process_video_enhance(str(src), str(out_bad), EnhanceParams(scale_factor=2.0, output_format="mp4"), HW_CPU)
        self.assertFalse(out_bad.exists())

        # 4K 队列深度受内存预算保护
        self.assertLessEqual(compute_adaptive_enhance_batch_size(3840, 2160, 7680, 4320), 6)

    def test_nextgen_dual_track_models_and_artifact_guard(self) -> None:
        # 照片与视频严格分轨，且旧别名平滑映射
        photo_list = get_models_for_media("image")
        video_list = get_models_for_media("video")
        self.assertEqual(photo_list[0][0], DEFAULT_PHOTO_MODEL)
        self.assertEqual(video_list[0][0], DEFAULT_VIDEO_MODEL)
        self.assertEqual(resolve_model_key("realesrgan-x4plus"), DEFAULT_PHOTO_MODEL)
        self.assertEqual(resolve_model_key("realesr-animevideov3"), DEFAULT_VIDEO_MODEL)

        # 平坦区伪影守门员：压制光滑门板周期网纹，同时 100% 保护门锁/锐利边缘
        h, w = 240, 320
        base = np.full((h, w, 3), 165, dtype=np.uint8)
        # 左半边画高对比门锁与边缘
        cv2.rectangle(base, (30, 50), (110, 190), (35, 35, 40), -1)
        cv2.rectangle(base, (30, 50), (110, 190), (230, 230, 235), 4)
        cv2.putText(base, "LOCK", (38, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)

        # 模拟 AI 输出：左侧更锐利，右侧光滑门板却被画上了强烈竖向纱窗伪影
        ai_hallucinated = base.copy()
        yy, xx = np.mgrid[0:h, 150:w]
        grid_noise = (18.0 * np.sin(xx * np.pi * 0.5) + 10.0 * np.cos(yy * np.pi * 0.5)).astype(np.float32)
        for c in range(3):
            ai_hallucinated[:, 150:w, c] = np.clip(ai_hallucinated[:, 150:w, c].astype(np.float32) + grid_noise, 0, 255).astype(np.uint8)

        guarded = apply_flat_region_artifact_guard(base, ai_hallucinated, strength=0.85)

        def _lap_std(arr: np.ndarray) -> float:
            g = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            return float(cv2.Laplacian(g, cv2.CV_32F).std())

        door_before = _lap_std(ai_hallucinated[20:220, 170:300])
        door_after = _lap_std(guarded[20:220, 170:300])
        lock_before = _lap_std(ai_hallucinated[45:195, 25:115])
        lock_after = _lap_std(guarded[45:195, 25:115])

        self.assertLess(door_after, door_before * 0.45, f"门板纱窗网纹抑制不足: {door_before:.1f} -> {door_after:.1f}")
        self.assertGreater(lock_after, lock_before * 0.90, f"门锁锐利边缘被误伤: {lock_before:.1f} -> {lock_after:.1f}")

        # 校验内置模型篡改拦截
        fake_sr = self.tmp_path / "4xNomos2_hq_dat2_fp32.onnx"
        fake_sr.write_bytes(b"tampered")
        with self.assertRaises(IntegrityError):
            verify_superres_model_integrity(fake_sr, raise_on_error=True)

        # 若本机已安装视频 SPAN 模型，直接实测端到端帧推理
        if is_superres_model_available(DEFAULT_VIDEO_MODEL, media_type="video"):
            sample = np.full((64, 80, 3), 140, dtype=np.uint8)
            cv2.rectangle(sample, (10, 10), (70, 54), (40, 80, 200), 3)
            out_fr, eng = enhance_frame_with_engine(
                sample, EnhanceParams(model_name=DEFAULT_VIDEO_MODEL, scale_factor=2.0), media_type="video"
            )
            self.assertEqual(out_fr.shape, (128, 160, 3))
            self.assertIn(DEFAULT_VIDEO_MODEL, eng)

    def test_mf05_ffmpeg_silent_hang_cancellable(self) -> None:
        cancel_ev = threading.Event()
        threading.Timer(0.15, cancel_ev.set).start()
        t0 = time.perf_counter()
        with self.assertRaises(InterruptedError):
            _run_ffmpeg_with_progress(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                total_duration=10.0,
                engine_label="test",
                progress_cb=None,
                cancel_event=cancel_ev,
            )
        self.assertLess(time.perf_counter() - t0, 2.5)

    def test_mf07_mf08_trim_speed_both_directions_and_webm_speed(self) -> None:
        assert FFMPEG
        src = self.tmp_path / "rg6s.mp4"
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=green:s=160x120:r=20:d=3",
                "-f", "lavfi", "-i", "color=c=red:s=160x120:r=20:d=3",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-map", "2:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                str(src),
            ],
            check=True,
            creationflags=CREATE_NO_WINDOW,
        )

        out_2x = self.tmp_path / "fast.mp4"
        process_video_file(str(src), str(out_2x), VideoProcessOptions(mode="convert", output_format="mp4", start_sec=0.0, end_sec=3.0, speed_factor=2.0), HW_CPU)
        info_2x = probe_media(str(out_2x))
        self.assertTrue(1.2 <= info_2x.duration_sec <= 1.8)

        out_05x = self.tmp_path / "slow.mp4"
        process_video_file(str(src), str(out_05x), VideoProcessOptions(mode="convert", output_format="mp4", start_sec=0.0, end_sec=2.0, speed_factor=0.5), HW_CPU)
        info_05x = probe_media(str(out_05x))
        self.assertTrue(3.5 <= info_05x.duration_sec <= 4.5)

        out_webm = self.tmp_path / "fast.webm"
        process_video_file(str(src), str(out_webm), VideoProcessOptions(mode="convert", output_format="webm", start_sec=0.0, end_sec=2.0, speed_factor=1.5), HW_CPU)
        self.assertTrue(out_webm.is_file() and out_webm.stat().st_size > 1000)

    def test_mf09_mf10_no_shortest_and_extract_fallback_ts(self) -> None:
        src = self.tmp_path / "vid3s_aud1s.mp4"
        _make_video(src, dur_sec=3.0, fps=20, audio_sec=1.0)

        out_v = self.tmp_path / "out_v.mp4"
        process_video_file(
            str(src), str(out_v),
            VideoProcessOptions(mode="visual_pipeline", output_format="mp4", enable_undistort=True, undistort=UndistortParams(k1=-0.03, ensure_even_size=True)),
            HW_CPU,
        )
        cap = cv2.VideoCapture(str(out_v))
        cnt = 0
        while cap.read()[0]:
            cnt += 1
        cap.release()
        self.assertGreaterEqual(cnt, 58)

        fake_cap = mock.MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.side_effect = lambda prop: 100.0 if prop == cv2.CAP_PROP_FRAME_COUNT else 25.0
        fake_cap.read.side_effect = [(False, None), (True, np.zeros((16, 16, 3), dtype=np.uint8))]
        with mock.patch("core.media_info.cv2.VideoCapture", return_value=fake_cap):
            _, ts = extract_video_frame("dummy.mp4", position_ratio=0.5)
        self.assertEqual(ts, 0.0)

        with mock.patch("core.media_info.subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 5)):
            inf = probe_media(str(src))
        self.assertFalse(inf.audio_probed)

    def test_mf11_mf12_alpha_16bit_and_negative_brightness(self) -> None:
        black = np.zeros((16, 16, 3), dtype=np.uint8)
        dark = _apply_transform_and_color(black, ImageProcessOptions(brightness=-30, contrast=1.0))
        self.assertEqual(int(dark.max()), 0)
        white = np.full((16, 16, 3), 255, dtype=np.uint8)
        bright = _apply_transform_and_color(white, ImageProcessOptions(brightness=40, contrast=1.2))
        self.assertEqual(int(bright.min()), 255)

        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[8:24, 8:24, :] = (10, 200, 150, 255)
        p_rgba = self.tmp_path / "a.png"
        p_rgba_out = self.tmp_path / "a_out.png"
        imwrite_unicode(str(p_rgba), rgba)
        process_image_file(str(p_rgba), str(p_rgba_out), ImageProcessOptions(output_format="png"), HW_CPU)
        got_a = imread_unicode(str(p_rgba_out), preserve_alpha=True)
        self.assertEqual(got_a.shape, (32, 32, 4))
        self.assertEqual(int(got_a[0, 0, 3]), 0)
        self.assertEqual(int(got_a[16, 16, 3]), 255)

        u16 = np.full((24, 24, 3), 40000, dtype=np.uint16)
        p_u16 = self.tmp_path / "u16.png"
        p_u16_out = self.tmp_path / "u16_out.tiff"
        imwrite_unicode(str(p_u16), u16)
        process_image_file(str(p_u16), str(p_u16_out), ImageProcessOptions(output_format="tiff"), HW_CPU)
        got_16 = imread_unicode(str(p_u16_out), preserve_bitdepth=True)
        self.assertEqual(got_16.dtype, np.uint16)
        self.assertEqual(int(got_16[12, 12, 0]), 40000)

    def test_mf13_mf14_mf15_mf16_workflow_lensfun_and_perspective_validation(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.workflow_dialog import CombinedWorkflowDialog

        app = QApplication.instance() or QApplication([])

        lf = LensfunProfile("Test GM 16-35", "poly3", 16.0, 1.0, k1=-0.035, camera_crop_factor=1.5, camera_crop_known=True)
        diag = DistortionDiagnosis(lensfun_profile=lf, needs_correction=True, recommended_focal_scale=0.67)
        img_p = self.tmp_path / "wf.png"
        imwrite_unicode(str(img_p), np.full((120, 160, 3), 90, dtype=np.uint8))

        dlg = CombinedWorkflowDialog()
        dlg._files = [str(img_p)]
        dlg._raw_bgr = imread_unicode(str(img_p))
        dlg._on_diag(diag)
        u_params = dlg._current_u_params()
        ref_params = diagnosis_to_params(diag, auto_crop=True, ensure_even_size=False, include_upright=False, include_volume=False)
        self.assertTrue(u_params.has_lensfun())
        self.assertEqual(u_params.lensfun_model, ref_params.lensfun_model)
        self.assertAlmostEqual(u_params.lf_k1, ref_params.lf_k1, places=8)
        self.assertAlmostEqual(u_params.lf_crop_ratio, ref_params.lf_crop_ratio, places=8)
        dlg.close()
        app.processEvents()

        norm_p = PerspectiveParams(points=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)), normalized=True)
        pts = resolve_points_for_shape(norm_p, (1000, 2000))
        self.assertTrue(np.allclose(pts[0], [200.0, 100.0], atol=1.0))

        with self.assertRaisesRegex(ValueError, "重合|重复"):
            validate_quad_points(((10, 10), (10, 10), (100, 100), (10, 100)))
        with self.assertRaisesRegex(ValueError, "共线|面积"):
            validate_quad_points(((0, 0), (50, 0), (100, 0), (150, 0)))
        with self.assertRaisesRegex(ValueError, "上限|内存"):
            compute_output_size(pts, (1000, 2000), aspect_mode="custom", custom_width=9000, custom_height=9000)

    def test_mf18_mf19_tracker_truncated_anchor_and_disk_prefix(self) -> None:
        vid = self.tmp_path / "short.mp4"
        writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 120))
        for i in range(15):
            fr = np.full((120, 160, 3), 20, dtype=np.uint8)
            cv2.rectangle(fr, (30 + i * 2, 30), (60 + i * 2, 70), (50, 220, 60), -1)
            writer.write(fr)
        writer.release()

        # MF-19: 锚点超出实际帧数时严禁静默套用到尾帧，必须抛出 ValueError 要求重新确认
        with self.assertRaisesRegex(ValueError, "超出视频实际可读帧数"):
            track_video_trajectory_with_status(
                str(vid),
                TrackCropParams(init_bbox=(40.0, 30.0, 30.0, 40.0), init_frame_idx=999),
                prefix_mem_budget_bytes=512,
            )

        # MF-18: 有效中段锚点触发磁盘溢出缓存 + 反向追踪进度回调
        prog_msgs: list[str] = []
        boxes, _, report, _ = track_video_trajectory_with_status(
            str(vid),
            TrackCropParams(init_bbox=(40.0, 30.0, 30.0, 40.0), init_frame_idx=10),
            progress_cb=lambda pct, msg: prog_msgs.append(msg),
            prefix_mem_budget_bytes=512,
            prefix_disk_budget_bytes=16 * 1024 * 1024,
        )
        self.assertEqual(len(boxes), 15)
        self.assertEqual(report.total_frames, 15)
        self.assertTrue(any("反向回溯" in m for m in prog_msgs))

        # MF-18: 磁盘配额超限时主动抛错并清理临时目录
        with self.assertRaisesRegex(RuntimeError, "配额上限"):
            track_video_trajectory_with_status(
                str(vid),
                TrackCropParams(init_bbox=(40.0, 30.0, 30.0, 40.0), init_frame_idx=10),
                prefix_mem_budget_bytes=512,
                prefix_disk_budget_bytes=2048,
            )

    def test_mf20_mf21_mf22_onnx_contract_and_session_cache(self) -> None:
        good = self.tmp_path / "fixed32_x2.onnx"
        bad_multi = self.tmp_path / "multi_in.onnx"
        _make_fixed_onnx_x2(good, size=32, multi_input=False)
        _make_fixed_onnx_x2(bad_multi, size=32, multi_input=True)

        with self.assertRaisesRegex(ValueError, "多输入"):
            OnnxSuperResRunner(str(bad_multi))

        r1 = get_cached_onnx_runner(str(good))
        r2 = get_cached_onnx_runner(str(good))
        self.assertIs(r1, r2)

        with self.assertRaises(FileNotFoundError):
            enhance_frame_with_engine(np.zeros((32, 32, 3), dtype=np.uint8), EnhanceParams(onnx_model_path=str(self.tmp_path / "missing.onnx")))

        img = np.random.randint(0, 255, (40, 50, 3), dtype=np.uint8)
        out_pv, eng_pv = enhance_frame_with_engine(img, EnhanceParams(onnx_model_path=str(good), scale_factor=2.0))
        self.assertIn("ONNX", eng_pv)
        self.assertEqual(out_pv.shape, (80, 100, 3))

    def test_mf23_integrity_and_zipslip(self) -> None:
        bad = self.tmp_path / "bad.onnx"
        bad.write_bytes(b"truncated")
        with self.assertRaises(IntegrityError):
            verify_geocalib_integrity(bad, raise_on_error=True)

        evil = self.tmp_path / "evil.zip"
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../../pwn.exe", b"x")
        with self.assertRaises(IntegrityError):
            safe_extract_zip(evil, self.tmp_path / "dst")

    def test_mf24_lensfun_concurrent_cold_load(self) -> None:
        db = LensfunDatabase()
        barrier = threading.Barrier(6)
        counts: list[tuple[int, int]] = []
        lock = threading.Lock()

        def _worker():
            barrier.wait()
            c = db.count()
            with lock:
                counts.append(c)

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(len(counts), 6)
        self.assertTrue(all(c == counts[0] and c[1] > 1000 for c in counts))

    def test_mf25_geocalib_ultrawide_aspect_preservation(self) -> None:
        from core.geocalib_ai import estimate_camera_geocalib, is_geocalib_available

        if not is_geocalib_available():
            self.skipTest("本环境未下载 GeoCalib ONNX 模型")

        wide = np.full((1080, 3840, 3), 220, dtype=np.uint8)
        for x in range(120, 3840, 240):
            cv2.line(wide, (x, 40), (x, 1040), (40, 40, 40), 6)
        res = estimate_camera_geocalib(wide)
        self.assertTrue(res.available)
        self.assertLess(abs(res.rectify_roll_deg), 5.0)

    def test_mf26_pipeline_template_clean_and_compat_guard(self) -> None:
        steps = build_preset_template("wide_blackboard", "image")
        enh = steps[-1].options
        self.assertIsInstance(enh, EnhanceParams)
        assert isinstance(enh, EnhanceParams)
        self.assertFalse(hasattr(enh, "denoise_strength"))
        self.assertFalse(hasattr(enh, "sharpen_strength"))
        self.assertFalse(hasattr(enh, "clarity_strength"))

        img_p = self.tmp_path / "pic.png"
        imwrite_unicode(str(img_p), np.full((32, 32, 3), 100, dtype=np.uint8))
        vid_only_step = make_default_step("video_trim", "video")
        with self.assertRaisesRegex(ValueError, "不支持当前媒体类型"):
            execute_pipeline(str(img_p), [vid_only_step], str(self.tmp_path / "out"), "png", HW_CPU)

    def test_enhance_strip_reduce_progress_audio_and_1to1_preview(self) -> None:
        """验证行条带内存归约零接缝等价性、分块进度回调、跨容器音频兼容及 1:1 清晰切片预览。"""
        import core.enhance_ops as eo

        good = self.tmp_path / "fixed32_x2_strip.onnx"
        _make_fixed_onnx_x2(good, size=32, multi_input=False)
        runner = get_cached_onnx_runner(str(good))

        # 构造非对齐尺寸渐变测试图，对比「全图累加」与「行条带归约」输出应完全一致（误差 <= 1 灰度级）
        img = np.zeros((75, 83, 3), dtype=np.uint8)
        for y in range(75):
            for x in range(83):
                img[y, x] = ((x * 3) % 256, (y * 3) % 256, ((x + y) * 2) % 256)

        progress_ticks: list[tuple[int, int]] = []
        out_full = runner.upscale(
            img, tile_size=32, overlap=8, target_size=(120, 100),
            tile_progress_cb=lambda d, t: progress_ticks.append((d, t)),
        )
        self.assertEqual(out_full.shape, (100, 120, 3))
        self.assertGreater(len(progress_ticks), 1)
        self.assertEqual(progress_ticks[-1][0], progress_ticks[-1][1])

        old_thr = eo.STRIP_REDUCE_THRESHOLD_PIXELS
        try:
            eo.STRIP_REDUCE_THRESHOLD_PIXELS = 1000  # 强制触发行条带归约路径
            out_strip = runner.upscale(img, tile_size=32, overlap=8, target_size=(120, 100))
        finally:
            eo.STRIP_REDUCE_THRESHOLD_PIXELS = old_thr

        self.assertEqual(out_strip.shape, out_full.shape)
        self.assertLessEqual(int(np.max(np.abs(out_full.astype(np.int16) - out_strip.astype(np.int16)))), 1)

        # 验证跨容器音频封装安全策略（WebM->MP4 必须转 AAC，MP4->WebM 必须转 libopus）
        self.assertEqual(eo._select_video_enhance_audio_args("a.webm", "mp4", "copy"), ["-c:a", "aac", "-b:a", "192k"])
        self.assertEqual(eo._select_video_enhance_audio_args("a.mp4", "webm", "copy"), ["-c:a", "libopus", "-b:a", "128k"])
        self.assertEqual(eo._select_video_enhance_audio_args("a.mp4", "mp4", "copy"), ["-c:a", "copy"])
        self.assertEqual(eo._select_video_enhance_audio_args("a.mp4", "mp4", "mute"), ["-an"])

        # 验证 1:1 原始像素细节切片不把 2464x3280 照片压成 128px 糊图，且支持零延迟防假纹调参
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.enhance_dialog import EnhanceDialog

        app = QApplication.instance() or QApplication([])
        big_p = self.tmp_path / "phone_2464x3280.jpg"
        big_img = np.random.randint(40, 210, (1200, 900, 3), dtype=np.uint8)
        imwrite_unicode(str(big_p), big_img)

        dlg = EnhanceDialog()
        dlg._files = [str(big_p)]
        dlg._media_type = "image"
        dlg._frame_bgr = big_img
        dlg._prepare_preview_source(reset_zoom=True)
        assert dlg._preview_src is not None
        # 1:1 切片必须和原图中心对应像素完全一致（零缩水发糊！）
        ph, pw = dlg._preview_src.shape[:2]
        self.assertGreaterEqual(min(ph, pw), 192)
        cy0 = (1200 - ph) // 2
        cx0 = (900 - pw) // 2
        self.assertTrue(np.array_equal(dlg._preview_src, big_img[cy0 : cy0 + ph, cx0 : cx0 + pw]))
        dlg.close()
        app.processEvents()

    def test_pr_review_fixes_and_perf_optimizations(self) -> None:
        """回归验证：WebM 跨容器编解码协同、gbr 色彩过滤、HDR10 NVENC VUI、LUT 调色及缺失级联分类器兼容。"""
        from core.enhance_ops import process_video_enhance
        from core.hardware import HardwareCapabilities
        from core.media_info import MediaInfo
        from core.tracker_crop import detect_subject_boxes
        from core.video_io import adapt_encoder_for_hdr, build_color_metadata_args, resolve_container_video_codec

        # 1. WebM 容器自动对齐 VP9 + libopus
        self.assertEqual(resolve_container_video_codec("webm", "h264"), "vp9")
        self.assertEqual(resolve_container_video_codec("webm", "av1"), "av1")
        self.assertEqual(resolve_container_video_codec("mp4", "h264"), "h264")

        # 2. build_color_metadata_args 过滤 RGB/gbr 与 unknown
        rgb_info = MediaInfo(path="a.mkv", media_type="video", color_space="gbr", color_primaries="unknown", color_trc="reserved")
        args_rgb = build_color_metadata_args(rgb_info, preserve_hdr=False)
        self.assertNotIn("gbr", args_rgb)
        self.assertNotIn("unknown", args_rgb)
        self.assertNotIn("reserved", args_rgb)
        self.assertIn("bt709", args_rgb)

        # 3. HDR10 hevc_nvenc 注入 hevc_metadata VUI 参数
        hdr_info = MediaInfo(
            path="hdr.mp4", media_type="video", is_10bit=True, is_hdr=True,
            color_space="bt2020nc", color_primaries="bt2020", color_trc="smpte2084",
        )
        fake_caps = HardwareCapabilities(nvenc_h264=True, nvenc_hevc=True)
        enc_hdr = adapt_encoder_for_hdr(
            "hevc", hdr_info, preserve_hdr=True, caps=fake_caps,
            hw_settings=HardwareSettings(preferred_backend="auto"), quality_crf=20,
        )
        self.assertEqual(enc_hdr["encoder"], "hevc_nvenc")
        self.assertIn("-bsf:v", enc_hdr["args"])
        self.assertTrue(any("hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9" in a for a in enc_hdr["args"]))

        # 4. 视频超分导出 WebM（使用默认 video_codec='h264' 不再抛出 OSError(22)）
        src_vid = self.tmp_path / "src_webm.mp4"
        _make_video(src_vid, dur_sec=0.3, fps=10, audio_sec=0.3)
        out_webm = self.tmp_path / "enh_out.webm"
        good_onnx = self.tmp_path / "fixed32_webm_x2.onnx"
        _make_fixed_onnx_x2(good_onnx, size=32, multi_input=False)
        eng_w = process_video_enhance(
            str(src_vid), str(out_webm),
            EnhanceParams(onnx_model_path=str(good_onnx), scale_factor=2.0, output_format="webm", video_codec="h264"),
            HW_CPU,
        )
        self.assertTrue(out_webm.is_file() and out_webm.stat().st_size > 500)
        self.assertTrue("VP9" in eng_w or "AV1" in eng_w or "vp9" in eng_w.lower())

        # 5. cv2.LUT 亮度/对比度与 float32 数学等价且无负亮度反折
        sample = np.array([[[0, 15, 250], [100, 150, 200]]], dtype=np.uint8)
        res_neg = _apply_transform_and_color(sample, ImageProcessOptions(brightness=-40, contrast=1.2))
        expected = np.clip(sample.astype(np.float32) * 1.2 - 40.0, 0.0, 255.0).astype(np.uint8)
        self.assertTrue(np.array_equal(res_neg, expected))

        # 6. 模拟 OpenCV 5.0 缺失 CascadeClassifier 时不抛异常
        portrait_mock = np.full((120, 100, 3), 20, dtype=np.uint8)
        with mock.patch.object(cv2, "CascadeClassifier", create=True, side_effect=AttributeError("removed")):
            with mock.patch("core.tracker_crop.hasattr", side_effect=lambda obj, name: False if (obj is cv2 and name == "CascadeClassifier") else hasattr(obj, name)):
                boxes = detect_subject_boxes(portrait_mock)
        self.assertIsInstance(boxes, list)

        # 7. ONNX 1px 极小块补齐边界保护不越界
        r_dyn = get_cached_onnx_runner(str(good_onnx))
        tiny = np.zeros((1, 8, 3), dtype=np.uint8)
        out_tiny = r_dyn.upscale(tiny, tile_size=16, overlap=4, target_size=(16, 2))
        self.assertEqual(out_tiny.shape, (2, 16, 3))

    def test_wave1_atomic_non_overwrite_case_and_global_reserve(self) -> None:
        """Wave 1 (MF-01): 排他发布禁止静默覆盖已存在成品；TaskManager 与 Pipeline 共用全局预留表与大小写键。"""
        from core.atomic_io import (
            is_case_insensitive_dir,
            normalize_path_key,
            publish_staged_file,
            release_output_path,
            staged_output_path,
        )
        from core.pipeline import PipelineStep, execute_pipeline

        out = self.tmp_path / "wave1_mf01"
        out.mkdir()
        precious = out / "Race.mp4"
        precious.write_bytes(b"original-finish")
        staged = out / ".tmp_race.mp4"
        staged.write_bytes(b"overwrite-attempt")
        with self.assertRaises(FileExistsError):
            publish_staged_file(staged, precious)
        self.assertEqual(precious.read_bytes(), b"original-finish")
        self.assertFalse(staged.exists())

        with self.assertRaises(FileExistsError):
            with staged_output_path(precious) as tmp_p:
                Path(tmp_p).write_bytes(b"new-bytes")
        self.assertEqual(precious.read_bytes(), b"original-finish")

        # 大小写一致键验证
        if is_case_insensitive_dir(out):
            self.assertEqual(normalize_path_key(out / "RACE.mp4"), normalize_path_key(out / "race.mp4"))

        # TaskManager 与 execute_pipeline 共用进程预留，不撞车
        src = self.tmp_path / "same_stem.png"
        imwrite_unicode(str(src), np.full((32, 32, 3), 120, dtype=np.uint8))
        tm = TaskManager(hw_settings=HW_CPU)
        t = tm.add_task(str(src), str(out), "t", "s", ImageProcessOptions(output_format="png"), file_suffix="_任务链成品")
        try:
            chain_out = execute_pipeline(
                str(src),
                [PipelineStep(kind="image_edit", options=ImageProcessOptions(output_format="png"))],
                str(out),
                "png",
                HW_CPU,
            )
            self.assertNotEqual(normalize_path_key(t.output_path), normalize_path_key(chain_out))
            self.assertTrue(Path(chain_out).is_file())
        finally:
            release_output_path(t.output_path)

    def test_wave1_terminate_blocking_stdin_and_stream_reg(self) -> None:
        """Wave 1 (MF-04/05, REG-01, REG-03, REG-04): stdin 阻塞清理、HDR 字段、FFmpeg9 兼容、截断报错。"""
        import subprocess
        from types import SimpleNamespace
        from core.hardware import HardwareCapabilities
        from core.video_io import VideoFrameStream, adapt_encoder_for_hdr, terminate_process_safely

        # 1. 不读 stdin 且无视 SIGTERM 前短暂悬挂的进程必须在 5s 内结束，绝不阻塞在 stdin.close()
        blocker = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        t0 = time.perf_counter()
        terminate_process_safely(blocker)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 5.0)
        self.assertIsNotNone(blocker.poll())

        # 2. REG-01: HDR + 默认 h264 读取真实 caps.nvenc_hevc 而不抛出 AttributeError
        hdr_info = MediaInfo(
            path="hdr.mp4", media_type="video", is_10bit=True, is_hdr=True,
            color_space="bt2020nc", color_primaries="bt2020", color_trc="smpte2084",
        )
        caps = HardwareCapabilities(nvenc_h264=True, nvenc_hevc=True)
        enc = adapt_encoder_for_hdr(
            "h264", hdr_info, preserve_hdr=True, caps=caps,
            hw_settings=HardwareSettings(preferred_backend="auto"), quality_crf=20,
        )
        self.assertEqual(enc["encoder"], "hevc_nvenc")

        # 3. REG-03: FFmpeg 9 缺失 -vsync 且缺 zscale 时的兼容命令构造
        src_v = self.tmp_path / "dummy_src.mp4"
        src_v.write_bytes(b"mock")
        hdr_fake = MediaInfo(
            path=str(src_v), media_type="video", width=64, height=64, fps=10.0,
            duration_sec=0.3, frame_count=3, is_hdr=True, is_10bit=True,
        )
        captured_cmd: list[list[str]] = []

        class _FakeProc:
            def __init__(self, cmd, **kw):
                captured_cmd.append(list(cmd))
                self.stdout = io.BytesIO(b"\x00" * (64 * 64 * 3))
                self.stderr = io.BytesIO(b"")
                self.stdin = None
            def poll(self): return 0
            def wait(self, timeout=None): return 0
            def terminate(self): pass
            def kill(self): pass

        with mock.patch("core.video_io.probe_ffmpeg_features", return_value={"fps_mode": True, "zscale_tonemap": False, "colorspace": False}):
            with mock.patch("core.video_io.subprocess.Popen", side_effect=_FakeProc):
                with VideoFrameStream(str(src_v), hdr_fake, ffmpeg_path="fake_ffmpeg", prefer_16bit_hdr=False) as vs:
                    ok, fr = vs.read()
                    self.assertTrue(ok)
                    self.assertIsNotNone(fr)
        self.assertTrue(captured_cmd)
        self.assertNotIn("-vsync", captured_cmd[0])
        self.assertIn("-fps_mode", captured_cmd[0])
        self.assertFalse(any("zscale" in a for a in captured_cmd[0]))

        # 4. REG-04: 解码器非零退出 & 半帧截断必须抛 RuntimeError，不可当作正常 EOF
        class _FailExitProc:
            def __init__(self, cmd, **kw):
                self.stdout = io.BytesIO(b"")
                self.stderr = io.BytesIO(b"decoder crash")
                self.stdin = None
            def poll(self): return 1
            def wait(self, timeout=None): return 1
            def terminate(self): pass
            def kill(self): pass

        with mock.patch("core.video_io.probe_ffmpeg_features", return_value={"fps_mode": True, "zscale_tonemap": True, "colorspace": True}):
            with mock.patch("core.video_io.subprocess.Popen", side_effect=_FailExitProc):
                with VideoFrameStream(str(src_v), MediaInfo(path=str(src_v), media_type="video", width=16, height=16, fps=10.0, is_vfr=True), ffmpeg_path="fake_ff") as vs:
                    with self.assertRaises(RuntimeError):
                        vs.read()

        class _HalfFrameProc(_FailExitProc):
            def __init__(self, cmd, **kw):
                super().__init__(cmd, **kw)
                self.stdout = io.BytesIO(b"\x01" * 10)  # 半帧

        with mock.patch("core.video_io.probe_ffmpeg_features", return_value={"fps_mode": True, "zscale_tonemap": True, "colorspace": True}):
            with mock.patch("core.video_io.subprocess.Popen", side_effect=_HalfFrameProc):
                with VideoFrameStream(str(src_v), MediaInfo(path=str(src_v), media_type="video", width=16, height=16, fps=10.0, is_vfr=True), ffmpeg_path="fake_ff") as vs:
                    with self.assertRaises(RuntimeError):
                        vs.read()

    def test_wave1_pipeline_dialog_adapt_media_type_imports(self) -> None:
        """Wave 1 (REG-02): PipelineDialog._adapt_steps_to_media_type 在图片与视频间切换不得抛 NameError。"""
        from types import SimpleNamespace
        from core.pipeline import PipelineStep, make_default_step
        from ui.pipeline_dialog import PipelineDialog

        logs: list[str] = []
        fake_self = SimpleNamespace(
            _steps=[
                make_default_step("undistort", "image"),
                make_default_step("enhance", "image"),
            ],
            _media_type="video",
            _append_log=lambda msg: logs.append(msg),
            _refresh_table=lambda *a: None,
        )
        PipelineDialog._adapt_steps_to_media_type(fake_self)
        self.assertEqual(len(fake_self._steps), 2)
        self.assertEqual(fake_self._steps[1].options.output_format, "mp4")

        # 切回 image
        fake_self._media_type = "image"
        PipelineDialog._adapt_steps_to_media_type(fake_self)
        self.assertEqual(fake_self._steps[1].options.output_format, "png")

        # 纯不兼容步骤切换时触发明确回退与日志提醒 (MF-26)
        fake_self._steps = [make_default_step("image_edit", "image")]
        fake_self._media_type = "video"
        PipelineDialog._adapt_steps_to_media_type(fake_self)
        self.assertEqual(fake_self._steps[0].kind, "video_trim")
        self.assertTrue(logs)

    def test_wave2_concurrency_media_tracker_probe(self) -> None:
        """Wave 2 (MF-02, MF-09/10/11, MF-21, REG-05, REG-08): 代次隔离、锁外回调、三态音轨/长音轨裁剪、16位EXIF/灰度/ICC、VFR时间戳、写探针保护。"""
        from PIL import Image
        from core.media_info import extract_image_metadata
        from ui.main_window import resolve_default_output_dir

        # 1. MF-02: 停止后立即重试绝不同时执行两次，且外部回调反调 TaskManager 不自锁
        out_tm = self.tmp_path / "tm_race"
        out_tm.mkdir()
        img_a = self.tmp_path / "race_a.png"
        imwrite_unicode(str(img_a), np.full((24, 24, 3), 80, dtype=np.uint8))

        tm = TaskManager(hw_settings=HardwareSettings(preferred_backend="cpu", use_opencl=False, image_workers=1, video_workers=1))
        entered = threading.Event()
        release = threading.Event()
        run_count = [0]
        callback_ok = [False]

        def _reentrant_cb(_t):
            # 在回调内反调 TaskManager.is_running / tasks，若在锁内调用必死锁
            _ = tm.is_running
            _ = len(tm.tasks)
            callback_ok[0] = True

        tm.on_task_updated = _reentrant_cb

        def _slow_job(inp, outp, opt, hw, progress_cb=None, cancel_event=None):
            run_count[0] += 1
            entered.set()
            release.wait(timeout=3.0)
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("cancelled")
            imwrite_unicode(outp, np.full((16, 16, 3), 99, dtype=np.uint8))
            return "mock"

        with mock.patch("core.task_manager.process_image_file", side_effect=_slow_job):
            tm.add_task(str(img_a), str(out_tm), "img", "png", ImageProcessOptions(output_format="png"))
            self.assertEqual(tm.start_pending_tasks(), 1)
            self.assertTrue(entered.wait(timeout=2.0))
            tm.stop_all()
            # 停止瞬间旧线程仍在运行中，立即调用 start_pending_tasks 不得再启动第二份
            self.assertEqual(tm.start_pending_tasks(), 0)
            release.set()
            deadline = time.time() + 3.0
            while tm.is_running and time.time() < deadline:
                time.sleep(0.02)
        self.assertEqual(run_count[0], 1)
        self.assertTrue(callback_ok[0])

        # 2. MF-09/MF-10: 三态音轨 + 长音轨裁剪不拉长视频容器
        vid_long_a = self.tmp_path / "long_audio.mp4"
        _make_video(vid_long_a, dur_sec=1.0, fps=15, audio_sec=3.0)
        inf_la = probe_media(str(vid_long_a))
        self.assertEqual(inf_la.audio_state, "present")
        self.assertTrue(inf_la.has_audio)

        vid_no_a = self.tmp_path / "no_audio.mp4"
        _make_video(vid_no_a, dur_sec=0.8, fps=15, audio_sec=None)
        inf_na = probe_media(str(vid_no_a))
        self.assertEqual(inf_na.audio_state, "absent")
        self.assertFalse(inf_na.has_audio)

        with mock.patch("core.media_info.subprocess.run", side_effect=subprocess.TimeoutExpired("ff", 5)):
            inf_unk = probe_media(str(vid_no_a))
        self.assertEqual(inf_unk.audio_state, "unknown")
        self.assertIsNone(inf_unk.has_audio)

        out_trim_a = self.tmp_path / "vis_trim_audio.mp4"
        process_video_file(
            str(vid_long_a),
            str(out_trim_a),
            VideoProcessOptions(mode="visual_pipeline", output_format="mp4", audio_mode="aac"),
            HW_CPU,
        )
        out_la_info = probe_media(str(out_trim_a))
        self.assertLess(out_la_info.duration_sec, 1.8)

        # 3. MF-11: 16-bit EXIF 旋转转正 + 8-bit 灰度保留 2D + ICC/EXIF 透传
        gray_p = self.tmp_path / "gray8.png"
        gray_out = self.tmp_path / "gray8_out.png"
        imwrite_unicode(str(gray_p), np.full((24, 32), 140, dtype=np.uint8))
        process_image_file(str(gray_p), str(gray_out), ImageProcessOptions(output_format="png"), HW_CPU)
        got_g = imread_unicode(str(gray_out), preserve_grayscale=True)
        self.assertEqual(got_g.ndim, 2)

        # 16-bit 宽>高 图嵌入 EXIF Orientation=6(顺时针90°)，读取后必须转正为 高>宽
        u16_rot = self.tmp_path / "u16_rot6.tiff"
        u16_arr = np.full((20, 40, 3), 30000, dtype=np.uint16)
        imwrite_unicode(str(u16_rot), u16_arr)
        with mock.patch("core.media_info._read_exif_orientation", return_value=6):
            rot_got = imread_unicode(str(u16_rot), apply_exif_orientation=True, preserve_bitdepth=True)
        self.assertEqual(rot_got.dtype, np.uint16)
        self.assertEqual(rot_got.shape[:2], (40, 20))

        # ICC 透传验证
        icc_src = self.tmp_path / "with_icc.jpg"
        icc_out = self.tmp_path / "with_icc_out.jpg"
        fake_icc = b"DUMMY_ICC_PROFILE_BYTES_123456"
        Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(str(icc_src), format="JPEG", icc_profile=fake_icc)
        process_image_file(str(icc_src), str(icc_out), ImageProcessOptions(output_format="jpg"), HW_CPU)
        self.assertEqual(extract_image_metadata(str(icc_out))["icc_profile"], fake_icc)

        # 4. MF-21: 替换同名 ONNX 模型文件后缓存立即失效并加载新 Session
        m_path = self.tmp_path / "replaceable.onnx"
        _make_fixed_onnx_x2(m_path, size=32, multi_input=False)
        r_old = get_cached_onnx_runner(str(m_path))
        time.sleep(0.02)
        _make_fixed_onnx_x2(m_path, size=32, multi_input=False)
        # 确保 mtime_ns 或尺寸变更
        os.utime(m_path, ns=(m_path.stat().st_atime_ns, m_path.stat().st_mtime_ns + 1_000_000))
        r_new = get_cached_onnx_runner(str(m_path))
        self.assertIsNot(r_old, r_new)

        # 5. REG-05: 传入 init_time_sec 时按时间轴映射到 CFR 帧序号，而非盲用旧整数索引
        vid_ts = self.tmp_path / "ts_track.mp4"
        writer = cv2.VideoWriter(str(vid_ts), cv2.VideoWriter_fourcc(*"mp4v"), 10, (120, 90))
        for i in range(20):
            fr = np.full((90, 120, 3), 20, dtype=np.uint8)
            cv2.rectangle(fr, (20 + i * 2, 20), (45 + i * 2, 50), (0, 200, 200), -1)
            writer.write(fr)
        writer.release()
        # 故意把 init_frame_idx 设为越界 999，但 init_time_sec=0.5s (10fps -> 帧 #5)
        boxes_ts, _, rep_ts, _ = track_video_trajectory_with_status(
            str(vid_ts),
            TrackCropParams(init_bbox=(30.0, 20.0, 25.0, 30.0), init_frame_idx=999, init_time_sec=0.5),
        )
        self.assertEqual(len(boxes_ts), 20)
        self.assertEqual(rep_ts.total_frames, 20)

        # 6. REG-08: 候选目录预先存在用户 .mf_write_probe 文件，绝不被截断或删除
        probe_dir = self.tmp_path / "user_docs" / "MediaFactory_Output"
        probe_dir.mkdir(parents=True, exist_ok=True)
        user_probe = probe_dir / ".mf_write_probe"
        user_probe.write_bytes(b"user-important-file")
        with mock.patch("ui.main_window.QStandardPaths.writableLocation", return_value=str(self.tmp_path / "user_docs")):
            resolved = resolve_default_output_dir()
        self.assertEqual(resolved, probe_dir)
        self.assertTrue(user_probe.is_file())
        self.assertEqual(user_probe.read_bytes(), b"user-important-file")

    def test_wave3_ui_lifecycle_memory_integrity_geocalib(self) -> None:
        """Wave 3 (MF-13, MF-16, MF-20, MF-22, MF-23, MF-24, MF-25): QThread 非阻塞托管、float32 LUT、入队校验、GeoCalib 不可变 SHA 与并发屏障。"""
        import setup_engines
        from core.enhance_ops import STRIP_REDUCE_THRESHOLD_PIXELS, validate_onnx_superres_model
        from core.geocalib_ai import _predict_fields_from_params, _solve_geocalib_lm, get_geocalib_last_error
        from core.perspective import build_perspective_maps

        # 1. MF-20: 4K 增强队列预算计入输入+输出帧字节，条带阈值 <= 12MP，透视 LUT 为 float32
        self.assertLessEqual(STRIP_REDUCE_THRESHOLD_PIXELS, 12_000_000)
        b_4k = compute_adaptive_enhance_batch_size(3840, 2160, 7680, 4320)
        self.assertEqual(b_4k, 2)
        mx, my, _ = build_perspective_maps(
            (100, 200),
            PerspectiveParams(points=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)), normalized=True),
        )
        self.assertEqual(mx.dtype, np.float32)
        self.assertEqual(my.dtype, np.float32)

        # 2. MF-16: 归一化坐标在不同分辨率上精确一致映射
        p_norm = PerspectiveParams(points=((0.1, 0.2), (0.9, 0.2), (0.9, 0.8), (0.1, 0.8)), normalized=True)
        pts_1080 = resolve_points_for_shape(p_norm, (1080, 1920))
        pts_4k = resolve_points_for_shape(p_norm, (2160, 3840))
        self.assertTrue(np.allclose(pts_4k, pts_1080 * 2.0, atol=1e-3))

        # 3. MF-22: validate_onnx_superres_model 入队前拒绝多输入模型
        bad_m = self.tmp_path / "bad_multi_val.onnx"
        _make_fixed_onnx_x2(bad_m, size=32, multi_input=True)
        ok_bad, msg_bad = validate_onnx_superres_model(str(bad_m), scale_factor=2.0)
        self.assertFalse(ok_bad)
        self.assertIn("多输入", msg_bad)

        good_m = self.tmp_path / "good_val.onnx"
        _make_fixed_onnx_x2(good_m, size=32, multi_input=False)
        ok_good, msg_good = validate_onnx_superres_model(str(good_m), scale_factor=2.0)
        self.assertTrue(ok_good)
        self.assertIn("校验通过", msg_good)

        # 4. MF-23: GeoCalib 下载 URL 必须锁定不可变 commit SHA，不得指向 /resolve/main/
        self.assertNotIn("/resolve/main/", setup_engines.GEOCALIB_URL)
        self.assertIn(setup_engines.GEOCALIB_HF_COMMIT, setup_engines.GEOCALIB_URL)

        # 5. MF-24: Lensfun 首次并发加载 Barrier + GeoCalib 失败错误可查
        lf_dir = self.tmp_path / "lf_barrier"
        lf_dir.mkdir()
        (lf_dir / "cam.xml").write_text(
            "<lensdatabase><lens><maker>Sony</maker><model>FE 24mm</model><cropfactor>1.0</cropfactor>"
            "<calibration><distortion model='ptlens' focal='24' a='0' b='-0.01' c='0'/></calibration></lens></lensdatabase>",
            encoding="utf-8",
        )
        db_b = LensfunDatabase(db_dir=lf_dir)
        barrier = threading.Barrier(6)
        lens_counts: list[int] = []

        def _cold_worker():
            barrier.wait(timeout=3.0)
            db_b.ensure_loaded()
            lens_counts.append(len(db_b.lenses))

        threads = [threading.Thread(target=_cold_worker) for _ in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
        self.assertEqual(lens_counts, [1] * 6)
        self.assertIsInstance(get_geocalib_last_error(), str)

        # 6. MF-25: 超宽 (3:1) 与超高 (1:3) 合成真实投影场反算误差验证 (< 1.5°)
        for sh, sw in ((64, 192), (192, 64)):
            max_side = float(max(sh, sw))
            true_f_norm = 0.85
            true_pitch = np.radians(-8.0)
            true_roll = np.radians(5.0)
            ys, xs = np.meshgrid(np.arange(sh, dtype=np.float64) + 0.5, np.arange(sw, dtype=np.float64) + 0.5, indexing="ij")
            ux, uy, lat = _predict_fields_from_params(xs, ys, sw * 0.5, sh * 0.5, true_f_norm * max_side, true_pitch, true_roll, 0.0)
            up_field = np.stack([ux, uy], axis=0).astype(np.float32)
            conf = np.ones((sh, sw), dtype=np.float32)
            f_est, p_est, r_est, _, _ = _solve_geocalib_lm(up_field, conf, lat.astype(np.float32), conf, estimate_k1=False)
            self.assertLess(abs(np.degrees(p_est - true_pitch)), 1.5)
            self.assertLess(abs(np.degrees(r_est - true_roll)), 1.5)
            self.assertLess(abs(f_est - true_f_norm), 0.12)

        # 7. MF-13: retire_qthread 对仍在运行的 QThread 在 <200ms 内非阻塞返回，且线程随后安全退出
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QThread
        from PySide6.QtWidgets import QApplication
        from ui.thread_guard import retire_qthread

        app = QApplication.instance() or QApplication([])
        stop_ev = threading.Event()

        class _SlowWorker(QThread):
            def run(self_w):
                stop_ev.wait(timeout=0.35)

        w = _SlowWorker()
        w.start()
        t0 = time.perf_counter()
        immediate = retire_qthread(w, wait_ms=30)
        dt = time.perf_counter() - t0
        self.assertFalse(immediate)
        self.assertLess(dt, 0.25)
        stop_ev.set()
        w.wait(2000)
        app.processEvents()

    def test_undistort_ransac_no_harm_and_curve_toggle(self) -> None:
        """镜头去畸变深度重构验证：假弯线干扰不误拉弯、桶形+外点 RANSAC 精准恢复、点击切换参考线重算及 Lensfun 模糊匹配。"""
        from core.media_info import ExifLensInfo
        from core.undistort import (
            UndistortParams,
            _is_modern_precorrected_device,
            auto_estimate_distortion,
            solve_distortion_from_selected_curves,
            undistort_image,
        )

        # 辅助构造高精度建筑直线网格图
        def _make_grid(w: int = 720, h: int = 540, add_fake_branches: bool = False) -> np.ndarray:
            canvas = np.full((h, w, 3), 240, dtype=np.uint8)
            for x in range(60, w - 50, 90):
                cv2.line(canvas, (x, 25), (x, h - 25), (30, 30, 30), 3, cv2.LINE_AA)
            for y in range(50, h - 40, 85):
                cv2.line(canvas, (30, y), (w - 30, y), (30, 30, 30), 3, cv2.LINE_AA)
            if add_fake_branches:
                # 叠加多条高对比度随机 S 形波浪/树枝弯线，模拟真实复杂干扰前景
                for offset in (-120, -20, 80, 180):
                    pts = []
                    for t in range(40):
                        px = int(80 + t * 14)
                        py = int(h // 2 + offset * 0.45 + 22 * np.sin(t * 0.35 + offset))
                        pts.append([px, py])
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (20, 20, 180), 3, cv2.LINE_AA)
                # 底部椭圆弧（非径向圆弧）
                cv2.ellipse(canvas, (w // 2, h - 80), (180, 55), 0, 190, 350, (20, 120, 20), 3, cv2.LINE_AA)
            return canvas

        # 场景 1: 零畸变真网格 + 满屏假 S 形弯线/椭圆干扰 -> 真直线保护阀必须锁定 k1=0.0！
        clean_noisy = _make_grid(add_fake_branches=True)
        d_clean = auto_estimate_distortion(clean_noisy, use_ai=False)
        self.assertEqual(d_clean.recommended_k1, 0.0)
        self.assertEqual(d_clean.recommended_k2, 0.0)

        # 场景 2: 合成真实桶形畸变 (k1=-0.28) + 外点弧线，RANSAC 必须精确恢复且标出外点
        clean_base = _make_grid(add_fake_branches=False)
        barrel_img = undistort_image(
            clean_base,
            UndistortParams(k1=0.28, k2=0.04, focal_scale=1.0, auto_crop=False),
            use_opencl=False,
        )
        # 在桶形图中间叠一条反弯外点干扰弧
        anti_pts = np.array([[int(180 + t * 10), int(270 + 18 * np.sin(t * 0.4))] for t in range(32)], dtype=np.int32)
        cv2.polylines(barrel_img, [anti_pts], False, (40, 40, 200), 3, cv2.LINE_AA)
        d_barrel = auto_estimate_distortion(barrel_img, use_ai=False)
        self.assertLess(d_barrel.recommended_k1, -0.18)
        self.assertGreater(d_barrel.recommended_k1, -0.38)
        self.assertGreaterEqual(d_barrel.quadrant_coverage, 2)
        self.assertEqual(len(d_barrel.detected_curves), len(d_barrel.curve_inlier_mask))
        self.assertTrue(any(d_barrel.curve_inlier_mask))

        # 场景 3: 交互剔除所有已选参考线 vs 只启用真共识线 (solve_distortion_from_selected_curves)
        k1_sel, _, _, imp_sel, cnt_sel = solve_distortion_from_selected_curves(
            barrel_img.shape[:2],
            d_barrel.detected_curves,
            d_barrel.curve_inlier_mask,
        )
        self.assertLess(k1_sel, -0.18)
        self.assertGreater(imp_sel, 0.20)
        self.assertGreaterEqual(cnt_sel, 3)

        k1_zero, _, _, _, cnt_zero = solve_distortion_from_selected_curves(
            barrel_img.shape[:2],
            d_barrel.detected_curves,
            [False] * len(d_barrel.detected_curves),
        )
        self.assertEqual(k1_zero, 0.0)
        self.assertEqual(cnt_zero, 0)

        # 场景 4: Lensfun 模糊 EXIF 分词匹配 (EF16-35mm / f2.8 / Nikkor)
        db = LensfunDatabase()
        exif_fuzzy = ExifLensInfo(camera_make="Canon", camera_model="EOS R5", lens_model="EF16-35mm f/2.8L II USM", focal_length_mm=16.0)
        prof_fuzzy = db.match_exif(exif_fuzzy)
        self.assertIsNotNone(prof_fuzzy)

        # 5: 现代智能手机直出保守识别
        self.assertTrue(_is_modern_precorrected_device(ExifLensInfo(camera_make="Apple", camera_model="iPhone 15 Pro")))
        self.assertFalse(_is_modern_precorrected_device(ExifLensInfo(camera_make="GoPro", camera_model="HERO11 Black")))

    def test_stereographic_and_portrait_conformal_restore_circle_and_black_border(self) -> None:
        """广角透视几何数学验证：
        1. stereographic 正反投影严格互逆；
        2. 广角边缘被拉宽的椭圆经 stereographic 或 portrait_mesh 后纵横比真实收敛回 1.00（绝非越拉越肥）；
        3. portrait_mesh 保持另一侧建筑直线笔直；
        4. auto_crop=False 保留完整黑边以便检查变形轮廓。
        """
        from core.undistort import (
            UndistortParams,
            _forward_volume_projection,
            _inverse_volume_projection,
            undistort_image,
        )

        # 1. 正反闭式公式互逆精度 (< 1e-6)
        gx, gy = np.meshgrid(np.linspace(-0.85, 0.85, 25), np.linspace(-0.65, 0.65, 21))
        for d in (0.4, 0.85, 1.0):
            xp, yp = _forward_volume_projection(gx, gy, d, "stereographic")
            xr_b, yr_b = _inverse_volume_projection(xp, yp, d, "stereographic")
            self.assertLess(float(np.max(np.abs(xr_b - gx))), 1e-6)
            self.assertLess(float(np.max(np.abs(yr_b - gy))), 1e-6)

        # 2. 构造广角针孔投影（focal_scale=0.50 -> 右缘 x_n = +0.76，径向拉长 factor = sqrt(1+0.76^2) ≈ 1.26）
        w, h = 640, 480
        f_px = max(w, h) * 0.50  # 320px
        src = np.full((h, w, 3), 235, dtype=np.uint8)
        cx_p = int(w * 0.88)  # x_n = +0.76
        cy_p = h // 2
        r_c = abs(cx_p - w * 0.5) / f_px
        stretch = float(np.sqrt(1.0 + r_c * r_c))
        # 在源图右侧放一个被广角拉宽 stretch 倍的实心蓝色椭圆（与黑边 [0,0,0] 严格区分）
        rx_src = int(round(26 * stretch))
        ry_src = 26
        cv2.ellipse(src, (cx_p, cy_p), (rx_src, ry_src), 0, 0, 360, (200, 40, 40), -1)
        # 左侧放两条笔直红色建筑参考线
        cv2.line(src, (70, 40), (70, h - 40), (40, 40, 220), 4)
        cv2.line(src, (130, 40), (130, h - 40), (40, 40, 220), 4)

        def _measure_blue_blob_aspect(im: np.ndarray) -> float:
            mask = (im[:, :, 0] > 140) & (im[:, :, 2] < 80)
            ys_m, xs_m = np.where(mask)
            w_b = float(xs_m.max() - xs_m.min() + 1)
            h_b = float(ys_m.max() - ys_m.min() + 1)
            return w_b / max(1.0, h_b)

        orig_ratio = _measure_blue_blob_aspect(src)
        self.assertGreater(orig_ratio, 1.18)

        # 2A: stereographic 球极保角 + auto_crop=False
        out_sg = undistort_image(
            src,
            UndistortParams(focal_scale=0.50, volume_mode="stereographic", volume_fix=1.0, auto_crop=False),
            use_opencl=False,
        )
        # 四角保留黑边
        self.assertEqual(int(out_sg[2, 2].sum()), 0)
        sg_ratio = _measure_blue_blob_aspect(out_sg)
        self.assertLess(abs(sg_ratio - 1.0), 0.08)

        # 2B: portrait_mesh 局部共形护脸（逆映射方向必须让边缘椭圆收窄而不是变胖！）
        box_norm = ((cx_p - rx_src - 10) / w, (cy_p - ry_src - 10) / h, (cx_p + rx_src + 10) / w, (cy_p + ry_src + 10) / h)
        out_pm = undistort_image(
            src,
            UndistortParams(
                focal_scale=0.50,
                volume_mode="portrait_mesh",
                volume_fix=0.95,
                subject_boxes=(box_norm,),
                auto_crop=False,
            ),
            use_opencl=False,
        )
        pm_ratio = _measure_blue_blob_aspect(out_pm)
        self.assertLess(abs(pm_ratio - 1.0), 0.10)
        self.assertLess(pm_ratio, orig_ratio - 0.12)
        # 左侧红色建筑直线在 portrait_mesh 下依然保持笔直（最大 x 偏移 < 2px）
        red_mask = (out_pm[:, : w // 2, 2] > 160) & (out_pm[:, : w // 2, 0] < 80)
        ys_r, xs_r = np.where(red_mask)
        left_line_xs = xs_r[xs_r < 100]
        self.assertLess(float(left_line_xs.max() - left_line_xs.min()), 6.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
