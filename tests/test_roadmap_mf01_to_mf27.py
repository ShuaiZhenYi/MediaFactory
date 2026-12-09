"""Roadmap MF-01 ~ MF-27 自动化回归测试（同时兼容 pytest 自动发现与 python -m unittest 零依赖运行）。"""

from __future__ import annotations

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
from core.media_info import extract_video_frame, imread_unicode, imwrite_unicode, probe_media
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

        boxes, _, report, _ = track_video_trajectory_with_status(
            str(vid),
            TrackCropParams(init_bbox=(40.0, 30.0, 30.0, 40.0), init_frame_idx=999),
            prefix_mem_budget_bytes=512,
        )
        self.assertEqual(len(boxes), 15)
        self.assertEqual(report.total_frames, 15)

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
        self.assertEqual(enh.denoise_strength, 0.0)
        self.assertEqual(enh.sharpen_strength, 0.0)
        self.assertEqual(enh.clarity_strength, 0.0)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
