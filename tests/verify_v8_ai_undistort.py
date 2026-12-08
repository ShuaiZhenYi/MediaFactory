"""v8 新一代 AI 去畸变（GeoCalib AI + Lensfun 实测库 + DxO 广角体积修复 + 人像共形护脸）全链路验收脚本。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.geocalib_ai import estimate_camera_geocalib, is_geocalib_available
from core.hardware import HardwareSettings, detect_hardware
from core.lensfun_db import get_lensfun_db
from core.undistort import (
    UndistortParams,
    _forward_volume_projection,
    _inverse_volume_projection,
    auto_estimate_distortion,
    build_undistort_maps,
    diagnosis_to_params,
    undistort_image,
)
from core.video_ops import VideoProcessOptions, process_video_file


def test_dxo_volume_roundtrip() -> None:
    xr = np.linspace(-1.3, 1.3, 41)
    yr = np.linspace(-0.9, 0.9, 31)
    gx, gy = np.meshgrid(xr, yr)
    for d in (0.25, 0.55, 0.85):
        xp, yp = _forward_volume_projection(gx, gy, d, "dxo_adaptive")
        rx, ry = _inverse_volume_projection(xp, yp, d, "dxo_adaptive")
        err = float(np.max(np.hypot(rx - gx, ry - gy)))
        assert err < 1e-5, f"DxO 正逆投影误差过大: {err}"
    print("[PASS] 1. DxO 广角体积修复正逆解析精度 < 1e-5")


def test_lensfun_models() -> None:
    db = get_lensfun_db()
    cams, lenses = db.count()
    assert cams > 500 and lenses > 900, f"Lensfun 数据库过小: {cams}, {lenses}"

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(dummy, (40, 40), (600, 440), (220, 220, 220), 6)
    for query in ("GoPro HERO4", "Sony FE 16-35", "DJI FC"):
        hits = db.search(query, limit=3)
        assert hits, f"未搜到镜头: {query}"
        prof = db.interpolate_profile(hits[0])
        params = UndistortParams(
            focal_scale=prof.estimated_focal_scale,
            lensfun_model=prof.model,
            lf_a=prof.a, lf_b=prof.b, lf_c=prof.c,
            lf_k1=prof.k1, lf_k2=prof.k2,
            lensfun_name=prof.display_name,
            auto_crop=True,
        )
        out = undistort_image(dummy, params, use_opencl=False)
        assert out.shape == dummy.shape and np.isfinite(out).all()
        print(f"       Lensfun 实测验证: {prof.display_name} ({prof.model}, eq35={prof.equiv_35mm}mm)")
    print(f"[PASS] 2. Lensfun 数据库加载 ({cams} 相机 / {lenses} 镜头) 与 ptlens/poly3 映射全通过")


def test_portrait_conformal_mesh() -> None:
    img = np.full((600, 900, 3), 235, dtype=np.uint8)
    for x in range(60, 880, 60):
        cv2.line(img, (x, 20), (x, 580), (180, 180, 180), 2)
    # 在右边缘画一个圆形目标模拟靠边人脸
    cv2.circle(img, (760, 280), 55, (60, 120, 220), -1)

    p_mesh = UndistortParams(
        focal_scale=0.50,
        volume_fix=0.55,
        volume_mode="portrait_mesh",
        subject_boxes=((0.74, 0.34, 0.94, 0.62),),
        auto_crop=True,
    )
    out = undistort_image(img, p_mesh, use_opencl=False)
    assert out.shape == img.shape
    # 检查边缘色块是否依然平滑存在且无撕裂黑洞
    mask = (out[:, :, 2].astype(int) - out[:, :, 0].astype(int)) > 100
    assert int(mask.sum()) > 2000, "人像护脸区域异常丢失"
    print(f"[PASS] 3. 人像/主体弹性共形护脸场验证通过 (主体像素面积 {int(mask.sum())})")


def test_real_desk_and_video() -> Path:
    assert is_geocalib_available(), "GeoCalib ONNX 不可用"
    # 生成带有清晰透视直线与轻微俯仰倾斜的合成室内场景图，跨平台无本机路径依赖
    base = np.full((480, 640, 3), 225, dtype=np.uint8)
    for x in range(64, 600, 72):
        cv2.line(base, (x, 20), (x, 460), (65, 70, 80), 4)
    for y in range(60, 440, 72):
        cv2.line(base, (20, y), (620, y), (65, 70, 80), 4)
    cv2.rectangle(base, (120, 100), (520, 380), (45, 95, 165), 8)
    desk = undistort_image(base, UndistortParams(pitch_deg=9.0, roll_deg=-3.0, auto_crop=True), use_opencl=False)

    t0 = time.perf_counter()
    diag = auto_estimate_distortion(desk, file_path=None, use_ai=True)
    dt = time.perf_counter() - t0
    print(
        f"       室内场景 AI 诊断 ({dt:.2f}s): [{diag.engine_used}] {diag.distortion_type} | "
        f"k1={diag.recommended_k1:+.3f}, eq35={diag.equiv_35mm:.0f}mm, "
        f"pitch={diag.recommended_pitch_deg:+.1f}°, roll={diag.recommended_roll_deg:+.1f}°, "
        f"vol={diag.recommended_volume_fix:.2f}, conf={diag.confidence:.2f}"
    )
    assert diag.needs_correction, "倾斜室内场景应触发移轴扶正矫正！"

    # 视频多帧联合标定 + NVENC 输出测试（含音轨）
    tmp_dir = Path(tempfile.mkdtemp(prefix="mf_v8_test_"))
    desk_jpg = tmp_dir / "desk_real.jpg"
    cv2.imwrite(str(desk_jpg), desk)

    # 造一条 1.5s 含音轨的测试视频（用 desk 施加轻微鱼眼+倾斜）
    in_mp4 = tmp_dir / "wide_video.mp4"
    out_mp4 = tmp_dir / "wide_video_fixed.mp4"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-t", "1.5", "-i", str(desk_jpg),
            "-f", "lavfi", "-t", "1.5", "-i", "sine=frequency=440:sample_rate=44100",
            "-vf", "scale=640:480", "-r", "24",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(in_mp4),
        ],
        check=True,
    )
    caps = detect_hardware()
    hw = HardwareSettings(use_opencl=True)
    opt = VideoProcessOptions(
        mode="visual_pipeline",
        output_format="mp4",
        video_codec="h264",
        quality_crf=22,
        enable_undistort=True,
        auto_detect_undistort=True,
    )
    t1 = time.perf_counter()
    eng = process_video_file(str(in_mp4), str(out_mp4), opt, hw)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    print(f"[PASS] 4. 视频多帧 AI 标定 + 单次 LUT 渲染通过 ({time.perf_counter()-t1:.2f}s · {eng})")
    return desk_jpg


def test_ui_screenshot(desk_jpg: Path) -> Path:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from ui.styles import apply_theme
    from ui.undistort_dialog import UndistortDialog

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app, "dark")
    dlg = UndistortDialog(initial_files=[str(desk_jpg)])
    dlg.move(-3000, -3000)
    dlg.show()

    shot_dir = ROOT / "tests" / "_ui_shots_v8"
    shot_dir.mkdir(parents=True, exist_ok=True)
    shot_path = shot_dir / "undistort_v8_dark.png"

    # 等待后台 GeoCalib 线程诊断完毕并刷新画布
    t_end = time.time() + 12.0
    while time.time() < t_end:
        app.processEvents()
        if dlg.btn_diag.isEnabled() and "等待" not in dlg.diag_type_lbl.text() and "⏳" not in dlg.diag_type_lbl.text():
            break
        time.sleep(0.05)
    for _ in range(10):
        app.processEvents()
        time.sleep(0.03)

    dlg.grab().save(str(shot_path))
    dlg.close()
    print(f"[PASS] 5. 暗黑主题工作台截图已生成: {shot_path}")
    return shot_path


if __name__ == "__main__":
    test_dxo_volume_roundtrip()
    test_lensfun_models()
    test_portrait_conformal_mesh()
    desk_file = test_real_desk_and_video()
    test_ui_screenshot(desk_file)
    print("\nALL V8 AI UNDISTORT TESTS PASSED!")
