"""视界工厂端到端自动化验证脚本。

验证内容：
1. 硬件能力探测（NVENC / OpenCL / CPU 线程）
2. 智能去畸变算法准确性（无畸变 / 桶形 k1=-0.28 / 枕形 k1=+0.18）
3. 四点透视矫正 + 自动找角点 + 黑板/白板增强 + 融合单次 remap
4. 视频 NVENC 硬件转换 & 视频 OpenCL+NVENC 透视拉平（保留音轨）
5. PySide6 主界面与核心工作台实际渲染验证与截图保存
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.hardware import CREATE_NO_WINDOW, HardwareSettings, detect_hardware
from core.image_ops import ImageProcessOptions, process_image_file
from core.media_info import probe_media
from core.perspective import PerspectiveParams, detect_quad_auto, warp_perspective_image
from core.undistort import (
    UndistortParams,
    auto_estimate_distortion,
    build_camera_matrix,
    undistort_image,
)
from core.video_ops import VideoProcessOptions, process_video_file


def make_synthetic_grid_board(w: int = 1280, h: int = 720) -> np.ndarray:
    """生成带高对比度教室黑板、门窗直线结构的无畸变测试图。"""
    img = np.full((h, w, 3), (230, 232, 235), dtype=np.uint8)
    # 背景建筑墙面网格线
    for x in range(80, w, 120):
        cv2.line(img, (x, 20), (x, h - 20), (70, 75, 85), 3)
    for y in range(60, h, 100):
        cv2.line(img, (20, y), (w - 20, y), (70, 75, 85), 3)
    # 中央黑板矩形
    cv2.rectangle(img, (220, 120), (1060, 600), (36, 58, 38), -1)
    cv2.rectangle(img, (220, 120), (1060, 600), (185, 145, 95), 10)
    cv2.putText(img, "MediaFactory Test: E = mc^2", (310, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 245, 240), 3, cv2.LINE_AA)
    cv2.putText(img, "Perspective & Undistort OK", (330, 430), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (160, 230, 255), 3, cv2.LINE_AA)
    return img


def apply_forward_lens_distortion(clean_bgr: np.ndarray, k1_true: float, k2_true: float = 0.0) -> np.ndarray:
    """用真实物理 Brown-Conrady 相机畸变模型生成合成畸变照片（模拟真实镜头成像）。

    物理成像模型：真实世界点 (x_u, y_u) 落到传感器畸变坐标 (x_d, y_d) = (x_u, y_u) * (1 + k1*r_u^2 + k2*r_u^4)。
    为了前向渲染畸变图，对每个目标畸变像素 (x_d, y_d) 牛顿求逆找到对应的无畸变采样点 (x_u, y_u)。
    """
    h, w = clean_bgr.shape[:2]
    f = float(max(w, h))
    cx, cy = w * 0.5, h * 0.5
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xd = (xs - cx) / f
    yd = (ys - cy) / f
    rd = np.sqrt(xd * xd + yd * yd)
    ru = rd.copy()
    for _ in range(6):
        r2 = ru * ru
        r4 = r2 * r2
        fv = ru * (1.0 + k1_true * r2 + k2_true * r4) - rd
        dfv = 1.0 + 3.0 * k1_true * r2 + 5.0 * k2_true * r4
        dfv = np.where(np.abs(dfv) < 0.15, 0.15, dfv)
        ru = np.clip(ru - np.clip(fv / dfv, -0.3, 0.3), 0.0, 3.0)
    ratio = np.where(rd > 1e-9, ru / np.maximum(rd, 1e-9), 1.0)
    map_x = (xd * ratio * f + cx).astype(np.float32)
    map_y = (yd * ratio * f + cy).astype(np.float32)
    return cv2.remap(clean_bgr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def make_tilted_blackboard_scene(w: int = 1280, h: int = 720):
    """合成一张斜拍黑板场景图，返回 (scene_bgr, true_quad_pts)。"""
    board = np.full((540, 960, 3), (38, 62, 42), dtype=np.uint8)
    cv2.rectangle(board, (8, 8), (951, 531), (180, 145, 95), 14)
    cv2.putText(board, "LINEAR ALGEBRA: Ax = b", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (245, 248, 245), 4, cv2.LINE_AA)
    cv2.putText(board, "Homography 4-Point Rectify", (120, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (140, 235, 255), 3, cv2.LINE_AA)
    cv2.line(board, (120, 380), (840, 380), (255, 220, 140), 4)

    scene = np.full((h, w, 3), (218, 222, 226), dtype=np.uint8)
    src_pts = np.array([[0, 0], [959, 0], [959, 539], [0, 539]], dtype=np.float32)
    dst_pts = np.array([[210, 130], [1080, 75], [1140, 610], [150, 560]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(board, H, (w, h))
    mask = cv2.warpPerspective(np.full((540, 960), 255, dtype=np.uint8), H, (w, h))
    scene[mask > 128] = warped[mask > 128]
    return scene, dst_pts


def main() -> int:
    print("=== 1. 硬件能力探测 ===")
    caps = detect_hardware()
    print("摘要:", caps.summary_text())
    print(f"NVENC H264={caps.nvenc_h264}, HEVC={caps.nvenc_hevc}, AV1={caps.nvenc_av1}, OpenCL={caps.opencl_available}")
    assert caps.ffmpeg_path, "未找到 FFmpeg!"

    print("\n=== 2. 智能镜头去畸变准确度测试 ===")
    clean = make_synthetic_grid_board()
    d_clean = auto_estimate_distortion(clean)
    print(f"[无畸变原图] 判定={d_clean.distortion_type}, k1={d_clean.recommended_k1}, needs={d_clean.needs_correction}, conf={d_clean.confidence}")
    assert not d_clean.needs_correction or abs(d_clean.recommended_k1) < 0.05, "无畸变图误判!"

    barrel = apply_forward_lens_distortion(clean, k1_true=-0.28, k2_true=0.04)
    t0 = time.perf_counter()
    d_barrel = auto_estimate_distortion(barrel)
    dt = time.perf_counter() - t0
    print(f"[桶形 k1=-0.28] 耗时={dt*1000:.0f}ms, 判定={d_barrel.distortion_type}, 估计 k1={d_barrel.recommended_k1}, k2={d_barrel.recommended_k2}, 直线度提升={d_barrel.straightness_improvement*100:.1f}%, conf={d_barrel.confidence}")
    assert d_barrel.needs_correction and d_barrel.recommended_k1 < -0.15, f"桶形畸变估计偏差过大: {d_barrel}"

    pincushion = apply_forward_lens_distortion(clean, k1_true=0.18, k2_true=0.0)
    d_pin = auto_estimate_distortion(pincushion)
    print(f"[枕形 k1=+0.18] 判定={d_pin.distortion_type}, 估计 k1={d_pin.recommended_k1}, 直线度提升={d_pin.straightness_improvement*100:.1f}%, conf={d_pin.confidence}")
    assert d_pin.needs_correction and d_pin.recommended_k1 > 0.08, f"枕形畸变估计偏差过大: {d_pin}"

    # 校验矫正后的画面再次检测应无明显畸变
    fixed_barrel = undistort_image(barrel, UndistortParams(k1=d_barrel.recommended_k1, k2=d_barrel.recommended_k2, auto_crop=True))
    d_after = auto_estimate_distortion(fixed_barrel)
    print(f"[桶形矫正后再检] 判定={d_after.distortion_type}, k1={d_after.recommended_k1}, needs={d_after.needs_correction}")
    assert abs(d_after.recommended_k1) < 0.08, f"矫正后仍有较大残余畸变: {d_after.recommended_k1}"

    print("\n=== 3. 四点透视拉平 + 自动找角点 + 融合单次映射测试 ===")
    scene, true_quad = make_tilted_blackboard_scene()
    auto_quad, ok_quad = detect_quad_auto(scene)
    print(f"自动找四边角点: detected={ok_quad}, quad={auto_quad.round(1).tolist()}")
    hw = HardwareSettings(preferred_backend="auto", use_opencl=caps.opencl_available)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_img_path = str(tmp_dir / "中文黑板_斜拍.png")
        out_persp = str(tmp_dir / "黑板_拉平增强.jpg")
        out_combo = str(tmp_dir / "广角黑板_融合去畸变拉平.png")

        # 测试中文路径写入与处理
        cv2.imencode(".png", scene)[1].tofile(src_img_path)
        opt_p = ImageProcessOptions(
            output_format="jpg",
            quality=94,
            enable_perspective=True,
            perspective=PerspectiveParams(
                points=tuple((float(p[0]), float(p[1])) for p in true_quad),  # type: ignore[arg-type]
                aspect_mode="auto",
                enhance_mode="blackboard",
            ),
        )
        eng_img = process_image_file(src_img_path, out_persp, opt_p, hw)
        info_out = probe_media(out_persp)
        print(f"图片四点拍平完成: {info_out.detail_text}, 引擎={eng_img}")
        assert Path(out_persp).exists() and info_out.width > 500

        # 融合单次重映射测试
        dist_scene = apply_forward_lens_distortion(scene, k1_true=-0.22)
        dist_img_path = str(tmp_dir / "广角斜拍黑板.png")
        cv2.imencode(".png", dist_scene)[1].tofile(dist_img_path)
        opt_c = ImageProcessOptions(
            output_format="png",
            enable_undistort=True,
            undistort=UndistortParams(k1=-0.22, k2=0.0, auto_crop=True),
            enable_perspective=True,
            perspective=PerspectiveParams(
                points=tuple((float(p[0]), float(p[1])) for p in true_quad * 0.88),  # type: ignore[arg-type]
                aspect_mode="16:9",
                enhance_mode="whiteboard",
            ),
        )
        process_image_file(dist_img_path, out_combo, opt_c, hw)
        assert Path(out_combo).exists()
        print("单次融合重映射(去畸变+四点透视+增强)完成:", probe_media(out_combo).detail_text)

        print("\n=== 4. 视频硬件加速转换 + 视频透视拉平(保留音轨)实测 ===")
        # 用 ffmpeg 生成 2 秒 1080p 30fps 带测试音轨的视频
        src_vid = str(tmp_dir / "测试黑板视频.mp4")
        subprocess.run(
            [
                caps.ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", src_img_path,
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-t", "2", "-r", "30", "-s", "1280x720",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                src_vid,
            ],
            check=True,
            creationflags=CREATE_NO_WINDOW,
        )
        vid_info = probe_media(src_vid)
        print("源测试视频:", vid_info.detail_text, "音轨:", vid_info.has_audio)

        # 4a. NVENC 直接转换
        out_v1 = str(tmp_dir / "nvenc_converted.mp4")
        t0 = time.perf_counter()
        eng_v1 = process_video_file(
            src_vid,
            out_v1,
            VideoProcessOptions(mode="convert", output_format="mp4", video_codec="h264", quality_crf=22),
            hw,
        )
        print(f"视频硬编转码完成: {time.perf_counter()-t0:.2f}s, 引擎={eng_v1}, 输出={probe_media(out_v1).detail_text}")
        assert Path(out_v1).exists() and probe_media(out_v1).has_audio

        # 4b. 视频四点透视拍平 (OpenCL LUT + NVENC + 保留音轨)
        out_v2 = str(tmp_dir / "nvenc_perspective.mp4")
        t0 = time.perf_counter()
        eng_v2 = process_video_file(
            src_vid,
            out_v2,
            VideoProcessOptions(
                mode="visual_pipeline",
                output_format="mp4",
                video_codec="h264",
                quality_crf=21,
                enable_perspective=True,
                perspective=PerspectiveParams(
                    points=tuple((float(p[0]), float(p[1])) for p in true_quad),  # type: ignore[arg-type]
                    aspect_mode="16:9",
                    enhance_mode="none",
                    ensure_even_size=True,
                ),
            ),
            hw,
        )
        info_v2 = probe_media(out_v2)
        print(f"视频四点透视拉平完成: {time.perf_counter()-t0:.2f}s, 引擎={eng_v2}, 输出={info_v2.detail_text}, 音轨={info_v2.has_audio}")
        assert Path(out_v2).exists() and info_v2.has_audio

        print("\n=== 5. PySide6 UI 渲染与截图视觉验收 ===")
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.perspective_dialog import PerspectiveDialog
        from ui.styles import APP_STYLESHEET, build_light_palette
        from ui.undistort_dialog import UndistortDialog

        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        app.setPalette(build_light_palette())
        app.setFont(QFont("Microsoft YaHei UI", 10))
        app.setStyleSheet(APP_STYLESHEET)

        shot_dir = ROOT / "tests" / "_ui_shots"
        shot_dir.mkdir(parents=True, exist_ok=True)

        win = MainWindow()
        win.move(-3000, -3000)
        win.show()
        app.processEvents()
        win.grab().save(str(shot_dir / "main_window.png"))
        win.close()

        p_dlg = PerspectiveDialog(initial_files=[src_img_path])
        p_dlg.move(-3000, -3000)
        p_dlg.show()
        p_dlg._update_warped_preview()
        app.processEvents()
        p_dlg.grab().save(str(shot_dir / "perspective_dialog.png"))
        p_dlg.close()

        barrel_path = str(tmp_dir / "barrel_test.png")
        cv2.imencode(".png", barrel)[1].tofile(barrel_path)
        u_dlg = UndistortDialog(initial_files=[barrel_path])
        u_dlg.move(-3000, -3000)
        u_dlg.show()
        if u_dlg._worker is not None:
            u_dlg._worker.wait(5000)
        app.processEvents()
        u_dlg._refresh_preview()
        app.processEvents()
        u_dlg.grab().save(str(shot_dir / "undistort_dialog.png"))
        u_dlg.close()

        print(f"UI 截图已保存至: {shot_dir}")

    print("\nALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
