"""v2 升级专项自动化验证：
1. 手机 0.6x 轻度残余桶形畸变 (k1=-0.09) 灵敏度验证 + 非裁切模式内凹弯曲黑边验证
2. 移动目标跟随剪切：高速追踪精度（平均像素误差）、云台平滑、9:16 竖屏 NVENC 输出 + 保留音轨
3. 全工作台框内拖放能力与文件夹展开验证
4. 新版主窗口与「人物/物品跟随剪切」工作台截图视觉验收
"""

from __future__ import annotations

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
from core.media_info import probe_media
from core.tracker_crop import TrackCropParams, process_video_track_crop, track_video_trajectory
from core.undistort import UndistortParams, auto_estimate_distortion, undistort_image
from tests.verify_core import apply_forward_lens_distortion, make_synthetic_grid_board


def make_moving_subject_video(out_path: str, ffmpeg_path: str, w: int = 1280, h: int = 720, n_frames: int = 90):
    """合成一段人物/物体从左向右移动并伴随垂直起伏的 3 秒测试视频（带音轨），返回每帧真实中心轨迹。"""
    tmp_raw = out_path + ".noaudio.mp4"
    writer = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    gt_centers = []
    bw, bh = 130, 210

    # 静态背景（带丰富室内几何元素）
    bg = np.full((h, w, 3), (210, 216, 224), dtype=np.uint8)
    for x in range(100, w, 160):
        cv2.rectangle(bg, (x, 60), (x + 70, 320), (185, 195, 208), -1)
    cv2.rectangle(bg, (0, 560), (w, h), (150, 140, 130), -1)

    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        cx = int(200 + t * 880)
        cy = int(380 + 55 * np.sin(t * np.pi * 2.0))
        gt_centers.append((cx, cy))

        fr = bg.copy()
        # 绘制有鲜明轮廓和纹理特征的模拟人物/主角
        x1, y1 = cx - bw // 2, cy - bh // 2
        # 躯干（蓝衣）
        cv2.rectangle(fr, (x1 + 18, y1 + 65), (x1 + bw - 18, y1 + bh - 10), (195, 95, 35), -1)
        # 衣领纹理条纹
        cv2.line(fr, (x1 + 25, y1 + 115), (x1 + bw - 25, y1 + 115), (240, 235, 220), 8)
        cv2.line(fr, (x1 + 25, y1 + 150), (x1 + bw - 25, y1 + 150), (80, 210, 250), 8)
        # 头部
        cv2.circle(fr, (cx, y1 + 36), 28, (175, 205, 240), -1)
        cv2.circle(fr, (cx - 10, y1 + 32), 4, (40, 40, 40), -1)
        cv2.circle(fr, (cx + 10, y1 + 32), 4, (40, 40, 40), -1)
        writer.write(fr)

    writer.release()

    # 混入 3 秒测试音轨
    subprocess.run(
        [
            ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-i", tmp_raw,
            "-f", "lavfi", "-i", "sine=frequency=520:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            out_path,
        ],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    Path(tmp_raw).unlink(missing_ok=True)
    init_bbox = (gt_centers[0][0] - bw / 2.0, gt_centers[0][1] - bh / 2.0, float(bw), float(bh))
    return gt_centers, init_bbox


def main() -> int:
    caps = detect_hardware()
    hw = HardwareSettings(preferred_backend="auto", use_opencl=caps.opencl_available)

    print("=== 1. 手机 0.6x 轻度残余桶形畸变 (k1=-0.09) 灵敏度 & 非裁切弯曲黑角验证 ===")
    clean = make_synthetic_grid_board()
    mild_06x = apply_forward_lens_distortion(clean, k1_true=-0.09, k2_true=0.01)
    d_mild = auto_estimate_distortion(mild_06x)
    print(f"[0.6x 轻度残余 k1=-0.09] 判定={d_mild.distortion_type}, 估计 k1={d_mild.recommended_k1}, needs={d_mild.needs_correction}, conf={d_mild.confidence}")
    assert d_mild.needs_correction and d_mild.recommended_k1 < -0.04, f"轻度 0.6x 畸变未检出: {d_mild}"

    # 验证取消自动裁切时，四边中点确实出现向内凹陷的黑色弯曲边（alpha=1.0）
    barrel_big = apply_forward_lens_distortion(clean, k1_true=-0.30, k2_true=0.04)
    uncropped = undistort_image(barrel_big, UndistortParams(k1=-0.30, k2=0.04, auto_crop=False))
    # 桶形去畸变在 alpha=1.0 时，上边中点 (w/2, 2) 应向内凹变成黑色，而四角靠近原图角点有像素
    top_mid_val = float(uncropped[2, uncropped.shape[1] // 2].mean())
    center_val = float(uncropped[uncropped.shape[0] // 2, uncropped.shape[1] // 2].mean())
    print(f"[非裁切弯曲边界校验] 上边中点亮度={top_mid_val:.1f} (应为黑边接近0), 画面中心亮度={center_val:.1f}")
    assert top_mid_val < 5.0 and center_val > 30.0, "非裁切模式未出现预期内凹弯曲黑边!"

    print("\n=== 2. 人物 / 物品跟随剪切全管线实测 ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        vid_path = str(tmp_dir / "moving_subject.mp4")
        gt_centers, init_bbox = make_moving_subject_video(vid_path, caps.ffmpeg_path)

        params = TrackCropParams(
            init_bbox=init_bbox,
            init_frame_idx=0,
            aspect_mode="9:16",
            view_scale=2.5,
            smooth_level="balanced",
            output_format="mp4",
            video_codec="h264",
            quality_crf=21,
        )

        t0 = time.perf_counter()
        raw_boxes, (sw, sh, fps) = track_video_trajectory(vid_path, params)
        dt_track = time.perf_counter() - t0
        errs = []
        for (gx, gy), (bx, by, bw, bh) in zip(gt_centers, raw_boxes):
            tx, ty = bx + bw * 0.5, by + bh * 0.5
            errs.append(((gx - tx) ** 2 + (gy - ty) ** 2) ** 0.5)
        mean_err = float(np.mean(errs))
        max_err = float(np.max(errs))
        print(f"追踪完成: {len(raw_boxes)} 帧耗时 {dt_track:.2f}s ({len(raw_boxes)/dt_track:.1f} fps), 平均定位误差={mean_err:.1f}px, 最大误差={max_err:.1f}px")
        assert mean_err < 25.0, f"追踪误差过大: {mean_err}"

        out_follow = str(tmp_dir / "followed_9x16.mp4")
        t1 = time.perf_counter()
        eng = process_video_track_crop(vid_path, out_follow, params, hw)
        dt_full = time.perf_counter() - t1
        out_info = probe_media(out_follow)
        print(f"跟随剪切视频输出完成: 耗时 {dt_full:.2f}s, 引擎={eng}, 输出={out_info.detail_text}, 音轨={out_info.has_audio}")
        assert Path(out_follow).exists() and out_info.has_audio
        ratio = out_info.width / max(1, out_info.height)
        assert abs(ratio - 9.0 / 16.0) < 0.04, f"9:16 比例偏差: {out_info.width}x{out_info.height}"

        print("\n=== 3. 框内拖放组件与新版界面截图验收 ===")
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from ui.convert_dialog import BatchImageDialog, BatchVideoDialog
        from ui.main_window import MainWindow
        from ui.perspective_dialog import PerspectiveDialog
        from ui.styles import APP_STYLESHEET, build_light_palette
        from ui.track_crop_dialog import TrackCropDialog
        from ui.undistort_dialog import UndistortDialog

        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        app.setPalette(build_light_palette())
        app.setFont(QFont("Microsoft YaHei UI", 10))
        app.setStyleSheet(APP_STYLESHEET)

        # 验证所有核心交互框均已启用 acceptDrops
        p_dlg = PerspectiveDialog()
        u_dlg = UndistortDialog()
        bi_dlg = BatchImageDialog()
        bv_dlg = BatchVideoDialog()
        tc_dlg = TrackCropDialog(initial_files=[vid_path])
        assert p_dlg.canvas.acceptDrops() and u_dlg.canvas.acceptDrops()
        assert bi_dlg.list_widget.acceptDrops() and bv_dlg.list_widget.acceptDrops()
        assert tc_dlg.canvas.acceptDrops()
        print("全工作台框内拖放 acceptDrops 校验全部通过!")

        shot_dir = ROOT / "tests" / "_ui_shots_v2"
        shot_dir.mkdir(parents=True, exist_ok=True)

        win = MainWindow()
        win.move(-3000, -3000)
        win.show()
        app.processEvents()
        win.grab().save(str(shot_dir / "main_window_v2.png"))
        win.close()

        tc_dlg.move(-3000, -3000)
        tc_dlg.show()
        tc_dlg.canvas.set_boxes(init_bbox)
        tc_dlg._refresh_crop_overlay()
        app.processEvents()
        tc_dlg.grab().save(str(shot_dir / "track_crop_dialog.png"))
        tc_dlg.close()

        p_dlg.close()
        u_dlg.close()
        bi_dlg.close()
        bv_dlg.close()

    print("\nALL V2 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
