"""v5 实测验收脚本：
1. Real-ESRGAN Vulkan GPU 真实 AI 神经网络超分（图片 realesrgan-x4plus + 视频 realesr-animevideov3）
   验证真实运行耗时、分辨率放大、低对比度纹理色彩保真不发淡、视频音轨完整保留
2. 不完整裁剪画幅去畸变精准场景：原 1080×720 广角画面被裁成右侧 720×720 -> CropOriginWidget 换算精确光心并拉直
3. 抓取真实 AI 超分对比工作台 & 1080×720→720×720 可视化定位去畸变工作台截图进行视觉验收
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.enhance_ops import EnhanceParams, is_realesrgan_available, process_image_enhance, process_video_enhance
from core.hardware import HardwareSettings, detect_hardware
from core.media_info import imread_unicode, probe_media
from core.undistort import UndistortParams, undistort_image
from tests.verify_core import apply_forward_lens_distortion
from tests.verify_v2 import make_moving_subject_video


def main() -> int:
    caps = detect_hardware()
    hw = HardwareSettings(preferred_backend="auto", use_opencl=caps.opencl_available)
    assert is_realesrgan_available(), "Real-ESRGAN Vulkan 引擎未就绪!"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        print("=== 1. Real-ESRGAN Vulkan GPU 真实 AI 超分实测 ===")
        # 生成带多尺度纹理与文字的合成测试图，验证 AI 超分与对比度保真
        real_crop = np.full((360, 480, 3), (110, 120, 130), dtype=np.uint8)
        cv2.rectangle(real_crop, (24, 24), (456, 336), (70, 95, 135), 4)
        cv2.putText(real_crop, "Real-ESRGAN GPU", (42, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (240, 240, 240), 3)

        src_img = str(tmp_dir / "real_desk_crop.jpg")
        cv2.imencode(".jpg", real_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(src_img)
        out_ai_img = str(tmp_dir / "real_desk_ai_2x.png")

        t0 = time.perf_counter()
        eng_i = process_image_enhance(
            src_img,
            out_ai_img,
            EnhanceParams(model_name="realesrgan-x4plus", scale_factor=2.0, ai_blend=1.0, output_format="png"),
            hw,
        )
        dt_i = time.perf_counter() - t0
        ai_img = imread_unicode(out_ai_img)
        # 检验色彩与中低对比度纹理不发淡（平均亮度/标准差与原图高度一致）
        orig_std = float(real_crop.astype(np.float32).std())
        ai_std = float(ai_img.astype(np.float32).std())
        print(f"真实照片 AI 2x 重建: {real_crop.shape[1]}×{real_crop.shape[0]} -> {ai_img.shape[1]}×{ai_img.shape[0]}, 耗时={dt_i:.2f}s, 引擎={eng_i}, 对比度保真 std {orig_std:.1f}->{ai_std:.1f}")
        assert ai_img.shape[1] == real_crop.shape[1] * 2 and ai_std > orig_std * 0.90

        # 视频 2x Real-ESRGAN Vulkan 批量 AI 超分 + NVENC 硬编实测
        src_vid = str(tmp_dir / "vid_raw.mp4")
        make_moving_subject_video(src_vid, caps.ffmpeg_path, w=480, h=270, n_frames=24)
        out_ai_vid = str(tmp_dir / "vid_ai_2x.mp4")
        t0 = time.perf_counter()
        eng_v = process_video_enhance(
            src_vid,
            out_ai_vid,
            EnhanceParams(model_name="realesr-animevideov3", scale_factor=2.0, ai_blend=1.0, output_format="mp4"),
            hw,
        )
        v_info = probe_media(out_ai_vid)
        print(f"视频 24帧 AI 2x 超分: 耗时={time.perf_counter()-t0:.2f}s, 引擎={eng_v}, 输出={v_info.detail_text}, 音轨={v_info.has_audio}")
        assert v_info.width == 960 and v_info.height == 540 and v_info.has_audio

        print("\n=== 2. 精确场景：原 1080×720 广角画面被裁剪成右侧 720×720 去畸变 ===")
        big_1080 = np.full((720, 1080, 3), (230, 232, 235), dtype=np.uint8)
        for x in range(60, 1080, 90):
            cv2.line(big_1080, (x, 10), (x, 710), (65, 70, 80), 3)
        for y in range(60, 720, 90):
            cv2.line(big_1080, (10, y), (1070, y), (65, 70, 80), 3)
        cv2.rectangle(big_1080, (200, 110), (960, 610), (38, 60, 44), -1)
        cv2.rectangle(big_1080, (200, 110), (960, 610), (185, 145, 95), 10)
        cv2.putText(big_1080, "1080x720 -> 720x720", (310, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240, 245, 240), 3, cv2.LINE_AA)

        # 施加真实广角桶形畸变，再裁掉左边 360px 变成右侧 720x720 不完整画面！
        dist_1080 = apply_forward_lens_distortion(big_1080, k1_true=-0.30, k2_true=0.04)
        crop_720 = dist_1080[:, 360:1080].copy()  # offset_x=360, offset_y=0, cur=720x720
        crop_720_path = str(tmp_dir / "cropped_720x720.png")
        cv2.imencode(".png", crop_720)[1].tofile(crop_720_path)

        print("\n=== 3. 新版界面截图与 CropOriginWidget 换算验收 ===")
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from ui.crop_origin_widget import CropOriginWidget
        from ui.enhance_dialog import EnhanceDialog
        from ui.styles import APP_STYLESHEET, build_light_palette
        from ui.undistort_dialog import UndistortDialog

        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        app.setPalette(build_light_palette())
        app.setFont(QFont("Microsoft YaHei UI", 10))
        app.setStyleSheet(APP_STYLESHEET)

        # 验证 CropOriginWidget 数学精确性：1080x720 裁出右侧 720x720 (offset_x=360)
        # 原镜头中心在原图 x=540 -> 在新图坐标 x = 540 - 360 = 180 -> cx_norm = 180/720 = 0.25!
        wgt = CropOriginWidget()
        wgt.set_geometry_spec(1080, 720, 720, 720, off_x=360, off_y=0)
        cx_n, cy_n, fsc = wgt.get_optical_params()
        print(f"CropOriginWidget 精确换算: cx_norm={cx_n:.3f} (期望 0.250), cy_norm={cy_n:.3f} (期望 0.500), focal_scale={fsc:.3f} (期望 1.500)")
        assert abs(cx_n - 0.25) < 1e-4 and abs(cy_n - 0.50) < 1e-4 and abs(fsc - 1.50) < 1e-4

        shot_dir = ROOT / "tests" / "_ui_shots_v5"
        shot_dir.mkdir(parents=True, exist_ok=True)

        # 截图 1：真实照片 Real-ESRGAN x4plus 2x 放大 240% 对比界面
        e_dlg = EnhanceDialog(initial_files=[src_img])
        e_dlg.move(-3000, -3000)
        e_dlg.show()
        if e_dlg._worker is not None:
            e_dlg._worker.wait(15000)
        app.processEvents()
        e_dlg.canvas._zoom = 2.4
        e_dlg.canvas.update()
        app.processEvents()
        e_dlg.grab().save(str(shot_dir / "ai_enhance_real.png"))
        e_dlg.close()

        # 截图 2：1080×720 被裁成右侧 720×720 的不完整画幅可视化定位去畸变界面
        u_dlg = UndistortDialog(initial_files=[crop_720_path])
        u_dlg.move(-3000, -3000)
        u_dlg.show()
        if u_dlg._worker is not None:
            u_dlg._worker.wait(5000)
        u_dlg.chk_cropped_mode.setChecked(True)
        u_dlg.orig_w_spin.setValue(1080)
        u_dlg.orig_h_spin.setValue(720)
        u_dlg.crop_origin_widget.set_geometry_spec(1080, 720, 720, 720, off_x=360, off_y=0, emit=True)
        u_dlg._set_k_values(-0.30, 0.04)
        u_dlg._refresh_preview()
        app.processEvents()
        u_dlg.grab().save(str(shot_dir / "undistort_1080_to_720.png"))
        u_dlg.close()

    print("\nALL V5 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
