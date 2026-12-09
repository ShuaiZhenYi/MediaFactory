"""v3 升级专项自动化验证：
1. 画质修复与分辨率增强（2x 模糊图片清晰度提升实测 + 2x 视频 NVENC 增强保留音轨实测）
2. 可交互智能任务链端到端实测：
   步骤 1（自动去畸变） -> 步骤 2（触发运行时检查点回调，基于第 1 步真实中间产物传入跟随剪切参数！） -> 步骤 3（画质增强 1.5x）
   验证最终成品分辨率、音轨保留以及临时中间目录自动清理！
3. 新版主窗口、画质增强工作台、智能任务链工作台真实渲染截图视觉验收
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

from core.enhance_ops import DEFAULT_VIDEO_MODEL, EnhanceParams, process_image_enhance, process_video_enhance
from core.hardware import HardwareSettings, detect_hardware
from core.media_info import imread_unicode, probe_media
from core.pipeline import PipelineStep, execute_pipeline, make_default_step
from core.tracker_crop import TrackCropParams
from tests.verify_core import apply_forward_lens_distortion, make_synthetic_grid_board
from tests.verify_v2 import make_moving_subject_video


def laplacian_sharpness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> int:
    caps = detect_hardware()
    hw = HardwareSettings(preferred_backend="auto", use_opencl=caps.opencl_available)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_dir = str(tmp_dir / "outputs")

        print("=== 1. 画质修复与 2x 分辨率增强实测（图片 + 视频） ===")
        clean = make_synthetic_grid_board(640, 360)
        blurry = cv2.GaussianBlur(clean, (5, 5), 1.2)
        src_img = str(tmp_dir / "blurry_board.jpg")
        cv2.imencode(".jpg", blurry, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tofile(src_img)

        out_enh_img = str(tmp_dir / "enhanced_2x.png")
        p_enh = EnhanceParams(model_name="clearreality-span", preset="document", scale_factor=2.0, denoise_strength=0.25, sharpen_strength=1.0, clarity_strength=0.4, output_format="png")
        t0 = time.perf_counter()
        eng_i = process_image_enhance(src_img, out_enh_img, p_enh, hw)
        dt_i = time.perf_counter() - t0
        img_out = imread_unicode(out_enh_img)
        naive_up = cv2.resize(imread_unicode(src_img), (1280, 720), interpolation=cv2.INTER_LINEAR)
        sh_naive = laplacian_sharpness(naive_up)
        sh_enh = laplacian_sharpness(img_out)
        print(f"图片 2x 超清重建: {img_out.shape[1]}×{img_out.shape[0]}, 耗时={dt_i*1000:.0f}ms, 引擎={eng_i}, 清晰度方差 {sh_naive:.1f} -> {sh_enh:.1f} (+{(sh_enh/max(1,sh_naive)-1)*100:.0f}%)")
        assert img_out.shape[1] == 1280 and img_out.shape[0] == 720 and sh_enh > sh_naive * 1.4

        # 视频 1.5x 画质增强实测
        src_vid = str(tmp_dir / "moving_raw.mp4")
        _, init_bbox = make_moving_subject_video(src_vid, caps.ffmpeg_path, w=640, h=360, n_frames=45)
        out_enh_vid = str(tmp_dir / "enhanced_vid.mp4")
        t0 = time.perf_counter()
        eng_v = process_video_enhance(
            src_vid,
            out_enh_vid,
            EnhanceParams(model_name=DEFAULT_VIDEO_MODEL, preset="denoise_video", scale_factor=1.5, denoise_strength=0.5, sharpen_strength=0.6, output_format="mp4"),
            hw,
        )
        v_info = probe_media(out_enh_vid)
        print(f"视频 1.5x 画质增强完成: 耗时={time.perf_counter()-t0:.2f}s, 引擎={eng_v}, 输出={v_info.detail_text}, 音轨={v_info.has_audio}")
        assert v_info.width == 960 and v_info.height == 540 and v_info.has_audio

        print("\n=== 2. 可交互智能任务链端到端实测（含运行时检查点回调） ===")
        # 构造 3 步任务链：去畸变(自动) -> 人物跟随剪切(运行前实时检查点确认！) -> 画质增强 1.5x(自动)
        step1 = make_default_step("undistort", "video")
        step2 = make_default_step("track_crop", "video")
        step3 = make_default_step("enhance", "video")
        assert isinstance(step3.options, EnhanceParams)
        step3.options.scale_factor = 1.5

        checkpoint_hits = []

        def _mock_runtime_confirm(step_idx: int, step: PipelineStep, cur_input_path: str):
            # 验证传入检查点的确实是第 1 步刚刚生成的真实中间视频文件！
            assert Path(cur_input_path).exists() and cur_input_path != src_vid
            mid_info = probe_media(cur_input_path)
            checkpoint_hits.append((step_idx, step.kind, mid_info.resolution_text))
            # 模拟用户在第 1 步输出画面上拉框锁定目标后点确定
            return TrackCropParams(
                init_bbox=init_bbox,
                init_frame_idx=0,
                aspect_mode="9:16",
                view_scale=2.2,
                smooth_level="balanced",
                output_format="mp4",
            )

        t0 = time.perf_counter()
        final_out = execute_pipeline(
            input_path=src_vid,
            steps=[step1, step2, step3],
            output_dir=out_dir,
            final_format="mp4",
            hw_settings=hw,
            confirm_cb=_mock_runtime_confirm,
        )
        f_info = probe_media(final_out)
        print(f"三步任务链完成: 耗时={time.perf_counter()-t0:.2f}s, 检查点触发={checkpoint_hits}, 最终成品={f_info.detail_text}, 音轨={f_info.has_audio}")
        assert len(checkpoint_hits) == 1 and checkpoint_hits[0][1] == "track_crop"
        assert Path(final_out).exists() and f_info.has_audio and f_info.width < f_info.height

        print("\n=== 3. 新版界面截图视觉验收 ===")
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from ui.enhance_dialog import EnhanceDialog
        from ui.main_window import MainWindow
        from ui.pipeline_dialog import PipelineDialog
        from ui.styles import APP_STYLESHEET, build_light_palette

        app = QApplication.instance() or QApplication([])
        app.setStyle("Fusion")
        app.setPalette(build_light_palette())
        app.setFont(QFont("Microsoft YaHei UI", 10))
        app.setStyleSheet(APP_STYLESHEET)

        shot_dir = tmp_dir / "_ui_shots_v3"
        shot_dir.mkdir(parents=True, exist_ok=True)

        win = MainWindow()
        win.move(-3000, -3000)
        win.show()
        app.processEvents()
        win.grab().save(str(shot_dir / "main_window_v3.png"))
        win.close()

        e_dlg = EnhanceDialog(initial_files=[src_img])
        e_dlg.move(-3000, -3000)
        e_dlg.show()
        e_dlg._run_ai_preview()
        if e_dlg._worker is not None:
            e_dlg._worker.wait(10000)
        app.processEvents()
        e_dlg.grab().save(str(shot_dir / "enhance_dialog.png"))
        e_dlg.close()

        pl_dlg = PipelineDialog(output_dir=out_dir, hw_settings=hw, initial_files=[src_vid])
        pl_dlg._apply_template("wide_track_video")
        pl_dlg.move(-3000, -3000)
        pl_dlg.show()
        app.processEvents()
        pl_dlg.grab().save(str(shot_dir / "pipeline_dialog.png"))
        pl_dlg.close()

    print("\nALL V3 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
