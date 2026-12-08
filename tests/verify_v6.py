"""v6 回归压测与暗黑界面视觉验收：
1. 1:1 复现用户截图分辨率 (606×1078) 36帧视频跑 Real-ESRGAN GPU AI 2x 超分 (-> 1212×2156)，
   验证 0 管道死锁、逐帧进度回调流畅推进、成品与音轨完整
2. 暗黑模式（Dark Theme）全界面渲染截图验收（主窗口 / 任务链 / 去畸变可视化定位）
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

from core.enhance_ops import EnhanceParams, process_video_enhance
from core.hardware import HardwareSettings, detect_hardware
from core.media_info import probe_media
from tests.verify_v2 import make_moving_subject_video


def main() -> int:
    caps = detect_hardware()
    hw = HardwareSettings(preferred_backend="auto", use_opencl=caps.opencl_available)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        print("=== 1. 复现 606×1078 大分辨率视频 Real-ESRGAN 2x 防死锁压测 ===")
        src_vid = str(tmp_dir / "vertical_606x1078.mp4")
        make_moving_subject_video(src_vid, caps.ffmpeg_path, w=606, h=1078, n_frames=36)
        out_vid = str(tmp_dir / "vertical_ai_2x.mp4")

        progress_ticks = []

        def _on_prog(pct: float, msg: str) -> None:
            progress_ticks.append((round(pct, 1), msg))

        t0 = time.perf_counter()
        eng = process_video_enhance(
            src_vid,
            out_vid,
            EnhanceParams(model_name="realesr-animevideov3", scale_factor=2.0, ai_blend=1.0, output_format="mp4"),
            hw,
            progress_cb=_on_prog,
        )
        dt = time.perf_counter() - t0
        info = probe_media(out_vid)
        print(f"压测完成! 耗时={dt:.2f}s ({36/dt:.1f} fps), 引擎={eng}, 输出={info.detail_text}, 音轨={info.has_audio}, 进度刷新次数={len(progress_ticks)}")
        assert info.width == 1212 and info.height == 2156 and info.has_audio
        assert len(progress_ticks) >= 5, f"逐帧进度刷新过少: {progress_ticks}"

        print("\n=== 2. 暗黑模式（Dark Theme）三界面真实截图验收 ===")
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.pipeline_dialog import PipelineDialog
        from ui.styles import apply_theme
        from ui.undistort_dialog import UndistortDialog

        app = QApplication.instance() or QApplication([])
        app.setFont(QFont("Microsoft YaHei UI", 10))
        apply_theme(app, "dark", persist=False)

        shot_dir = ROOT / "tests" / "_ui_shots_v6"
        shot_dir.mkdir(parents=True, exist_ok=True)

        win = MainWindow()
        win.move(-3000, -3000)
        win.show()
        app.processEvents()
        win.grab().save(str(shot_dir / "dark_main.png"))
        win.close()

        pl = PipelineDialog(output_dir=str(tmp_dir), hw_settings=hw, initial_files=[src_vid])
        pl._apply_template("wide_track_video")
        pl.move(-3000, -3000)
        pl.show()
        app.processEvents()
        pl.grab().save(str(shot_dir / "dark_pipeline.png"))
        pl.close()

        # 准备一张样本图展示暗黑模式去畸变与可视化定位器
        sample_img = np.full((720, 720, 3), (45, 65, 50), dtype=np.uint8)
        cv2.rectangle(sample_img, (40, 40), (680, 680), (190, 160, 110), 8)
        sample_p = str(tmp_dir / "sample_720.png")
        cv2.imencode(".png", sample_img)[1].tofile(sample_p)

        ud = UndistortDialog(initial_files=[sample_p])
        ud.move(-3000, -3000)
        ud.show()
        if ud._worker is not None:
            ud._worker.wait(4000)
        ud.chk_cropped_mode.setChecked(True)
        ud.orig_w_spin.setValue(1080)
        ud.orig_h_spin.setValue(720)
        ud.crop_origin_widget.set_geometry_spec(1080, 720, 720, 720, off_x=360, off_y=0, emit=True)
        app.processEvents()
        ud.grab().save(str(shot_dir / "dark_undistort.png"))
        ud.close()

    print("\nALL V6 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
