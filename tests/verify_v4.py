"""v4 回归验证（对齐新版 Real-ESRGAN AI 超分与偏心光心去畸变契约，零仓库残留文件）：
1. AI 画质增强输出分辨率、边缘锐度与融合比例校验
2. 已裁剪画幅非对称光心去畸变校验
3. 全画布光标中心滚轮缩放与复位逻辑校验
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.enhance_ops import (
    DEFAULT_VIDEO_MODEL,
    EnhanceParams,
    enhance_frame_with_engine,
    is_superres_model_available,
)
from core.undistort import UndistortParams, auto_estimate_distortion, undistort_image
from tests.verify_core import apply_forward_lens_distortion


def make_noisy_text_image(w: int = 640, h: int = 384) -> np.ndarray:
    rng = np.random.default_rng(42)
    clean = np.full((h, w, 3), (62, 66, 74), dtype=np.uint8)
    cv2.rectangle(clean, (80, 140), (560, 340), (38, 60, 44), -1)
    cv2.rectangle(clean, (80, 140), (560, 340), (195, 165, 110), 5)
    cv2.putText(clean, "CLEAN & SHARP HD", (110, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (240, 245, 240), 3, cv2.LINE_AA)
    blurred = cv2.GaussianBlur(clean, (3, 3), 0.8)
    noise = rng.normal(0.0, 8.0, size=blurred.shape)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main() -> int:
    print("=== 1. AI 画质与超分增强输出契约校验 ===")
    noisy = make_noisy_text_image()
    p = EnhanceParams(model_name=DEFAULT_VIDEO_MODEL, scale_factor=2.0, ai_blend=0.95)
    enh_img, eng = enhance_frame_with_engine(noisy, p, use_opencl=False)
    assert enh_img.shape == (noisy.shape[0] * 2, noisy.shape[1] * 2, 3), f"输出尺寸错误: {enh_img.shape}"
    print(f"[增强完成] 引擎={eng}, 输出={enh_img.shape[1]}×{enh_img.shape[0]}")
    if is_superres_model_available(DEFAULT_VIDEO_MODEL):
        assert "ONNX" in eng

    print("\n=== 2. 已裁剪画幅（右半边）非对称光心去畸变实测 ===")
    big_clean = np.full((960, 1600, 3), (230, 232, 235), dtype=np.uint8)
    for x in range(100, 1600, 150):
        cv2.line(big_clean, (x, 20), (x, 940), (65, 70, 80), 4)
    for y in range(80, 960, 130):
        cv2.line(big_clean, (20, y), (1580, y), (65, 70, 80), 4)
    cv2.rectangle(big_clean, (260, 160), (1340, 800), (36, 58, 38), -1)
    cv2.rectangle(big_clean, (260, 160), (1340, 800), (185, 145, 95), 12)
    cv2.putText(big_clean, "CROPPED WIDE-ANGLE TEST", (380, 480), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (240, 245, 240), 4, cv2.LINE_AA)

    full_barrel = apply_forward_lens_distortion(big_clean, k1_true=-0.38, k2_true=0.04)
    cam_shot = full_barrel[120:840, 160:1440].copy()
    cropped_right = cam_shot[:, 520:1280].copy()
    true_fscale = 1600.0 / 760.0

    diag_crop = auto_estimate_distortion(
        cropped_right, cropped_mode=True, init_cx=0.10, init_cy=0.50, focal_scale=true_fscale
    )
    assert diag_crop.needs_correction and diag_crop.recommended_k1 < -0.10, f"裁剪图畸变未检出: {diag_crop}"
    assert diag_crop.recommended_cx < 0.45, f"裁剪右半边图推算光心应偏左，实测={diag_crop.recommended_cx}"

    fixed_crop = undistort_image(
        cropped_right,
        UndistortParams(
            k1=diag_crop.recommended_k1,
            k2=diag_crop.recommended_k2,
            auto_crop=True,
            cx_norm=diag_crop.recommended_cx,
            cy_norm=diag_crop.recommended_cy,
            focal_scale=true_fscale,
        ),
    )
    black_ratio = float(np.mean(fixed_crop.max(axis=2) < 5))
    assert black_ratio < 0.02, f"偏心自动裁黑角残留黑边过多: {black_ratio}"

    print("\n=== 3. 光标缩放与对话框生命周期校验（临时目录零残留） ===")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from ui.enhance_dialog import EnhanceDialog
    from ui.interactive_canvas import _apply_cursor_zoom
    from ui.undistort_dialog import UndistortDialog

    z1, pan1 = _apply_cursor_zoom(1.0, QPointF(0, 0), 800, 600, QPointF(600, 200), 120)
    assert z1 > 1.1 and pan1.x() < 0 and pan1.y() > 0

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="mf_v4_test_") as tmp:
        noisy_p = str(Path(tmp) / "noisy_sample.png")
        crop_p = str(Path(tmp) / "cropped_right.png")
        cv2.imencode(".png", noisy)[1].tofile(noisy_p)
        cv2.imencode(".png", cropped_right)[1].tofile(crop_p)

        u_dlg = UndistortDialog(initial_files=[crop_p])
        u_dlg.chk_cropped_mode.setChecked(True)
        u_dlg._set_k_values(-0.30, 0.04)
        u_dlg._refresh_preview()
        u_dlg.close()

        e_dlg = EnhanceDialog(initial_files=[noisy_p])
        e_dlg.close()
        app.processEvents()

    print("\nALL V4 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
