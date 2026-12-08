"""v7 全阶光学去畸变、3D 移轴扶正、Panini 体积修复与画线标定量化实测。"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.undistort import (
    UndistortParams,
    _rotation_matrix_3d,
    auto_estimate_upright,
    build_camera_matrix,
    build_undistort_maps,
    solve_distortion_from_user_lines,
    undistort_image,
)
from tests.verify_core import apply_forward_lens_distortion, make_synthetic_grid_board


def main() -> int:
    print("=== 1. 画线亚像素标定求解器实测（含四角胡须畸变 k1=-0.38, k2=0.16, k3=-0.03） ===")
    w, h = 1280, 720
    f = float(max(w, h))
    cx, cy = w * 0.5, h * 0.5
    k1_t, k2_t, k3_t = -0.38, 0.16, -0.03

    def forward_pt(x_u, y_u):
        xn, yn = (x_u - cx) / f, (y_u - cy) / f
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1_t * r2 + k2_t * (r2 ** 2) + k3_t * (r2 ** 3)
        return (xn * rad * f + cx, yn * rad * f + cy)

    # 模拟用户在两条外围直边（顶边 y=90 和右边 x=1140）上各点 3 个点（头、中、尾）
    line1 = [forward_pt(140, 90), forward_pt(640, 90), forward_pt(1140, 90)]
    line2 = [forward_pt(1140, 80), forward_pt(1140, 360), forward_pt(1140, 640)]
    line3 = [forward_pt(140, 630), forward_pt(640, 630), forward_pt(1140, 630)]

    ek1, ek2, ek3, rms_px = solve_distortion_from_user_lines((h, w), [line1, line2, line3])
    print(f"真实 (k1,k2,k3)=({k1_t}, {k2_t}, {k3_t}) -> 反解=({ek1}, {ek2}, {ek3}), 亚像素直线残差={rms_px:.2f} px")
    assert rms_px < 0.6 and abs(ek1 - k1_t) < 0.08, f"画线反解精度不足: rms={rms_px}, ek1={ek1}"

    print("\n=== 2. Auto-Upright 3D 移轴自动扶正实测（模拟 11° 仰拍梯形 + 3.5° 歪斜） ===")
    clean = make_synthetic_grid_board(1280, 720)
    K = build_camera_matrix(1280, 720)
    # 施加真实 3D 相机仰拍 + 倾斜变换
    R_tilt = _rotation_matrix_3d(pitch_deg=11.0, yaw_deg=0.0, roll_deg=-3.5)
    H_tilt = K @ R_tilt @ np.linalg.inv(K)
    tilted = cv2.warpPerspective(clean, H_tilt, (1280, 720), borderMode=cv2.BORDER_REPLICATE)

    up = auto_estimate_upright(tilted)
    print(f"自动移轴诊断: pitch={up.pitch_deg:+.1f}° (期望约 -11.0°), roll={up.roll_deg:+.1f}° (期望约 +3.5°), 竖线={up.vertical_line_count}条")
    print("说明:", up.reason)
    assert abs(up.pitch_deg - (-11.0)) < 3.0 and abs(up.roll_deg - 3.5) < 2.0, f"自动移轴角度偏差过大: {up}"

    fixed_up = undistort_image(tilted, UndistortParams(pitch_deg=up.pitch_deg, roll_deg=up.roll_deg, auto_crop=True))
    black_ratio = float(np.mean(fixed_up.max(axis=2) < 5))
    print(f"移轴扶正并自动裁黑角输出: {fixed_up.shape[1]}×{fixed_up.shape[0]}, 黑色像素占比={black_ratio*100:.2f}%")
    assert black_ratio < 0.02

    print("\n=== 3. 帕尼尼广角体积防拉肥 (Panini) 几何性质实测（竖线保直 + 边缘收敛） ===")
    # 检验单次融合映射表同时开启 k1=-0.28 + pitch=-6° + volume_fix=0.65
    p_panini = UndistortParams(k1=-0.28, k2=0.05, k3=-0.01, pitch_deg=-6.0, volume_fix=0.65, auto_crop=True)
    mx, my, _, _, _ = build_undistort_maps((720, 1280), p_panini)
    assert mx.shape == (720, 1280) and np.all(np.isfinite(mx)) and np.all(np.isfinite(my))
    # 单独验证纯 Panini (volume_fix=0.70) 下，输出图右侧 x=1150 一整列映射回原图的 x 坐标保持恒定（竖线绝对不弯曲！）
    mx_p, _, _, _, _ = build_undistort_maps((720, 1280), UndistortParams(volume_fix=0.70, auto_crop=True))
    col_x = mx_p[100:620, 1150]
    col_std = float(np.std(col_x))
    print(f"Panini 广角防拉肥 (0.70) 边缘竖线直线度 std={col_std:.4f} px (0.0000 表示竖线 100% 笔直！)")
    assert col_std < 0.05, f"Panini 破坏了竖直线垂直性: std={col_std}"

    print("\n=== 4. 暗黑模式新版全阶去畸变工作台截图视觉验收 ===")
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from ui.styles import apply_theme
    from ui.undistort_dialog import UndistortDialog

    app = QApplication.instance() or QApplication([])
    app.setFont(QFont("Microsoft YaHei UI", 10))
    apply_theme(app, "dark", persist=False)

    shot_dir = ROOT / "tests" / "_ui_shots_v7"
    shot_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        p_tilt = str(Path(tmp) / "tilted_building.png")
        cv2.imencode(".png", tilted)[1].tofile(p_tilt)

        dlg = UndistortDialog(initial_files=[p_tilt])
        dlg.move(-3000, -3000)
        dlg.show()
        if dlg._worker is not None:
            dlg._worker.wait(4000)
        dlg._on_upright_done(up)
        dlg._updating_controls = True
        dlg._set_pair(dlg.vol_slider, dlg.vol_spin, 0.35, 100.0)
        dlg._updating_controls = False
        dlg._refresh_preview()
        app.processEvents()
        dlg.grab().save(str(shot_dir / "undistort_pro_v7.png"))
        dlg.close()

    print("\nALL V7 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
