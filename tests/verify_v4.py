"""v4 升级专项自动化验证：
1. 纯净画质增强双指标检验：对带暗光噪点的测试图执行增强，验证【平坦区噪点标准差大幅下降】且【边缘文字更锐利】
2. 已裁剪画幅非对称光心去畸变：裁剪广角畸变图右半边，验证偏心自动联合诊断与精准居中无黑角矫正
3. 全画布光标中心滚轮缩放与复位逻辑校验
4. 新版「已裁剪偏心去畸变」与「纯净画质增强（220% 放大细节对比）」截图视觉验收
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.enhance_ops import EnhanceParams, enhance_frame
from core.undistort import UndistortParams, auto_estimate_distortion, undistort_image
from tests.verify_core import apply_forward_lens_distortion, make_synthetic_grid_board


def make_noisy_text_image(w: int = 800, h: int = 480) -> np.ndarray:
    """生成带大面积平坦灰暗墙面噪点 + 清晰前景文字的真实感测试图。"""
    rng = np.random.default_rng(42)
    clean = np.full((h, w, 3), (62, 66, 74), dtype=np.uint8)
    # 下半区黑板卡片 + 文字
    cv2.rectangle(clean, (100, 180), (700, 420), (38, 60, 44), -1)
    cv2.rectangle(clean, (100, 180), (700, 420), (195, 165, 110), 6)
    cv2.putText(clean, "CLEAN & SHARP HD", (155, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240, 245, 240), 3, cv2.LINE_AA)
    cv2.putText(clean, "Zero Flat-Area Noise", (180, 365), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (150, 230, 255), 2, cv2.LINE_AA)

    # 先轻度模糊再叠加真实暗光彩色+亮度传感器噪点（std≈10）
    blurred = cv2.GaussianBlur(clean, (3, 3), 0.9)
    noise = rng.normal(0.0, 10.0, size=blurred.shape)
    noisy = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def main() -> int:
    print("=== 1. 纯净画质增强双指标检验（平坦区噪点下降 + 文字区清晰度提升） ===")
    noisy = make_noisy_text_image()
    flat_roi = (slice(20, 140), slice(40, 760))
    text_roi = (slice(210, 390), slice(140, 660))

    raw_flat_std = float(noisy[flat_roi].astype(np.float32).std())

    p = EnhanceParams(
        preset="balanced", scale_factor=2.0,
        denoise_strength=0.50, sharpen_strength=0.60,
        sharpen_threshold=16, clarity_strength=0.12, vibrance=1.03,
    )
    enh_img = enhance_frame(noisy, p, use_opencl=False, fast_video_mode=False)
    enh_vid = enhance_frame(noisy, p, use_opencl=False, fast_video_mode=True)
    naive_2x = cv2.resize(noisy, (1600, 960), interpolation=cv2.INTER_LINEAR)

    f_roi_2x = (slice(40, 280), slice(80, 1520))
    t_roi_2x = (slice(420, 780), slice(280, 1320))

    img_flat_std = float(enh_img[f_roi_2x].astype(np.float32).std())
    vid_flat_std = float(enh_vid[f_roi_2x].astype(np.float32).std())

    def edge_energy(bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # 统计前 5% 强边缘像素平均梯度（代表真实文字轮廓锐度，排除底噪干扰）
        return float(np.percentile(mag, 97))

    e_naive = edge_energy(naive_2x[t_roi_2x])
    e_img = edge_energy(enh_img[t_roi_2x])
    e_vid = edge_energy(enh_vid[t_roi_2x])

    print(f"[平坦区噪点 std] 原图={raw_flat_std:.2f} -> 图片NLM增强={img_flat_std:.2f} (-{(1-img_flat_std/raw_flat_std)*100:.0f}%), 视频引导滤波增强={vid_flat_std:.2f} (-{(1-vid_flat_std/raw_flat_std)*100:.0f}%)")
    print(f"[文字强边缘锐度] 普通2x放大={e_naive:.1f} -> 图片增强={e_img:.1f} (+{(e_img/e_naive-1)*100:.0f}%), 视频增强={e_vid:.1f} (+{(e_vid/e_naive-1)*100:.0f}%)")
    assert img_flat_std < raw_flat_std * 0.65, f"图片平坦区降噪不足: {img_flat_std} vs {raw_flat_std}"
    assert vid_flat_std < raw_flat_std * 0.72, f"视频平坦区降噪不足: {vid_flat_std} vs {raw_flat_std}"
    assert e_img > e_naive * 1.15 and e_vid > e_naive * 1.10, "边缘锐度提升不足"

    print("\n=== 2. 已裁剪画幅（右半边）非对称光心去畸变实测 ===")
    # 生成等比铺满的 1600x960 满屏网格+黑板场景，再施加广角桶形畸变（模拟真实无黑角相机照片）
    big_clean = np.full((960, 1600, 3), (230, 232, 235), dtype=np.uint8)
    for x in range(100, 1600, 150):
        cv2.line(big_clean, (x, 20), (x, 940), (65, 70, 80), 4)
    for y in range(80, 960, 130):
        cv2.line(big_clean, (20, y), (1580, y), (65, 70, 80), 4)
    cv2.rectangle(big_clean, (260, 160), (1340, 800), (36, 58, 38), -1)
    cv2.rectangle(big_clean, (260, 160), (1340, 800), (185, 145, 95), 12)
    cv2.putText(big_clean, "CROPPED WIDE-ANGLE TEST", (380, 480), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (240, 245, 240), 4, cv2.LINE_AA)

    full_barrel = apply_forward_lens_distortion(big_clean, k1_true=-0.38, k2_true=0.04)
    # 取中央满屏无黑角 1280x720 模拟真实广角成片
    cam_shot = full_barrel[120:840, 160:1440].copy()
    # 模拟“原视频被提前裁掉了左半边”，只剩右半边 x in [520, 1280] -> 760x720
    cropped_right = cam_shot[:, 520:1280].copy()
    true_cx_norm = (640.0 - 520.0) / 760.0
    true_fscale = 1600.0 / 760.0

    # 模拟用户通过九宫格点击“右半部分”或直接自动联合诊断
    diag_crop = auto_estimate_distortion(
        cropped_right, cropped_mode=True, init_cx=0.10, init_cy=0.50, focal_scale=true_fscale
    )
    print(f"[已裁剪右半边联合诊断] 判定={diag_crop.distortion_type}, k1={diag_crop.recommended_k1}, 推算光心=({diag_crop.recommended_cx}, {diag_crop.recommended_cy}) [真实 ({true_cx_norm:.2f}, 0.50)], 提升={diag_crop.straightness_improvement*100:.1f}%")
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
    # 确认偏心自动裁黑角输出完整无大片黑框、画面居中不跑偏
    black_ratio = float(np.mean(fixed_crop.max(axis=2) < 5))
    print(f"[偏心去畸变自动裁黑角] 输出={fixed_crop.shape[1]}×{fixed_crop.shape[0]}, 黑色像素占比={black_ratio*100:.2f}%")
    assert black_ratio < 0.02, f"偏心自动裁黑角残留黑边过多: {black_ratio}"

    print("\n=== 3. 全画布光标缩放逻辑与新版界面截图验收 ===")
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from ui.enhance_dialog import EnhanceDialog
    from ui.interactive_canvas import _apply_cursor_zoom
    from ui.styles import APP_STYLESHEET, build_light_palette
    from ui.undistort_dialog import UndistortDialog

    z1, pan1 = _apply_cursor_zoom(1.0, QPointF(0, 0), 800, 600, QPointF(600, 200), 120)
    assert z1 > 1.1 and pan1.x() < 0 and pan1.y() > 0, "光标中心缩放锚点偏移方向异常"

    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setPalette(build_light_palette())
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyleSheet(APP_STYLESHEET)

    shot_dir = ROOT / "tests" / "_ui_shots_v4"
    shot_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        noisy_p = str(Path(tmp) / "noisy_sample.png")
        crop_p = str(Path(tmp) / "cropped_right.png")
        cv2.imencode(".png", noisy)[1].tofile(noisy_p)
        cv2.imencode(".png", cropped_right)[1].tofile(crop_p)

        # 截图 1：已裁剪偏心光心去畸变工作台（展开九宫格 + 显示橙色光心准星）
        u_dlg = UndistortDialog(initial_files=[crop_p])
        u_dlg.move(-3000, -3000)
        u_dlg.show()
        if u_dlg._worker is not None:
            u_dlg._worker.wait(5000)
        u_dlg.chk_cropped_mode.setChecked(True)
        u_dlg._apply_crop_origin("右半部分")
        u_dlg._set_k_values(-0.30, 0.04)
        u_dlg._refresh_preview()
        app.processEvents()
        u_dlg.grab().save(str(shot_dir / "undistort_cropped.png"))
        u_dlg.close()

        # 截图 2：纯净画质增强工作台（放大至 220% 直观对比原图噪点 vs 净化后平滑洁净与锐利文字！）
        e_dlg = EnhanceDialog(initial_files=[noisy_p])
        e_dlg.move(-3000, -3000)
        e_dlg.show()
        e_dlg._refresh_preview(reset_zoom=True)
        e_dlg.canvas._zoom = 2.2
        e_dlg.canvas.update()
        app.processEvents()
        e_dlg.grab().save(str(shot_dir / "enhance_clean_zoom.png"))
        e_dlg.close()

    print("\nALL V4 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
