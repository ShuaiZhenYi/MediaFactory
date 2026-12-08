"""v9 专项验收：任务链图片/视频防错派修复 + 跟随剪切超平稳云台 + 离开镜头全画面重捕获。"""

from __future__ import annotations

import math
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

from core.hardware import HardwareSettings
from core.media_info import imread_unicode
from core.pipeline import build_preset_template, execute_pipeline, make_default_step
from core.tracker_crop import (
    TrackCropParams,
    process_video_track_crop,
    smooth_crop_trajectory_float,
    track_video_trajectory_with_status,
)


def test_pipeline_image_with_video_template() -> None:
    """精确复现用户截图里的 BUG：视频模板第 1 步是 VideoProcessOptions，拖入 JPG 图片执行任务链。"""
    tmp = Path(tempfile.mkdtemp(prefix="mf_v9_pipe_"))
    src_jpg = tmp / "sample_中文_test.jpg"
    # 造一张清晰带直线的彩色测试图
    img = np.full((360, 480, 3), 230, dtype=np.uint8)
    cv2.rectangle(img, (60, 50), (420, 310), (40, 120, 210), 6)
    cv2.circle(img, (240, 180), 65, (60, 180, 90), -1)
    from core.media_info import imwrite_unicode
    imwrite_unicode(str(src_jpg), img, quality=92)

    # 故意使用视频模板的第 1 步 (VideoProcessOptions) + 第 2 步 (EnhanceParams) 跑图片！
    s1 = make_default_step("undistort", "video")
    s2 = make_default_step("enhance", "video")
    step_logs = []

    def _on_status(idx: int, tag: str, detail: str) -> None:
        if tag == "已完成":
            step_logs.append((idx, detail))

    out_path = execute_pipeline(
        input_path=str(src_jpg),
        steps=[s1, s2],
        output_dir=str(tmp / "out"),
        final_format="jpg",
        hw_settings=HardwareSettings(use_opencl=True),
        status_cb=_on_status,
    )
    out_img = imread_unicode(out_path)
    assert out_img is not None and out_img.shape[0] >= 600 and out_img.shape[1] >= 800
    assert "NVENC" not in step_logs[0][1], f"图片第 1 步仍错误走了视频编码器: {step_logs[0]}"
    print(f"[PASS] 1. 任务链图片防错派修复通过！步骤日志={step_logs}, 成品={out_img.shape[1]}x{out_img.shape[0]}")


def test_gimbal_deadband_stability() -> None:
    """验证云台死区 + 双阶零相位平滑对原地微颤的抑制能力。"""
    n = 150
    rng = np.random.default_rng(42)
    # 模拟人物在原地高频晃动 ±15px（呼吸/转头）
    raw_boxes = [
        (560.0 + float(14.0 * math.sin(i * 0.45) + rng.normal(0, 4.0)),
         280.0 + float(10.0 * math.cos(i * 0.35) + rng.normal(0, 3.0)),
         140.0, 200.0)
        for i in range(n)
    ]
    jitters = {}
    for lvl in ("tight", "balanced", "cinematic", "tripod"):
        p = TrackCropParams(init_bbox=raw_boxes[0], aspect_mode="9:16", smooth_level=lvl)
        crops, _ = smooth_crop_trajectory_float(raw_boxes, 1280, 720, p, fps=30.0)
        xs = np.array([c[0] for c in crops])
        # 帧间移动速度标准差越小越稳
        vel_std = float(np.std(np.diff(xs)))
        ptp = float(np.ptp(xs))
        jitters[lvl] = (round(vel_std, 3), round(ptp, 2))
    print(f"[PASS] 2. 云台平滑度对比 (帧间速度std / 总漂移px): {jitters}")
    assert jitters["tripod"][1] < 2.0, f"三脚架死区模式下原地微晃漂移过大: {jitters['tripod']}"
    assert jitters["cinematic"][0] < jitters["tight"][0] * 0.25


def test_out_of_frame_reacquisition() -> None:
    """构造目标彻底离开镜头 1.3s 后从画面另一侧重新走回来的视频，验证停稳 + 全画面重捕获！"""
    tmp = Path(tempfile.mkdtemp(prefix="mf_v9_reacq_"))
    vid_path = tmp / "leave_and_return.mp4"
    out_path = tmp / "leave_and_return_out.mp4"
    W, H, FPS, N = 960, 540, 30, 120

    # 造一个有独特纹理色彩的目标卡片（90x110）
    rng = np.random.default_rng(7)
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    # 柔和纹理背景
    bg[:, :, 0] = 65
    bg[:, :, 1] = 72
    bg[:, :, 2] = 80
    for gx in range(0, W, 48):
        cv2.line(bg, (gx, 0), (gx, H), (82, 88, 96), 1)
    for gy in range(0, H, 48):
        cv2.line(bg, (0, gy), (W, gy), (82, 88, 96), 1)

    # 独特主角块（红橙衣+青色徽章+黑色条纹，模拟真实人物/物体外观）
    tw, th = 96, 120
    obj = np.zeros((th, tw, 3), dtype=np.uint8)
    obj[:, :] = (40, 90, 230)
    cv2.circle(obj, (tw // 2, 34), 22, (200, 220, 245), -1)  # 头部
    cv2.rectangle(obj, (18, 62), (tw - 18, 98), (220, 190, 40), -1)  # 胸前图案
    cv2.line(obj, (12, 62), (tw - 12, 110), (20, 20, 20), 4)

    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gt_pos = {}
    for i in range(N):
        fr = bg.copy()
        if i < 28:
            # 阶段 1：目标从左侧 x=210 向左移出画面
            cx = 210 - i * 8
            cy = 270
            gt_pos[i] = (cx, cy)
            x1, y1 = int(cx - tw // 2), int(cy - th // 2)
            sx1, sy1 = max(0, x1), max(0, y1)
            sx2, sy2 = min(W, x1 + tw), min(H, y1 + th)
            if sx2 > sx1 and sy2 > sy1:
                fr[sy1:sy2, sx1:sx2] = obj[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1]
        elif i < 70:
            # 阶段 2（1.4 秒）：目标彻底离开镜头范围，完全不在画面中！
            pass
        else:
            # 阶段 3：目标突然从画面另一侧（右侧 x=760）重新走回镜头并向左移动！
            cx = 760 - (i - 70) * 3
            cy = 260
            gt_pos[i] = (cx, cy)
            x1, y1 = int(cx - tw // 2), int(cy - th // 2)
            fr[y1 : y1 + th, x1 : x1 + tw] = obj
        writer.write(fr)
    writer.release()

    init_box = (210.0 - tw * 0.5, 270.0 - th * 0.5, float(tw), float(th))
    params = TrackCropParams(
        init_bbox=init_box,
        aspect_mode="9:16",
        smooth_level="cinematic",
        enable_redetect=True,
    )
    t0 = time.perf_counter()
    boxes, lost_flags, report, (sw, sh, fps) = track_video_trajectory_with_status(str(vid_path), params)
    dt = time.perf_counter() - t0

    # 检查最后 35 帧（目标从右侧重新出现后的稳定追踪误差）
    errs = []
    for i in range(85, N):
        bx, by, bw, bh = boxes[i]
        pcx, pcy = bx + bw * 0.5, by + bh * 0.5
        gcx, gcy = gt_pos[i]
        errs.append(math.hypot(pcx - gcx, pcy - gcy))
    mean_err = float(np.mean(errs))
    print(
        f"[PASS] 3. 离开镜头 1.4s 后另一侧重入画全画面重捕获实测 ({dt:.2f}s): "
        f"lost_frames={report.lost_frames}, reacquired={report.reacquired_count}, "
        f"重入画后追踪平均误差={mean_err:.2f} px"
    )
    assert report.lost_frames >= 25, f"未正确识别出画阶段: {report}"
    assert report.reacquired_count >= 1, f"重入画后未能全画面重捕获: {report}"
    assert mean_err < 14.0, f"重捕获后追踪误差过大: {mean_err:.2f} px"

    # 端到端亚像素 warpAffine + NVENC 渲染验证
    eng = process_video_track_crop(str(vid_path), str(out_path), params, HardwareSettings(use_opencl=True))
    assert out_path.exists() and out_path.stat().st_size > 15_000
    print(f"[PASS] 4. 亚像素防抖裁剪 + NVENC 端到端成片通过 ({eng}, {out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    test_pipeline_image_with_video_template()
    test_gimbal_deadband_stability()
    test_out_of_frame_reacquisition()
    print("\nALL V9 PIPELINE & TRACKER TESTS PASSED!")
