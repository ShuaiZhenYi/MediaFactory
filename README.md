# MediaFactory / 视界工厂

[English](#english) · [简体中文](#简体中文)

---

## English

A modern, hardware-accelerated Windows desktop tool for image & video processing, optical correction, subject tracking, and GPU AI super-resolution.

### Features
- **Lens Undistortion & Auto Upright** — GeoCalib AI camera calibration, Lensfun database (1,100+ lenses), straight-line guard, cropped-frame optical center recovery, and 3-point line calibration.
- **4-Point Perspective Rectification** — Flatten blackboards, whiteboards, and documents for both images and videos with combined single-pass LUT remap.
- **Follow Crop** — Auto subject tracking with gimbal deadband smoothing, sub-pixel crop rendering, and global re-acquisition when subjects leave and re-enter the frame.
- **GPU AI Super-Resolution** — Bundled Real-ESRGAN NCNN Vulkan pipeline + custom `.onnx` support.
- **Interactive Task Pipeline** — Chain multiple steps with runtime human-in-the-loop checkpoints, dark/light themes, and English/Chinese UI toggle.

### Quick Start
```bash
pip install -r requirements.txt
python setup_engines.py
python main.py
```

---

## 简体中文

一款现代本地硬件加速的 Windows 桌面图片与视频处理工具，集成专业光学矫正、智能跟随剪切、GPU AI 超分与可交互任务链。

### 核心功能
- **镜头去畸变与移轴扶正** — GeoCalib AI 视觉标定、Lensfun 1,100+ 实测镜头库、直线守门员防误弯、已裁剪画幅光心还原、3 点画线标定。
- **四点透视拉平** — 黑板、白板、文档拍照拍平（支持图片与视频），单次融合查找表无损输出。
- **跟随剪切** — 人物/物品自动追踪、云台死区防抖、亚像素裁剪、目标离开镜头后自动停稳与全画面重捕获。
- **GPU AI 画质增强** — 集成 Real-ESRGAN NCNN Vulkan 异步流水线，支持自定义 `.onnx` 模型。
- **可交互任务链** — 多步自由串联并支持运行前弹窗确认，深色/浅色主题与中/英界面一键切换。

### 快速开始
```bash
pip install -r requirements.txt
python setup_engines.py
python main.py
```

---

## License

MIT License — powered by [GeoCalib](https://github.com/cvg/GeoCalib), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), and [Lensfun](https://github.com/lensfun/lensfun).
