# Changelog / 更新日志

All notable changes to **MediaFactory (视界工厂)** are documented in this file.

---

## [1.2.0] - 2026-12-09 (PR: `feat/nextgen-photo-video-enhance`)

### Added / 新增
- **照片 / 视频双轨新一代 AI 画质引擎（ONNX Runtime）**：
  - **照片端（极致画质优先）**：
    - 默认旗舰 `nomos2-hq-dat2`（**DAT-2 双聚合 Transformer**, 2024–2025, 52.9 MB）— 真实还原毛发、建筑肌理与室内质感，消除旧模型油画感与网格伪影。
    - 高速精修 `purephoto-realplksr`（**RealPLKSR 大卷积核**, 2025, 29.9 MB）— 推理速度较 DAT-2 提升约 5 倍，适合批量修图。
    - 压图专修 `realwebphoto-v4-dat2`（**DAT-2**, 48.8 MB）— 专治微信/网页重压缩模糊与块状伪影。
  - **视频端（速度与画质最佳均衡）**：
    - 默认主力 `nomos8k-span`（**SPAN**, NTIRE 2024 高效超分冠军, 仅 1.72 MB）— 实拍视频清晰自然、高吞吐且不起假纹。
    - 长视频极速 `span-x2-fast`（**原生 2× SPAN**, 仅 1.66 MB）— 适合 720p→1440p / 1080p→4K 长视频高速批量处理。
    - 清晰线条 / 文档 / PPT `clearreality-span`（**SPAN**, 1.72 MB）。
- **平坦区伪影守门员（Flat-Region Artifact Guard）**：
  - 自动区分原图真实边缘结构区（门锁、门缝、文字、毛发保持 100% AI 细节）与低梯度平坦区（光滑门板、白墙），对异常周期高频网纹执行局部平滑压制，界面支持 `0.00–1.00` 自由微调（默认 `0.65`）。
- **Windows 全系显卡免配置 GPU 加速**：
  - `requirements.txt` 为 Windows 默认引入 `onnxruntime-directml>=1.18`（支持 NVIDIA / AMD / Intel 全系独显与核显 DirectX 12 加速，无需安装 CUDA Toolkit），非 Windows 平台自动安装 `onnxruntime>=1.18`，并支持 CUDA / DirectML / CPU 自动回退。
- **全内存零临时 JPG 视频超分流水线**：
  - 直接由 `VideoFrameStream`（VFR 按 PTS 同步 + HDR 正确色调映射）送入 ONNX GPU 推理并直通 FFmpeg 编码，彻底消除旧版外部进程临时 JPG 读写带来的二次压缩伪影与磁盘碎片。
- **固定版本 + SHA-256 校验**：
  - 全部 6 款内置模型均锁定固定 HuggingFace commit (`fd3643143948de5f606ff87d5f97372e238ba277`) 与固定 SHA-256 白名单，`setup_engines.py` 与运行时加载均强制核验。

### Changed / 优化
- **画质增强工作台 UI**：按导入文件类型（照片 / 视频）自动切换推荐模型列表与专属提示；纯 CPU 模式下自动将重型 Transformer 预览缩至单 tile，保证秒级响应与优雅关闭。
- **任务链与国际化**：同步更新默认超分步骤、预设模板与中/英文词典，保留旧版模型名别名映射以向后兼容历史配置。
- **Qt 对话框线程关闭收尾**：重写 `close()` 确保未曾 `.show()` 的对话框关闭时同样正确停止并等待后台工作线程。

### Removed / 移除
- 彻底移除老旧的 2021 年 `Real-ESRGAN NCNN Vulkan` 外部 `.exe` 引擎、临时 JPG 批处理目录及相应旧依赖代码（不再受限于仅 Windows 平台）。

---

## [1.1.0] - 2026-12-09 (`5114809`)

### Fixed / 修复（完成全部 27 项审计 Roadmap：MF-01 ~ MF-27）
- **P0 止血**：输出路径排队独占 + 原子暂存发布（杜绝同名覆盖与误删他人成品）；视频超分无死锁中断队列与完整进程/临时文件回收。
- **P1 稳定性与保真**：任务队列独立批次状态机与取消移除；FFmpeg 取消监视线程；剪辑叠加倍速输入侧精确截断；WebM 变速正确使用 `libopus`；移除 `-shortest` 防短音轨截断并支持 VFR 同步与音轨三态探测；RGBA 透明通道与 16-bit 图像/10-bit HDR 透传；修复负亮度暗部反折；联合工作流保留 Lensfun 标定与机身裁切系数；跨分辨率透视批处理自动缩放与角点合法性校验；长视频追踪磁盘前缀流式内存上限；自定义 ONNX 预览与导出统一引擎并支持固定输入尺寸与 session 复用。
- **P2 工程化与 CI**：Lensfun / GeoCalib 并发冷启动锁；GeoCalib 超宽画面等比预处理；任务链模板清理与兼容校验；大目录后台异步拖放；新增 `pytest`/`unittest` 回归套件与 GitHub Actions CI。

---

## [1.0.0] - 2026-12-08 (`b7c2a1f`)
- 初始版本发布：镜头去畸变（GeoCalib AI + Lensfun）、四点透视拉平、人物/物品跟随剪切、AI 画质增强、可交互任务链、深色/浅色主题与中/英文界面切换。
