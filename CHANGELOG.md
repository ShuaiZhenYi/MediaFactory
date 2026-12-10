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
- **1:1 原始像素细节切片高清预览**：废弃旧版暴力缩图预览，大图默认以 1:1 原始像素无损截取中心/四角细节区进行对比（所见即所得，清晰不发糊），同时保留高清整图模式一键切换。
- **零延迟实时调参**：缓存预览 AI 原始重建图，拖动「平坦区防假纹保护」与「AI 重建融合强度」或调低目标倍率时 0 毫秒实时刷新对比画面，无需重跑神经网络。
- **目标分辨率直接拼接 + 大图行条带内存归约**：分块推理后直接按目标输出倍率融合，超过 24 MP 自动走滑动行条带归约（内存峰值降低 80%+，上限安全提升至 140 MP），彻底解决手机 8MP–12MP 照片触发 48 MP 报错的问题，并打通逐分块实时进度与剩余时间预估。
- **画质增强工作台智能适配**：按导入文件类型（照片 / 视频）自动切换推荐模型；高分辨率照片（>= 2400px）默认推荐 1.0× 原分辨率画质重塑；纯 CPU 环境照片默认优选高速 `RealPLKSR`（冷启动跳过冗余探测，速度提升显著）；切换内置模型自动清除旧自定义 ONNX 路径。
- **并发与落盘加固**：为 `OnnxSuperResRunner` 增加推理线程锁防止 DirectML/CUDA 多线程竞争；照片增强改为 `staged_output_path` 原子落盘；视频超分按源/目标容器自动切换安全音频编码防止 WebM/AVI 转 MP4 封装失败。
- **任务链与国际化**：同步更新默认超分步骤、预设模板与完整中/英文词典，保留旧版模型名别名映射以向后兼容历史配置。
- **Qt 对话框线程关闭收尾**：重写 `close()` 确保未曾 `.show()` 的对话框关闭时同样正确停止并等待后台工作线程。

### Fixed / 修复
- **WebM 容器视频编码器自动协同与管道错误透传**：修复视频 AI 超分 / 视觉管线 / 跟随剪切导出 `.webm` 时未自动将默认 H.264 切换为 VP9/libopus 导致 `OSError(22)` 崩溃的问题（提取公共 `resolve_container_video_codec` 与 `select_container_audio_args`），并统一捕获 `OSError` 以保留完整 FFmpeg 错误输出。
- **RGB (`gbr`) 源视频色彩空间与 `hevc_nvenc` HDR10 VUI 元数据透传**：`build_color_metadata_args()` 安全过滤 `gbr`/`rgb`/`unknown` 防止 YUV 硬件编码报错；`adapt_encoder_for_hdr()` 为 `hevc_nvenc` HDR10 输出自动注入 `hevc_metadata` bitstream filter，完整保留 `bt2020nc / bt2020 / smpte2084` 与 10-bit。
- **OpenCV 5.0 兼容性加固**：在 `core/tracker_crop.py` 与 `core/undistort.py` 增加 `CascadeClassifier` 可用性保护与轻量 YCrCb 肤色轮廓兜底检测，并在 `requirements.txt` 收敛 `opencv-python>=4.10,<5.0`。
- **英文双语界面完整补全 & 视觉排版优化**：补全 130+ 处缺失词条与动态文案翻译实现全界面零中文残留；微调侧边栏卡片高度、Lensfun 下拉框自适应宽度及进度条对比度。
- **全面闭环 `main @ 5114809` 复验清单（MF-01～MF-27 与 REG-01～REG-09）**：
  - **原子发布与进程级预留 (`MF-01`)**：`core/atomic_io.py` 改为不覆盖的排他原子发布（`os.link` + `O_EXCL` 回退），`TaskManager` 与 `execute_pipeline` 共用按文件系统真实大小写规则归一的全局预留表。
  - **进程清理与解码器健壮性 (`MF-04`/`MF-05`/`MF-06`/`REG-01`/`REG-03`/`REG-04`)**：`terminate_process_safely` 改为先 `terminate/kill` 再关管道；修正 `adapt_encoder_for_hdr` 的 `nvenc_hevc`/`qsv_hevc`/`amf_hevc` 字段名；`VideoFrameStream` 探测支持 `-fps_mode cfr` 与 `zscale` 降级，并对非零退出与半帧截断严格抛 `RuntimeError`。
  - **队列代次隔离与锁外回调 (`MF-02`/`MF-17`)**：`TaskManager` 引入执行代次隔离防停止后立即重试双执行，外部回调全部移出锁外，后台探测收拢至 4 线程有界池。
  - **音视频/图像元数据保真 (`MF-09`/`MF-10`/`MF-11`/`REG-06`)**：`probe_media` 优先 `ffprobe` JSON 实现音轨三态（有/无/未知）、字幕与长音轨检测及三段式 VFR 抽样；双输入视频管线裁剪超长音轨并透传 MKV 字幕；16-bit 图像补齐 EXIF 转正，保留 2D 灰度与 ICC/EXIF 透传；去除视频超分固定 30s 编码误杀超时。
  - **追踪准确与配额 (`MF-18`/`MF-19`/`REG-05`)**：`TrackCropDialog` / `tracker_crop` 按源帧时间戳映射到 CFR 帧序号修复 VFR 锚点错帧；锚点缺失明确抛 `ValueError`；溢出缓存设磁盘配额并补充反向进度回调。
  - **UI 生命周期、内存预算与契约锁定 (`MF-03`/`MF-13`/`MF-15`/`MF-16`/`MF-20`～`MF-27`/`REG-02`/`REG-07`/`REG-08`/`REG-09`)**：新增 `ui/thread_guard.py` 非阻塞托管运行中 `QThread`；三种画布拖放改为异步目录扫描；批量透视统一归一化坐标并增加构图确认与并发探测；`Perspective` LUT 改用 `float32`、超分队列计入输入+输出真实字节预算并下调条带阈值至 12 MP；ONNX 缓存按真实文件身份与 `mtime_ns` 建键并提供入队前契约校验；`resolve_default_output_dir` 改用唯一临时写探针；`setup_engines.py` 锁定 GeoCalib 不可变 HuggingFace commit SHA；清理 `EnhanceParams` 未消费死字段并补齐 `PipelineDialog` 导入；CI 升级为 Ubuntu + Windows 双平台矩阵并设置超时保护。
- **镜头去畸变引擎四位一体深度重构（彻底解决“乱选假直线把正常图拉歪”）**：
  - **GeoCalib 语义双场 + 像素级重力方向场 (`core/geocalib_ai.py`)**：同时输出 `up_conf_map`（竖直架构）与 `lat_conf_map`（水平结构）和 `up_field_map`，严格屏蔽树木/电线等非建筑区，并集成人像躯干屏蔽；
  - **LSD 共弧拼接 + 5 道几何物理筛选 (`core/undistort.py`)**：替代盲目 Canny 轮廓，叠加弦坐标单调性、抛物线圆弧拟合度 ($R^2 \ge 0.72$)、S 形弯剔除与梯度法向/极性一致性；
  - **1D RANSAC 共识 + 真直线一票否决阀**：逐线独立拟合并用加权 RANSAC 投票剔除外点，配合原生直边一票否决阀与现代智能手机直出保守门限（防止把原图直边反手拉弯）；升级 Lensfun 模糊 EXIF 归一化匹配（`core/lensfun_db.py`）；
  - **交互式点击剔除误选线 UI (`ui/interactive_canvas.py` / `ui/undistort_dialog.py`)**：画布以绿色实线标出共识真直线、灰虚线标出已剔除干扰，支持左键点击任意参考线秒级重算，并新增「仅直线扶正 (k1=0)」与「恢复共识线」快捷按钮。
  - **修正广角保角投影与人像防变形公式，默认留黑边展示畸变边界**：修复 `_apply_portrait_conformal_mesh` 原逆映射符号反转与坐标系错位导致越拉越肥的 Bug，改为头肩平滑精确投影缩放；新增严格互逆的「球极保角（Stereographic）」模式（边缘椭圆纵横比 `1.26 -> 1.02` 还原正圆）；弹窗默认取消自动裁切黑边、取消自动强加 3D 仰角梯形拉扯，让畸变矫正过程真实透明可控。

### Performance / 性能优化
- **DirectML 固定尺寸分块反射填充**：`OnnxSuperResRunner._infer_tile_rgb` 在 DirectML 后端下统一将边缘与小尺寸分块填充至标准 `(tile_h, tile_w)`，消除图像边缘不同尺寸分块触发计算图重编译的卡顿惩罚。
- **视频超分双缓冲异步流水线**：将 `process_video_enhance` 的「ONNX 推理」与「后处理融合 + FFmpeg 管道写入」拆分为两级异步线程并行执行，提升吞吐帧率。
- **48MP 大图调色 66× 提速**：`image_ops._apply_transform_and_color` 对 8-bit 图像亮度/对比度调整改用预计算 256 项 `cv2.LUT` 查表，48MP 耗时由 `0.51s` 降至 `<0.01s` 并显著降低临时内存峰值。
- **并行硬件探测与工作台秒开**：`detect_hardware()` 并行运行 GPU / OpenCL / NVENC 探针缩减冷启动耗时；`EnhanceDialog` 默认优选冷启动 <1s 的 `purephoto-realplksr` 实现秒开即时预览（DAT-2 旗舰模型按需切换并附编译耗时提示）。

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
