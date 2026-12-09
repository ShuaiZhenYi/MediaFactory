# MediaFactory / 视界工厂

[English](#english) · [简体中文](#简体中文)

---

## English

A modern, hardware-accelerated Windows desktop tool for image & video processing, optical correction, subject tracking, and GPU AI super-resolution.

### Features
- **Lens Undistortion & Auto Upright** — GeoCalib AI camera calibration, Lensfun database (1,100+ lenses), straight-line guard, cropped-frame optical center recovery, and 3-point line calibration.
- **4-Point Perspective Rectification** — Flatten blackboards, whiteboards, and documents for both images and videos. Undistortion + perspective are fused into a single LUT remap, so pixels are resampled only once (less quality loss); video output is still re-encoded, so it is not lossless end to end.
- **Follow Crop** — Auto subject tracking with gimbal deadband smoothing, sub-pixel crop rendering, and global re-acquisition when subjects leave and re-enter the frame.
- **Next-Gen Photo & Video AI Super-Resolution** — Dedicated 2024–2025 ONNX pipelines (downloaded & SHA-256 verified by `setup_engines.py`): **DAT-2 Transformer / RealPLKSR** for flagship photo quality and **NTIRE 2024 SPAN** for fast, artifact-free video upscaling, paired with a **Flat-Region Artifact Guard** and Windows **DirectML GPU** acceleration + custom `.onnx` support.
- **Interactive Task Pipeline** — Chain multiple steps with runtime human-in-the-loop checkpoints, dark/light themes, and English/Chinese UI toggle.

### Quick Start
```bash
pip install -r requirements.txt
python setup_engines.py   # downloads & SHA-256 verifies GeoCalib + next-gen photo/video ONNX models
python main.py            # or double-click start.bat on Windows
```

- Only the Lensfun lens database (`engines/lensfun/*.xml`) is tracked in Git. The GeoCalib model (`engines/geocalib/`) and next-gen ONNX super-resolution models (`engines/superres/`) are fetched & verified by `setup_engines.py` and ignored by Git.
- Windows installs `onnxruntime-directml` by default for out-of-the-box GPU acceleration across NVIDIA, AMD, and Intel GPUs without requiring CUDA Toolkit.
- FFmpeg is taken from `PATH` first, falling back to the binary bundled with `imageio-ffmpeg`.
- See [CHANGELOG.md](CHANGELOG.md) for full release notes.

### Known Issues & Roadmap
A code audit of baseline `b7c2a1f` identified 27 issues (2 × P0, 17 × P1, 8 × P2). All 27 items have been fixed and covered by automated regression tests; see [已知问题与分阶段修复计划（Roadmap）](#roadmap).

---

## 简体中文

一款现代本地硬件加速的 Windows 桌面图片与视频处理工具，集成专业光学矫正、智能跟随剪切、GPU AI 超分与可交互任务链。

### 核心功能
- **镜头去畸变与移轴扶正** — GeoCalib AI 视觉标定、Lensfun 1,100+ 实测镜头库、直线守门员防误弯、已裁剪画幅光心还原、3 点画线标定。
- **四点透视拉平** — 黑板、白板、文档拍照拍平（支持图片与视频）。去畸变与透视映射融合为一张查找表，只做一次重采样以减少画质损失；视频的中间文件与最终导出仍经过有损编码，并非端到端无损。
- **跟随剪切** — 人物/物品自动追踪、云台死区防抖、亚像素裁剪、目标离开镜头后自动停稳与全画面重捕获。
- **照片 / 视频双轨新一代 AI 画质增强** — 彻底淘汰老旧 Real-ESRGAN，改用 2024–2025 新一代 ONNX 模型（由 `setup_engines.py` 锁定版本与 SHA-256 校验下载）：照片默认 **DAT-2 Transformer / RealPLKSR** 旗舰质感，视频默认 **NTIRE 2024 冠军 SPAN** 高速均衡，内置**平坦区伪影守门员**消除光滑门板/墙面错误网纹，Windows 默认启用 **DirectML 全系显卡 GPU 加速**，并支持自定义 `.onnx` 模型。
- **可交互任务链** — 多步自由串联并支持运行前弹窗确认，深色/浅色主题与中/英界面一键切换。

### 快速开始
```bash
pip install -r requirements.txt
python setup_engines.py   # 下载并校验 GeoCalib 与新一代照片 / 视频 ONNX 超分模型
python main.py            # Windows 也可双击 start.bat
```

- 仓库内只跟踪 Lensfun 镜头库（`engines/lensfun/*.xml`）。GeoCalib 模型（`engines/geocalib/`）与新一代超分模型（`engines/superres/`）由 `setup_engines.py` 按固定版本与 SHA-256 校验下载，已被 `.gitignore` 忽略。
- Windows 默认安装 `onnxruntime-directml`，无需配置 CUDA 即可在 NVIDIA / AMD / Intel 全系显卡上开箱启用 GPU 推理。
- FFmpeg 优先使用 `PATH` 中的版本，找不到时回退到 `imageio-ffmpeg` 自带的二进制；文件与输出目录打开入口已采用跨平台 `QDesktopServices`。
- 完整版本变更记录请见 [CHANGELOG.md](CHANGELOG.md)。

---

<a id="roadmap"></a>

## 已知问题与分阶段修复计划（Roadmap）

> 评审基线：代码审计基线 `main` @ `b7c2a1f`。两份独立全仓审计结果经交叉比对、合并去重后，共确认 **27 项** 问题。下文严重度为合并后的定级。条目只写相对文件路径和函数 / 类名，不写行号，避免代码变动后失效。每项修复合入后勾选对应复选框。

### 总览

| 严重度 | 含义 | 数量 |
| --- | --- | ---: |
| **P0** | 正常使用即可丢失成品，或任务永久卡死 | 2 |
| **P1** | 成品错误、功能失败、资源耗尽或安装结果不可信 | 17 |
| **P2** | 边界健壮性、交互响应、平台契约与工程化 | 8 |
| **合计** | | **27** |

| 来源 | 数量 | 条目 |
| --- | ---: | --- |
| 两份审计共识 | 18 | MF-01 ~ MF-11、MF-13、MF-18、MF-20、MF-21、MF-23、MF-24、MF-27 |
| 仅审计 A 发现 | 6 | MF-15、MF-16、MF-19、MF-22、MF-25、MF-26 |
| 仅审计 B 发现 | 3 | MF-12、MF-14、MF-17 |

| 阶段 | PR | 条目 | P0 | P1 | P2 | 小计 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 阶段 1：P0 止血 | PR-1、PR-2 | MF-01 ~ MF-06 | 2 | 3 | 1 | 6 |
| 阶段 2：P1 成品正确性与 UI / 性能稳定性 | PR-3、PR-4、PR-5 | MF-07 ~ MF-22 | 0 | 13 | 3 | 16 |
| 阶段 3：P2 工程化、测试基建与边界补齐 | PR-6 | MF-23 ~ MF-27 | 0 | 1 | 4 | 5 |
| **合计** | | | **2** | **17** | **8** | **27** |

> 少数条目按修改位置归入非同级阶段：MF-03（P2）与 PR-1 修改同一处主窗口初始化，随止血批次落地；MF-23（P1）属于安装与供应链问题，与工程化改动一起放在 PR-6。

### 阶段 1：P0 止血

**目标**：先消除“成品被静默覆盖”和“视频超分永久卡死”两个 P0。PR-1 与 PR-2 可以并行推进、优先合入，但两者都会改动 `core/video_ops.py`（MF-01 / MF-05）和 `core/enhance_ops.py`（MF-03 / MF-04 ~ MF-06），需要协调这两个文件的改动，并在合入前联合测试失败与取消路径。

#### PR-1：成品所有权与队列批次状态机

- [x] **MF-01 · P0** — 批量任务中不同目录的同名输入会分到同一个输出路径，后完成的任务静默覆盖先完成的成品；直转失败时还可能删除另一任务的文件。
  - 涉及：`core/task_manager.py`（`build_unique_output_path`、`TaskManager.add_task`）、`core/pipeline.py`（`execute_pipeline`）、`core/media_info.py`（`imwrite_unicode`）、`core/video_ops.py`
  - 修复 / 验收：队列与任务链共用一套目标路径认领规则，入队时排他预留；每个任务先写同目录临时文件，校验后以不覆盖方式原子发布；失败或取消只清理本任务的临时文件。测试覆盖同名不同目录、重复入队、大小写不敏感文件系统和编码失败重试。
- [x] **MF-02 · P1** — 队列可重入：运行中再次“立即开始”会重复提交等待项、覆盖共享线程池引用，旧批次结束时会关闭新批次的线程池；从列表移除的等待项已提交给 executor，仍会执行并写出文件。
  - 涉及：`core/task_manager.py`（`TaskManager.start_pending_tasks`、`remove_task`、`clear_finished_or_all`、`stop_all`）、`ui/main_window.py`（`MainWindow._start_queue`）
  - 修复 / 验收：在锁内原子创建批次，每个批次持有自己的线程池、future 与完成监听；区分“待提交”和“已提交”；运行中的启动请求明确拒绝或并入当前批次；删除时先取消 future。测试覆盖两个批次交错、删除等待项、停止后重试。
- [x] **MF-03 · P2** — 主窗口启动时在程序安装目录下创建 `output/`，安装目录只读时启动即崩溃；非 Windows 平台硬编码 `.exe` 引擎路径并调用 `os.startfile`，与 `setup_engines.py` 给出的非 Windows 安装提示矛盾。
  - 涉及：`ui/main_window.py`（`MainWindow.__init__` 及打开输出目录 / 文件的入口）、`ui/pipeline_dialog.py`、`core/enhance_ops.py`（`REALESRGAN_EXE`）、`setup_engines.py`
  - 修复 / 验收：默认输出目录改为 Qt 用户目录（或首次启动时让用户选择），并允许失败后回退；按平台解析引擎二进制，用 `QDesktopServices` 打开文件。如果只支持 Windows，安装提示与 README 也要写明这一点。在只读安装目录下验证可以正常启动。

#### PR-2：视频超分死锁与 FFmpeg 进程 / 队列回收

- [x] **MF-04 · P0** — 视频超分的三阶段流水线使用容量为 2 的阻塞队列，编码线程提前退出（如 `BrokenPipeError`）后，上游在满队列上无限期 `put`，停止按钮也无法唤醒，任务永远停在“处理中”。
  - 涉及：`core/enhance_ops.py`（`process_video_enhance` 中的 `ready_q` / `encode_q` 与解码、推理、编码线程）、`tests/verify_v6.py`
  - 修复 / 验收：队列收发都改为带超时、可响应取消，首个错误通知整条流水线；按“停止生产 → 关闭 / 终止编码器 → 回收线程与子进程 → 清理临时目录”的顺序收尾。现有 `tests/verify_v6.py` 样例只有 36 帧，填不满单批 150 帧，验收需新增“队列已满时编码端写管道失败”的用例。
- [x] **MF-05 · P1** — 视觉处理、跟随剪切和超分三条逐帧管线的读帧线程在满队列上阻塞，取消响应没有上限；`join` 超时后就释放读线程仍在使用的 `VideoCapture`；直转在逐行读 `stderr` 的循环中才检查取消，且写 `stdin` 与读 `stderr` 可能互相反压死锁；kill 后不一定 `wait`。
  - 涉及：`core/video_ops.py`（`_run_ffmpeg_with_progress`、`_process_video_visual_pipeline`）、`core/tracker_crop.py`（`process_video_track_crop`）、`core/enhance_ops.py`（`process_video_enhance`）
  - 修复 / 验收：抽出共用的可取消 FFmpeg 进程封装，独立线程排空 `stderr`，按 `terminate → 限时 wait → kill → wait` 回收；队列写入可中断；读线程真正退出后才释放 Capture；初始化失败路径同样回收子进程。模拟无输出、错误输出刷屏、编码端提前退出三种情况验收。
- [x] **MF-06 · P1** — NCNN 输出缺帧时，开启原图融合会把原尺寸帧写进声明为放大尺寸的 rawvideo 管道，导致后续帧字节错位；关闭融合时直接跳过该帧，视频变短、音画错位，但任务仍报告成功。
  - 涉及：`core/enhance_ops.py`（`process_video_enhance`）
  - 修复 / 验收：检查 `cv2.imwrite` 返回值与每帧输出文件；写入管道前校验尺寸、通道数和数据类型；回退原图时先缩放到目标尺寸；发布成品前核对输入帧数与实际编码帧数。

### 阶段 2：P1 成品正确性与 UI / 性能稳定性

**目标**：修复导出结果错误、对话框线程生命周期和高分辨率资源问题。PR-3、PR-4、PR-5 三个 PR 可以并行推进，但改动文件有重叠，需要协调：PR-3 与 PR-5 都会改 `core/tracker_crop.py`、`core/enhance_ops.py`；PR-4 与 PR-5 都会改 `core/perspective.py`、`core/undistort.py`、`ui/perspective_dialog.py`、`ui/track_crop_dialog.py`；PR-4 与 PR-3 都会改 `core/media_info.py`。PR-3 中的逐帧时间戳改造依赖 PR-2 抽出的共用 FFmpeg 封装，建议在 PR-2 合入后再接入。

#### PR-3：媒体时序、音轨、容器与图像保真

- [x] **MF-07 · P1** — 剪辑起止时间与倍速同时设置时，`-t` 放在输出侧并叠加 `setpts`，输出时长按错误的时间轴截取：慢放被截短，快放会带入所选结束点之后的内容。
  - 涉及：`core/video_ops.py`（`_process_video_ffmpeg_direct`）、`ui/convert_dialog.py`
  - 修复 / 验收：先在源时间轴上用 `trim` / `atrim` 裁出区间，再统一重置 PTS 并变速；进度分母按最终时长计算。用带片段边界标记的素材验证 0.5× 与 2× 输出的时长和最后一帧内容。
- [x] **MF-08 · P1** — 有音轨的视频以非 1× 倍速导出 WebM 时，变速分支先选中 AAC，`libopus` 分支永远走不到，WebM 封装器拒绝 AAC，导出失败。
  - 涉及：`core/video_ops.py`（`_process_video_ffmpeg_direct`）
  - 修复 / 验收：先按容器确定合法的音频编码器，再叠加 `atempo` 滤镜或静音策略。覆盖 WebM 在静音、原速、变速三种组合下的导出测试。
- [x] **MF-09 · P1** — 三条逐帧管线以单一 FPS 重建 rawvideo 时间轴，丢弃源 PTS，并强制 `-shortest`：音轨比视频短时视频尾部被截断，可变帧率（VFR）素材音画失步，多音轨与字幕丢失。
  - 涉及：`core/video_ops.py`（`_process_video_visual_pipeline`）、`core/tracker_crop.py`（`process_video_track_crop`）、`core/enhance_ops.py`（`process_video_enhance`）
  - 修复 / 验收：以处理后的视频时长为准，音频短缺时保留视频；保留逐帧 PTS，或显式转为 CFR 并按原 PTS 重采样；明确保留哪些音轨和字幕。用短音轨、多音轨、带字幕和 VFR 素材验收时长与同步。
- [x] **MF-10 · P1** — 媒体探测超时或解析失败时 `has_audio` 默认为 `False`，有声视频被当作无音轨并加上 `-an` 静音导出；另外视频抽帧回退到第 0 帧时，返回的仍是原目标帧的时间戳。
  - 涉及：`core/media_info.py`（`MediaInfo`、`probe_media`、`extract_video_frame`）、`core/video_ops.py`、`core/enhance_ops.py`
  - 修复 / 验收：音轨状态区分“有 / 无 / 未知”，未知时使用可选音轨映射或明确报错；优先解析结构化的 ffprobe JSON；抽帧回退后返回实际读到的帧号和时间戳。
- [x] **MF-11 · P1** — 读图时 RGBA 被转为 BGR，其余模式统一转为 8 位 RGB，纯格式转换也会静默丢失透明通道和 16 位色深。
  - 涉及：`core/media_info.py`（`imread_unicode`、`imwrite_unicode`）、`core/image_ops.py`（`process_image_file`）
  - 修复 / 验收：纯转换保留原通道数、位深和必要元数据；视觉算法需要 8 位 BGR 时显式转换，并定义 alpha 如何跟随几何变换。用透明 PNG、16 位 TIFF 和带 EXIF 旋转的样本验收。
- [x] **MF-12 · P1** — 亮度 / 对比度调节使用 `cv2.convertScaleAbs`，该函数会取绝对值，负亮度时黑色像素反而变亮（`0 + (-30)` 得到 `30`），暗部出现反折。
  - 涉及：`core/image_ops.py`（`_apply_transform_and_color`）
  - 修复 / 验收：在有符号或浮点域做线性运算，裁剪到 `[0, 255]` 后再转回 `uint8`。单测验证纯黑、纯白图在正负亮度下的输出。

#### PR-4：PySide6 线程生命周期、联合工作流与批量透视

- [x] **MF-13 · P1** — 多个对话框的 `QThread` 生命周期与对话框脱节：任务链运行时确认先 `clear` 再无限 `wait`，会吞掉停止信号，`_open_step_dialog` 抛异常时工作线程永远等待；去畸变和联合工作流反复载入文件时直接替换 `self._worker`，旧诊断结果可能覆盖新文件的参数；跟随剪切对话框关闭时不取消轨迹线程。
  - 涉及：`ui/pipeline_dialog.py`（`PipelineDialog._confirm_bridge`、`_open_step_dialog`、`_on_runtime_confirm`）、`core/pipeline.py`（`execute_pipeline`）、`ui/undistort_dialog.py`（`UndistortDialog._start_auto_diagnosis`）、`ui/workflow_dialog.py`（`_DiagThread`、`CombinedWorkflowDialog._load_files`）、`ui/track_crop_dialog.py`（`TrackCropDialog.closeEvent`）
  - 修复 / 验收：工作线程一直持有到 `finished` 再释放或重启；每次请求带代次 / 请求 ID，只接受当前文件的结果；确认桥用 `try/finally` 保证一定回填结果，且等待能响应取消与关闭；关闭对话框时异步取消并等待收尾。
- [x] **MF-14 · P1** — 联合工作流丢弃 Lensfun 精确标定：命中 Lensfun 时诊断有意把 `recommended_k1/k2/k3` 置零、真实曲线放在 `lensfun_profile` 中，但联合工作流只读取 `k1/k2` 重建 `UndistortParams`，界面显示“精准匹配”，导出却没有做 Lensfun 去畸变。
  - 涉及：`core/undistort.py`（`auto_estimate_distortion`、`diagnosis_to_params`）、`ui/workflow_dialog.py`（`CombinedWorkflowDialog._on_diag`、`_current_u_params`）
  - 修复 / 验收：改用现有的 `diagnosis_to_params()` 转换完整诊断，再叠加用户手动调整。用仓库内真实 Lensfun 配置比对独立去畸变与联合工作流的映射结果，两者应一致。
- [x] **MF-15 · P1** — 批量透视直接复用第一张素材的绝对像素角点，后续不同分辨率的图片或视频角点偏移甚至越界，但任务仍报告成功。
  - 涉及：`ui/perspective_dialog.py`（`PerspectiveDialog._load_files`）、`ui/workflow_dialog.py`（`CombinedWorkflowDialog._finish`）、`core/perspective.py`（`PerspectiveParams`）
  - 修复 / 验收：同构图批量处理时保存归一化角点，按每个文件自己的画布换算；不同视角要求逐个文件检测或确认，拒绝不符合策略的批次。用同一图案、不同尺寸的合成图对照验收。
- [x] **MF-16 · P2** — `PerspectiveParams` 注释声称同时支持归一化坐标和像素坐标，实现却一律当作像素坐标；不校验重复点、共线点、非有限值和近零面积四边形，分母趋近零时用常数代替。
  - 涉及：`core/perspective.py`（`PerspectiveParams`、`order_quad_points`、`build_perspective_maps`）、`core/undistort.py`（`build_combined_undistort_perspective_maps`）
  - 修复 / 验收：明确坐标空间契约；先换算到工作画布，再校验输入点与单应矩阵；界面提示用户重选角点。单测覆盖合法、重复、近共线和归一化输入。
- [x] **MF-17 · P2** — 拖放大批量文件或目录时，GUI 主线程同步执行 `rglob("*")`，并对每个视频同步探测（单个最多等待 5 秒），导入期间界面长时间无响应。
  - 涉及：`ui/drop_helpers.py`（`extract_dropped_media`）、`ui/main_window.py`、`core/task_manager.py`（`TaskManager.add_task`）、`core/media_info.py`（`probe_media`）
  - 修复 / 验收：文件枚举与媒体探测移到后台线程，分批更新表格；入队与完整探测解耦，导入过程可取消。用上千个文件的目录验证界面保持响应。

#### PR-5：跟踪 / 超分内存预算与 ONNX 引擎统一

- [x] **MF-18 · P1** — 跟随剪切以非首帧为锚点时，会把整段视频下采样后缓存在内存中再做双向跟踪；640×360、30 FPS 的 10 分钟视频约占 11.6 GiB，且这一阶段没有进度反馈。
  - 涉及：`core/tracker_crop.py`（`track_video_trajectory_with_status`）、`ui/track_crop_dialog.py`
  - 修复 / 验收：锚点之后流式正向跟踪；锚点之前按可寻址区间分块反向跟踪，内存上限由块大小决定。观察长视频处理过程中的 RSS，并覆盖取消场景。
- [x] **MF-19 · P2** — 视频被截断或探测到的帧数偏大时，`anchor_idx` 被 clamp 到最后一帧，但仍访问 `key_map[anchor_idx]`，触发无诊断信息的 `KeyError`。
  - 涉及：`core/tracker_crop.py`（`track_video_trajectory_with_status`）
  - 修复 / 验收：校验锚点帧是否真正解码成功，失败时报告具体帧号；如果选择自动回退，需重新确认目标框。用实际帧数少于宣告帧数的样本测试。
- [x] **MF-20 · P1** — 高分辨率任务缺少内存预算：自定义 8192² 输出时，透视 / 融合 LUT 单是两张网格就约 1 GiB；超分单批 150 帧 4K 原帧约 3.48 GiB，4× ONNX 拼接所用的 `acc` / `weight` 数组约 1.98 GiB。
  - 涉及：`core/perspective.py`（`compute_output_size`、`build_perspective_maps`）、`ui/perspective_dialog.py`、`core/undistort.py`（`build_combined_undistort_perspective_maps`）、`core/enhance_ops.py`（`process_video_enhance`、`OnnxSuperResRunner.upscale`）
  - 修复 / 验收：按像素数和可用内存估算单任务预算，按字节数控制批大小、队列深度和并发数；LUT 分块生成，大图按条带拼接后立即释放；超出预算时在入队前给出具体的尺寸和内存原因。
- [x] **MF-21 · P1** — 自定义 ONNX 模型的预览与导出走不同引擎：预览线程调用 `enhance_frame` 时没有传入 ONNX runner，实际跑的是 NCNN 或 Lanczos；模型路径失效时导出也会静默换用其他引擎。
  - 涉及：`ui/enhance_dialog.py`（`_AiPreviewWorker`、`EnhanceDialog`）、`core/enhance_ops.py`（`enhance_frame`、`process_image_enhance`、`process_video_enhance`）
  - 修复 / 验收：预览与导出共用同一个引擎解析与初始化入口；界面显示实际使用的引擎；模型加载失败时直接报错。测试两个入口选中同一个 runner。
- [x] **MF-22 · P1** — 自定义 ONNX 接口写死了 `1×3×16×16` FP32 试跑和动态尺寸 NCHW 契约，固定输入尺寸、FP16、NHWC 或多输入的超分模型会直接失败。
  - 涉及：`core/enhance_ops.py`（`OnnxSuperResRunner`）、`ui/enhance_dialog.py`
  - 修复 / 验收：读取模型输入输出元数据，明确支持的数据类型、布局和倍率；固定尺寸模型用 padding / crop 适配，不支持的模型在入队前拒绝并说明原因；批量任务复用 session。

### 阶段 3：P2 工程化、测试基建与边界补齐

**目标**：让安装过程可复现、可校验，测试能自动发现并接入 CI，同时补齐标定初始化与任务链模板的边界问题。PR-6 可以在任意时间穿插推进，内部各项也可以拆成更小的 PR；其中 `core/enhance_ops.py`、`core/undistort.py`、`core/pipeline.py`、`ui/pipeline_dialog.py`、`setup_engines.py` 也被前两个阶段的 PR 改动，需要与对应 PR 协调合入顺序。另外，PR-2 涉及的 `tests/verify_v6.py` 属于 PR-6（MF-27）的 `tests/` 整理范围，需要协调测试发现方式和回归用例的落点。

#### PR-6：引擎校验、初始化线程安全、测试分层与文档对齐

- [x] **MF-23 · P1** — `setup_engines.py` 从可变的 `main` 地址下载模型，引擎压缩包也没有版本锁定和 SHA-256 校验；下载直接写入最终路径，仅凭“文件大于 50 MB”或“存在 exe 与任一 `.bin`”判定就绪，断线留下的残缺文件会被误判为已安装。
  - 涉及：`setup_engines.py`（`_download_with_progress`、`setup_geocalib`、`setup_realesrgan`）
  - 修复 / 验收：锁定模型版本和所有制品的 SHA-256；先下载到临时文件并校验，再解压到暂存目录核对文件清单，最后原子发布；损坏的制品可以自动重新下载。模拟中途断线后重新运行，应检测出损坏并重新下载。
- [x] **MF-24 · P2** — Lensfun 冷启动先把 `_loaded` 置为 `True` 再填充镜头表，并发的首次诊断可能读到空表或半张表；全局实例无锁创建；GeoCalib 的 `InferenceSession` 同样无锁创建，失败后静默降级，不记录错误来源。
  - 涉及：`core/lensfun_db.py`（`LensfunDatabase.ensure_loaded`、`get_lensfun_db`）、`core/geocalib_ai.py`（`_get_session`）、`core/undistort.py`（`auto_estimate_distortion`）
  - 修复 / 验收：先加载到局部变量，完成后在锁内一次性发布；加载失败返回可诊断的结果并支持重试；用屏障测试验证首次并发加载。
- [x] **MF-25 · P2** — GeoCalib 预处理把宽、高分别夹到 64–640，超宽画面（如 3840×1080 被缩为 640×320）宽高比失真，换算视场角时也没有补偿这种非等比缩放，焦距与姿态估计出现偏差。
  - 涉及：`core/geocalib_ai.py`（`estimate_camera_geocalib`）
  - 修复 / 验收：改为等比缩放加 padding，或在正反投影中显式处理坐标变换。用合成的超宽 / 超高样本记录数值误差。
- [x] **MF-26 · P2** — 任务链模板写入的 `sharpen_strength`、`clarity_strength`、`denoise_strength` 等字段不会被增强流程使用；所有步骤都不兼容时，`if adapted` 分支静默保留旧步骤列表；跨媒体类型转换步骤只复制光学参数，剪辑、倍速等设置被吞掉。
  - 涉及：`core/pipeline.py`（`build_preset_template`、`_clone_options_for_step`）、`ui/pipeline_dialog.py`、`core/enhance_ops.py`（`EnhanceParams`）
  - 修复 / 验收：模板只使用真正生效的字段；执行前逐步校验支持矩阵，对无法转换的步骤给出提示或拒绝执行；测试空适配和参数保留。
- [x] **MF-27 · P2** — 测试与交付基建缺失：`tests/verify_*.py` 无法被 pytest 自动发现，会把截图写入仓库内的 `tests/_ui_shots*`，部分用例强依赖本机引擎；`tests/verify_v4.py` 仍在测已不再分流的 NLM / 引导滤波参数；没有 CI，`requirements.txt` 只声明最低版本。README 中“无损输出”“引擎随仓库提供”等不准确表述已在本次文档更新中修正。
  - 涉及：`tests/`、`requirements.txt`、`.gitignore`、`README.md`
  - 修复 / 验收：拆出默认可被发现的纯 CPU 测试并接入 CI；GPU、模型和 GUI 用例加显式标记和前置条件检查；截图写到临时目录；更新 `tests/verify_v4.py` 的测试契约；锁定依赖并记录已验证的平台组合。先为 P0 / P1 条目补最小回归用例。

---

## License

MIT License — powered by [GeoCalib](https://github.com/cvg/GeoCalib), [DAT](https://github.com/zhengchen1999/DAT), [RealPLKSR](https://github.com/dslisleedh/PLKSR), [SPAN](https://github.com/hongyuanyu/SPAN), and [Lensfun](https://github.com/lensfun/lensfun).
