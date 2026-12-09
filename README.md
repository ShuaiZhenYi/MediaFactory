# MediaFactory · 视界工厂

本地硬件加速的桌面图片与视频处理工具，集成光学矫正、透视拉平、智能跟随剪切、GPU AI 超分和可交互任务链。界面基于 PySide6，图像与视频处理基于 OpenCV 与 FFmpeg。

- [核心功能](#features)
- [目录结构](#layout)
- [安装与运行](#quickstart)
- [测试与 CI](#testing)
- [已知问题与修复计划](#roadmap)
- [许可证](#license)

<a id="features"></a>

## 核心功能

- **镜头去畸变与自动扶正**：GeoCalib AI 相机标定、Lensfun 镜头库（1,100+ 支实测镜头）、直线守护防止误弯、已裁剪画幅光心还原、3 点画线标定。
- **四点透视拉平**：支持图片与视频，适合拍平黑板、白板与文档。去畸变与透视映射融合为一张查找表，只做一次重采样；视频导出仍经过有损编码，并非端到端无损。
- **跟随剪切**：人物 / 物体自动跟踪、云台式死区防抖、亚像素裁剪，目标离开画面后保持稳定并在重新出现时全画面重新捕获。
- **GPU AI 画质增强**：Real-ESRGAN NCNN Vulkan 异步流水线（引擎不随仓库提供，需运行 `setup_engines.py` 下载），并支持基于 ONNX Runtime 的自定义 `.onnx` 超分模型。
- **可交互任务链**：多个处理步骤自由串联，可在运行时弹窗确认；支持深色 / 浅色主题与中 / 英界面切换。

<a id="layout"></a>

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `main.py` | 程序入口 |
| `start.bat` | Windows 一键启动脚本 |
| `setup_engines.py` | 下载并校验 GeoCalib 模型与 Real-ESRGAN 引擎 |
| `core/` | 处理核心：任务队列、媒体探测、视频读写、去畸变、透视、跟踪、超分、完整性校验 |
| `ui/` | PySide6 主窗口与各功能对话框 |
| `engines/lensfun/` | 随仓库提供的 Lensfun 镜头数据库（XML） |
| `tests/` | 回归测试与历史验证脚本 |
| `.github/workflows/ci.yml` | GitHub Actions 持续集成配置 |

<a id="quickstart"></a>

## 安装与运行

```bash
pip install -r requirements.txt
python setup_engines.py   # 下载 GeoCalib ONNX 模型；Windows 下同时下载 Real-ESRGAN NCNN Vulkan 引擎
python main.py            # Windows 也可双击 start.bat
```

- 仓库内只跟踪 Lensfun 镜头库（`engines/lensfun/`）。GeoCalib 模型与 Real-ESRGAN 引擎由 `setup_engines.py` 下载到 `engines/` 下的对应子目录，不纳入版本控制。
- FFmpeg 优先使用 `PATH` 中的版本，找不到时回退到 `imageio-ffmpeg` 自带的二进制。
- 当前以 Windows 为主要平台。macOS / Linux 下 `setup_engines.py` 不自动安装 Real-ESRGAN，需手动把对应平台的二进制放到 `engines/` 下的 Real-ESRGAN 子目录（目前该路径的完整性校验存在缺陷，见 [REG-07](#reg-07)）；文件与目录打开入口使用跨平台的 `QDesktopServices`。

<a id="testing"></a>

## 测试与 CI

```bash
QT_QPA_PLATFORM=offscreen pytest -v tests/test_roadmap_mf01_to_mf27.py
```

- `tests/test_roadmap_mf01_to_mf27.py`：纯 CPU 回归套件，由 GitHub Actions（`.github/workflows/ci.yml`）在 Ubuntu 上自动运行。
- `tests/verify_*.py`：历史验证脚本，部分依赖本机外部模型与 GPU 引擎，未接入 CI。
- 当前测试与 CI 的覆盖缺口见[测试与 CI 覆盖盲区](#test-gaps)。

---

<a id="roadmap"></a>

## 已知问题与修复计划

> **代码复验基线：`main @ 5114809`。** 提交 `5114809` 声称修复了基于 `b7c2a1f` 审计确认的全部 27 项问题（MF-01～MF-27）。两路独立复验交叉比对后的结论是：**只有 4 项确认彻底闭环，其余 23 项仍有残余漏洞，同时新引入 9 项回归（REG-01～REG-09）**，暂不满足“27 项全部修复”的验收条件。下文只写相对文件路径与函数 / 类 / 字段名，不写行号。复选框只在修复合入并有回归测试覆盖后勾选。

<a id="overview"></a>

### 总览

**MF-01～MF-27 复验状态**

| 复验状态 | 数量 | 条目 |
| --- | ---: | --- |
| 已闭环 `[x]` | 4 | MF-07、MF-08、MF-12、MF-14 |
| 主路径已改善，仍有边界 / 联动缺口 `[ ]` | 3 | MF-06、MF-18、MF-19 |
| 核心缺陷未闭环 `[ ]` | 20 | MF-01～MF-05、MF-09～MF-11、MF-13、MF-15～MF-17、MF-20～MF-27 |
| **合计** | **27** | 已完成 4 / 未完成 23 |

> 在 20 项未闭环条目中，MF-01、MF-04、MF-05 仍按 **P0 阻断** 处理（MF-05 原定级为 P1，因与 MF-04 共用同一清理路径，复验后一并升级为阻断项）。

**`5114809` 新引入回归（REG）**

| 严重度 | 含义 | 数量 | 条目 |
| --- | --- | ---: | --- |
| **P0** | 正常使用即丢失成品或永久卡死 | 0 | — |
| **P1** | 必崩、成品错误或合法任务被误杀 | 7 | REG-01～REG-07 |
| **P2** | 边界健壮性与画质退化 | 2 | REG-08、REG-09 |
| **合计** | | **9** | |

**计数口径**：“停止后立即重试导致同一任务执行两次”与“非重入锁内调用外部回调”属于 MF-02 原有范围（队列批次状态机）的残余，只计入 [MF-02](#mf-02)，不在 REG 中重复计数；REG 只收录代码提交 `5114809` 相对 `b7c2a1f` 新引入的问题。全部待办复选框共 32 个（MF 23 + REG 9），已勾选 4 个。

<a id="mf-done"></a>

### 一、已闭环（4 项）

- [x] **MF-07 · P1** — 直转剪辑与倍速叠加：已改为先在源时间轴裁切再统一变速，0.5× 与 2× 的时长与尾帧经 FFmpeg 实测通过。涉及 `core/video_ops.py`（`_process_video_ffmpeg_direct`）。
- [x] **MF-08 · P1** — 直转 WebM 变速：按容器选择合法编码，WebM 使用 VP9 + Opus，变速导出实测通过。涉及 `core/video_ops.py`（`_process_video_ffmpeg_direct`）。
- [x] **MF-12 · P1** — 负亮度反折：`core/image_ops.py`（`_apply_transform_and_color`）改为浮点域运算后裁剪，不再使用 `convertScaleAbs`，同时保留 Alpha 通道。
- [x] **MF-14 · P1** — 联合工作流丢失 Lensfun 标定：`ui/workflow_dialog.py`（`CombinedWorkflowDialog`）改用 `diagnosis_to_params` 转换完整诊断，完整保留 `lensfun_profile`。

<a id="mf-partial"></a>

### 二、主路径已改善，仍有边界缺口（3 项）

- [ ] **MF-06 · P1** — NCNN 单帧输出校验已补齐，但发布前的帧数比对依赖 `VideoFrameStream` 的读取结果；受 [REG-04](#reg-04) 影响，解码中途失败时读到的帧数本身已被截短，截断视频仍能通过比对。涉及 `core/enhance_ops.py`（`process_video_enhance`）。
- [ ] **MF-18 · P1** — 非首帧锚点不再把整段视频缓存在内存中，改为把锚点之前的帧以 JPEG 溢出到磁盘；但磁盘占用没有配额上限，反向跟踪阶段也没有持续进度反馈。涉及 `core/tracker_crop.py`（`track_video_trajectory_with_status`）。
- [ ] **MF-19 · P2** — `KeyError` 已消除，但锚点帧缺失时会静默把原目标框套用到最后一个可读帧，并标记为“未丢失”，没有要求用户重新确认目标框。VFR 素材的锚点错帧问题另见 [REG-05](#reg-05)。涉及 `core/tracker_crop.py`（`track_video_trajectory_with_status`）。

<a id="mf-open"></a>

### 三、核心缺陷未闭环（20 项）

**P0 阻断（3 项）**

- [ ] **MF-01 · P0** — 成品仍会被静默覆盖：`core/atomic_io.py`（`publish_staged_file`）底层直接调用允许覆盖的 `os.replace`；`TaskManager` 与 `PipelineDialog` 各自维护独立的路径预留集合，彼此不互斥；`normalize_path_key` 在大小写不敏感卷上会把 `RACE.mp4` 与 `race.mp4` 当作两个键。复验实测：目标已存在时仍被直接替换。涉及 `core/atomic_io.py`（`publish_staged_file`、`normalize_path_key`）、`core/task_manager.py`（`build_unique_output_path`）、`ui/pipeline_dialog.py`（`PipelineDialog`）。
- [ ] **MF-04 · P0** — 停止 / 清理仍可能卡死：`core/video_io.py`（`terminate_process_safely`）在 `terminate` 之前先关闭 `stdin`，子进程不读 `stdin` 时关闭操作会一直阻塞，直到子进程自行退出；编码器挂死时停止按钮仍然无效。涉及 `core/enhance_ops.py`（`process_video_enhance`）。
- [ ] **MF-05 · P0（原 P1）** — 与 MF-04 共用同一清理函数，视觉处理、跟随剪切与超分三条逐帧管线同样受影响；此外 `join` 超时后退出上下文时，仍可能释放读线程正在使用的解码器或 Capture，并删除临时目录。涉及 `core/video_io.py`（`VideoFrameStream`、`terminate_process_safely`）、`core/video_ops.py`（`_process_video_visual_pipeline`）、`core/tracker_crop.py`（`process_video_track_crop`）、`core/enhance_ops.py`（`process_video_enhance`）。

**P1 / P2 残余（17 项）**

<a id="mf-02"></a>

- [ ] **MF-02 · P1** — 批次已经隔离，但仍有两处残余：① 停止后立即重试时，旧 `Future` 已进入 `RUNNING` 但尚未拿到锁，`cancel()` 返回 `False` 却仍被重置为可重试状态，新批次再清空共享的取消事件，结果同一任务执行两次且终态显示“已完成”；② 在非重入锁内调用外部回调，回调再次进入 `TaskManager` 时会自锁。涉及 `core/task_manager.py`（`TaskManager.start_pending_tasks`、`stop_all`、`_run_single_task`、`_notify`）。
- [ ] **MF-03 · P2** — 默认输出目录已改用用户目录，但写权限探针引入了 [REG-08](#reg-08)；非 Windows 平台的引擎路径与完整性校验仍然互相矛盾，见 [REG-07](#reg-07)。涉及 `ui/main_window.py`（`resolve_default_output_dir`）、`core/enhance_ops.py`（`REALESRGAN_EXE`）。
- [ ] **MF-09 · P1** — 没有字幕流映射；长音轨会把容器时长拉长；VFR 检测只看前 40 帧，尾段存在盲区；视觉分支导出 WebM 时仍直接复制音频流（不转码），AAC 音轨实测导出失败。涉及 `core/video_ops.py`（`_process_video_visual_pipeline`）、`core/media_info.py`（`probe_media`）。
- [ ] **MF-10 · P1** — `MediaInfo.has_audio` 仍是布尔值、默认 `False`，探测失败时仍靠 stderr 文本猜测，没有区分“有 / 无 / 未知”三态。涉及 `core/media_info.py`（`MediaInfo`、`probe_media`）。
- [ ] **MF-11 · P1** — `imread_unicode` 的 uint16 快速路径跳过了 EXIF 方向转正；8 位灰度图被扩展为三通道；ICC 与 EXIF 元数据仍会丢失。涉及 `core/media_info.py`（`imread_unicode`、`imwrite_unicode`）。
- [ ] **MF-13 · P1** — 5 个 Qt 对话框关闭时在 GUI 线程同步 `wait` 5～8 秒，超时后不检查返回值就释放线程引用，存在销毁仍在运行的 `QThread` 的风险。涉及 `ui/pipeline_dialog.py`、`ui/enhance_dialog.py`、`ui/track_crop_dialog.py`、`ui/workflow_dialog.py`、`ui/undistort_dialog.py`。
- [ ] **MF-15 · P1** — 批量透视仍默认整批素材构图一致，没有区分不同视角的素材，也不要求逐个确认。涉及 `ui/perspective_dialog.py`（`PerspectiveDialog`）、`ui/workflow_dialog.py`（`CombinedWorkflowDialog`）。
- [ ] **MF-16 · P2** — `validate_quad_points` 已补齐角点合法性校验，但归一化坐标与像素坐标的契约在批量换算路径上没有统一，且缺少归一化输入的回归测试。涉及 `core/perspective.py`（`PerspectiveParams`、`resolve_points_for_shape`）。
- [ ] **MF-17 · P2** — 三种画布的拖放仍在主线程同步执行 `rglob`；两个透视入口仍在主线程同步调用 `probe_media`；大批量入队时每个文件启动一个 守护线程，没有有界线程池。涉及 `ui/drop_helpers.py`（`extract_dropped_media`）、`ui/perspective_dialog.py`（`PerspectiveDialog`）、`ui/workflow_dialog.py`（`CombinedWorkflowDialog`）、`core/task_manager.py`（`TaskManager.add_task`）。
- [ ] **MF-20 · P1** — 64 MP 输出的 LUT 约 977 MiB，48 MP ONNX 拼接累加数组约 732 MiB，NCNN 每批至少 4 帧，叠加并发池后仍没有纳入真实的总字节预算。涉及 `core/perspective.py`（`build_perspective_maps`）、`core/enhance_ops.py`（`compute_adaptive_enhance_batch_size`、`OnnxSuperResRunner`）。
- [ ] **MF-21 · P1** — 预览与导出已共用引擎入口，但模型缓存 `get_cached_onnx_runner` 以小写路径作为键：大小写敏感卷上不同文件会撞键，模型文件被替换后仍沿用旧 Session。涉及 `core/enhance_ops.py`（`get_cached_onnx_runner`）。
- [ ] **MF-22 · P1** — `OnnxSuperResRunner` 已识别 FP16 与 NHWC，但多输入模型与固定尺寸模型的倍率校验仍缺少入队前的拒绝与说明，也没有覆盖这些形态的回归测试。涉及 `core/enhance_ops.py`（`OnnxSuperResRunner`）、`ui/enhance_dialog.py`。
- [ ] **MF-23 · P1** — GeoCalib 下载地址仍指向可变的 `main` 分支；Real-ESRGAN 压缩包没有包级哈希，解压后逐文件覆盖部署，并非原子发布。涉及 `setup_engines.py`（`setup_geocalib`、`setup_realesrgan`）、`core/integrity.py`（`safe_extract_zip`）。
- [ ] **MF-24 · P2** — Lensfun 与 GeoCalib 的初始化已加锁，但没有首次并发加载的屏障测试，加载失败后的错误来源与重试路径也没有回归验证。涉及 `core/lensfun_db.py`（`LensfunDatabase.ensure_loaded`、`get_lensfun_db`）、`core/geocalib_ai.py`（`_get_session`、`get_geocalib_last_error`）。
- [ ] **MF-25 · P2** — 预处理已改为等比缩放加 padding，但 padding 偏移在视场角与姿态反投影中的补偿缺少超宽 / 超高样本的数值误差验证。涉及 `core/geocalib_ai.py`（`estimate_camera_geocalib`）。
- [ ] **MF-26 · P2** — `EnhanceParams` 中的 `sharpen_strength`、`clarity_strength`、`denoise_strength` 仍没有被增强流程使用；所有步骤都不兼容时 `if adapted` 分支仍静默保留旧步骤列表；该适配函数还引入了 [REG-02](#reg-02)。涉及 `core/pipeline.py`（`build_preset_template`、`_clone_options_for_step`）、`ui/pipeline_dialog.py`（`PipelineDialog._adapt_steps_to_media_type`）、`core/enhance_ops.py`（`EnhanceParams`）。
- [ ] **MF-27 · P2** — CI 只在单一 Ubuntu 环境运行一个测试文件，依赖未锁定，也没有超时保护；`tests/verify_*.py` 仍无法被 pytest 自动发现。详见[测试与 CI 覆盖盲区](#test-gaps)。涉及 `tests/`、`requirements.txt`、`.github/workflows/ci.yml`。

<a id="regressions"></a>

### 四、`5114809` 复验新引入回归清单（REG-01～REG-09）

**P1：必崩 / 高危（7 项）**

<a id="reg-01"></a>

- [ ] **REG-01 · P1 · `AttributeError`** — `core/video_io.py`（`adapt_encoder_for_hdr`）读取 `caps.hevc_nvenc`、`caps.hevc_qsv`、`caps.hevc_amf`，而 `core/hardware.py`（`HardwareCapabilities`，对照、不改动）的真实字段是 `nvenc_hevc`、`qsv_hevc`、`amf_hevc`。HDR / 10-bit 素材使用默认 H.264 编码时直接抛出 `AttributeError`。

<a id="reg-02"></a>

- [ ] **REG-02 · P1 · `NameError`** — `ui/pipeline_dialog.py`（`PipelineDialog._adapt_steps_to_media_type`）引用了未导入的 `ImageProcessOptions` 与 `EnhanceParams`，在图片与视频之间切换模板时两条分支都会直接抛出 `NameError`。

<a id="reg-03"></a>

- [ ] **REG-03 · P1 · FFmpeg 9 不兼容** — `core/video_io.py`（`VideoFrameStream._open_ffmpeg`）向共享解码器传入 FFmpeg 9 已移除的 `-vsync cfr`，实测报 `Unrecognized option` 并以退出码 8 退出；HDR→SDR 转换还硬依赖未经探测的 `zscale` 滤镜，缺少该滤镜的构建上 HDR 分析与处理会直接失败。

<a id="reg-04"></a>

- [ ] **REG-04 · P1 · 交付截断成品** — `core/video_io.py`（`VideoFrameStream.read`）把解码器非零退出与不完整的半帧一律当作正常 EOF。视觉处理与跟踪只检查“至少写出 1 帧”，超分只比较已读帧数与已写帧数，断源或解码报错后仍会把截断视频作为成功成品发布。

<a id="reg-05"></a>

- [ ] **REG-05 · P1 · VFR 锚点错帧** — `ui/track_crop_dialog.py`（`TrackCropDialog`）按 OpenCV 源帧序号保存锚点与关键帧，`core/tracker_crop.py`（`track_video_trajectory_with_status`）却在 CFR 重采样序列上用同一整数取帧。VFR 素材上目标框会初始化到错误的帧和物体上。

<a id="reg-06"></a>

- [ ] **REG-06 · P1 · 慢任务被误杀** — `core/enhance_ops.py`（`process_video_enhance`）发送队尾标记后只给编码线程硬编码 30 秒清空积压，CPU 上的 ONNX 推理或慢速磁盘上的合法慢任务会被强制判定失败。

<a id="reg-07"></a>

- [ ] **REG-07 · P1 · 引擎校验与执行路径矛盾** — `core/integrity.py`（`_required_realesrgan_files`、`verify_realesrgan_integrity`）无条件校验 Windows 版 `realesrgan-ncnn-vulkan.exe` 的哈希，而 `core/enhance_ops.py`（`REALESRGAN_EXE`）在非 Windows 平台查找无后缀二进制，按指引安装的 POSIX 环境必定校验失败并回退；Windows 上的必需文件清单还强绑 `x4plus` 权重。

**P2：新回归（2 项）**

<a id="reg-08"></a>

- [ ] **REG-08 · P2 · 写探针误删用户文件** — `ui/main_window.py`（`resolve_default_output_dir`）在候选目录中对固定文件名 `.mf_write_probe` 先写入空内容再删除，会截断并删除用户预先存在的同名文件。

<a id="reg-09"></a>

- [ ] **REG-09 · P2 · 原图融合双重有损** — `core/enhance_ops.py`（`process_video_enhance`）的 Real-ESRGAN 视频原图融合改为读取 JPEG（quality=95）临时副本，取代原先直接使用内存中解码的原帧，最终编码前额外经过一次 JPEG 有损压缩，画质下降。

<a id="test-gaps"></a>

### 五、测试与 CI 覆盖盲区

- **`tests/test_roadmap_mf01_to_mf27.py`**：没有覆盖已存在目标的发布碰撞与大小写不敏感卷（MF-01）、`RUNNING` 状态下的停止后重试竞态（MF-02）、不读 `stdin` 子进程的清理阻塞（MF-04 / MF-05）、满队列取消、仍在运行的 `QThread` 关闭（MF-13），以及 UI 模板切换（因此漏掉 REG-02 的两处 `NameError`）。
- **`tests/verify_v11_audit_fixes.py`**：名为 VFR 用例，实际测的是 CFR 素材（漏掉 REG-05）；显式指定 HEVC 编码，绕过了默认 H.264 路径上的 `AttributeError`（漏掉 REG-01）；开局强制要求本机外部模型，且未接入 CI。
- **`.github/workflows/ci.yml`**：只在单一 Ubuntu 环境运行一个测试文件；依赖未锁定；没有作业或用例级超时保护，卡死类缺陷会拖死流水线而不是快速失败；没有覆盖 Windows、FFmpeg 9 或缺少 `zscale` 的构建（漏掉 REG-03）。

<a id="next-plan"></a>

### 六、下一轮精准补刀计划

三刀按顺序合入。以下 **7 个文件跨批次共享，必须串行协调**（由各条目明细中的“涉及”文件自动推导）：`core/task_manager.py`（第 1 刀 MF-01 → 第 2 刀 MF-02 → 第 3 刀 MF-17）、`ui/pipeline_dialog.py`（第 1 刀 MF-01 / REG-02 → 第 2 刀 MF-26 → 第 3 刀 MF-13）、`core/enhance_ops.py`（第 1 刀 MF-04 / MF-05 → 第 2 刀 MF-06 / MF-21 / MF-26 / REG-06 / REG-09 → 第 3 刀 MF-03 / MF-20 / MF-22 / REG-07）、`core/video_ops.py`（第 1 刀 MF-05 → 第 2 刀 MF-09）、`core/tracker_crop.py`（第 1 刀 MF-05 → 第 2 刀 MF-18 / MF-19 / REG-05）、`ui/track_crop_dialog.py`（第 2 刀 REG-05 → 第 3 刀 MF-13）、`ui/main_window.py`（第 2 刀 REG-08 → 第 3 刀 MF-03）。后一刀必须基于前一刀合入后的 `main` 开分支，并以第 3 刀的回归测试作为最终验收。

**第 1 刀：止血（2 个 P0 链路 + 4 个必崩 / 截断）**

- 目标：MF-01、MF-04、MF-05、REG-01、REG-02、REG-03、REG-04。
- 涉及文件（需修改）：`core/atomic_io.py`、`core/task_manager.py`、`ui/pipeline_dialog.py`、`core/video_io.py`、`core/enhance_ops.py`、`core/video_ops.py`、`core/tracker_crop.py`。
- 对照文件（不改动）：`core/hardware.py`（REG-01 字段名对照）。
- 做法：发布改为不覆盖的排他原子发布，队列与任务链共用一套按卷真实大小写规则归一的预留表；清理顺序改为先 `terminate` 并限时回收子进程，再关闭管道、回收读线程、最后删除临时目录；修正 HEVC 字段名；补齐 `ImageProcessOptions`、`EnhanceParams` 导入；用兼容 FFmpeg 9 的方式替代 `-vsync cfr` 并在启动前探测 `zscale`；`VideoFrameStream.read` 严格区分正常 EOF 与非零退出 / 半帧。
- 验收门槛：已存在目标与大小写不同的同名目标均不被覆盖；不读 `stdin` 且永不退出的子进程在 5 秒内被清理；HDR 默认 H.264 与模板切换不再抛异常；FFmpeg 9 下 VFR / HDR 解码成功；解码器以非零码退出时任务判定失败且不发布成品。

**第 2 刀：并发与成品正确性收口**

- 目标：MF-02、MF-06、MF-09、MF-10、MF-11、MF-18、MF-19、MF-21、MF-26、REG-05、REG-06、REG-08、REG-09。
- 涉及文件（需修改）：`core/task_manager.py`、`core/enhance_ops.py`、`core/video_ops.py`、`core/media_info.py`、`core/tracker_crop.py`、`core/pipeline.py`、`ui/pipeline_dialog.py`、`ui/track_crop_dialog.py`、`ui/main_window.py`。
- 做法：`TaskManager` 引入执行代次隔离，回调移到锁外；删除对正常慢消费的固定 30 秒超时，改为“有进展即续期 + 取消信号”；原图融合使用无损中间数据；ONNX 缓存按真实文件身份与修改时间建键；VFR 锚点与关键帧改用时间戳映射；补字幕映射、长音轨裁剪与视觉分支 WebM 音频转码；音轨状态改为三态；16 位图像 EXIF 转正并保留灰度通道数；写探针改用唯一临时文件；锚点缺失时要求重新确认；溢出缓存设配额并提供反向进度；清理不生效的模板字段，空适配时明确提示。
- 验收门槛：真实线程池控制时序下，停止后重试同一任务只执行 1 次；CPU ONNX 慢任务不被误杀；VFR 素材的锚点帧内容与界面所选一致；预存的 `.mf_write_probe` 文件不受影响；截断视频不能通过 MF-06 的帧数比对。

**第 3 刀：UI 生命周期、内存预算、平台契约与回归锁定**

- 目标：MF-03、MF-13、MF-15、MF-16、MF-17、MF-20、MF-22、MF-23、MF-24、MF-25、MF-27、REG-07。
- 涉及文件（需修改）：`ui/main_window.py`、`core/enhance_ops.py`、`ui/pipeline_dialog.py`、`ui/enhance_dialog.py`、`ui/track_crop_dialog.py`、`ui/workflow_dialog.py`、`ui/undistort_dialog.py`、`ui/perspective_dialog.py`、`core/perspective.py`、`ui/drop_helpers.py`、`core/task_manager.py`、`setup_engines.py`、`core/integrity.py`、`core/lensfun_db.py`、`core/geocalib_ai.py`、`tests/`、`requirements.txt`、`.github/workflows/ci.yml`。
- 做法：运行中的 `QThread` 托管到 `finished` 信号后再释放；拖放与探测改为有界后台池；按真实峰值字节数做内存预算；引擎完整性清单按平台与模型对齐；GeoCalib 锁定不可变版本，引擎包加包级哈希并原子部署；补齐并发加载、超宽样本、多输入 ONNX 的测试；把本轮复现的 8 个反例（发布覆盖、`stdin` 阻塞清理、停止后重试双执行、HDR 字段名、模板导入、解码器非零退出、FFmpeg 9 兼容、VFR 锚点）全部固化为 CI 自动回归。
- 验收门槛：关闭任一对话框时 GUI 线程不阻塞且无活线程被销毁；上千文件拖放期间界面保持响应；POSIX 安装后完整性校验通过；CI 覆盖 Ubuntu 与 Windows、锁定依赖、设置超时，并对上述 8 个反例全部给出红→绿证据。

---

<a id="license"></a>

## 许可证

MIT License。依赖并致谢 [GeoCalib](https://github.com/cvg/GeoCalib)、[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 与 [Lensfun](https://github.com/lensfun/lensfun)。
