# MediaFactory · 视界工厂

本地硬件加速的桌面图片与视频处理工具，集成光学矫正、透视拉平、智能跟随剪切、新一代 ONNX GPU AI 超分和可交互任务链。界面基于 PySide6，图像与视频处理基于 OpenCV、FFmpeg 与 ONNX Runtime。

- [核心功能](#features)
- [目录结构](#layout)
- [安装与运行](#quickstart)
- [测试与 CI](#testing)
- [审计问题与回归闭环清单](#roadmap)
- [许可证](#license)

<a id="features"></a>

## 核心功能

- **镜头去畸变与自动扶正**：GeoCalib AI 相机标定、Lensfun 镜头库（1,100+ 支实测镜头）、直线守护防止误弯、已裁剪画幅光心还原、3 点画线标定。
- **四点透视拉平**：支持图片与视频，适合拍平黑板、白板与文档。去畸变与透视映射融合为一张 `float32` 查找表，只做一次重采样；批量任务统一按归一化四角点安全缩放并在多文件时弹出构图确认。
- **跟随剪切**：人物 / 物体自动跟踪、云台式死区防抖、亚像素裁剪，按时间戳精确映射 VFR 锚点与关键帧，目标离开画面后保持稳定并在重新出现时全画面重新捕获。
- **新一代 ONNX GPU AI 画质增强（照片 / 视频双轨）**：
  - 彻底取代旧版 Real-ESRGAN NCNN Vulkan 外部 `.exe` 进程与临时 JPG 目录，全平台统一采用纯内存 ONNX Runtime 流水线（Windows 默认 DirectML 免配置支持 NVIDIA / AMD / Intel 全系 GPU；Linux / macOS 自动使用 ONNX Runtime CPU / CUDA）。
  - **照片轨**：默认 `purephoto-realplksr`（RealPLKSR 大核高速精修）与旗舰 `nomos2-hq-dat2`（DAT-2 双聚合 Transformer）、`realwebphoto-v4-dat2`（微信/网页压图修复）。
  - **视频轨**：默认 `nomos8k-span`（NTIRE 2024 SPAN 高效超分）、`span-x2-fast`（原生 2× 极速）、`clearreality-span`（文档/板书清晰化），内置平坦区伪影守门员（Artifact Guard）并支持导入自定义 `.onnx` 模型（入队前契约校验）。
- **可交互任务链**：多个处理步骤自由串联，可在运行时弹窗确认；支持深色 / 浅色主题与完整中 / 英双语界面切换。

<a id="layout"></a>

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `main.py` | 程序入口 |
| `start.bat` | Windows 一键启动脚本 |
| `setup_engines.py` | 下载并校验 GeoCalib 与新一代 ONNX 超分模型（锁定不可变 commit 与 SHA-256） |
| `core/` | 处理核心：原子发布、任务队列、媒体探测、视频读写、去畸变、透视、跟踪、ONNX 超分、完整性校验 |
| `ui/` | PySide6 主窗口、功能对话框、异步拖放、双语词典与非阻塞线程安全托管器 |
| `engines/lensfun/` | 随仓库提供的 Lensfun 镜头数据库（XML） |
| `tests/` | 自动化回归测试套件与专项集成验证脚本 |
| `.github/workflows/ci.yml` | GitHub Actions 双平台（Ubuntu + Windows）持续集成配置 |

<a id="quickstart"></a>

## 安装与运行

```bash
pip install -r requirements.txt
python setup_engines.py   # 下载并校验 GeoCalib 与 6 款内置 ONNX 超分模型
python main.py            # Windows 也可双击 start.bat
```

- 仓库内只跟踪 Lensfun 镜头库（`engines/lensfun/`）。GeoCalib 与内置 ONNX 超分模型由 `setup_engines.py` 下载到 `engines/` 下对应子目录并强制做 SHA-256 核验，不纳入版本控制。
- Windows 默认通过 `requirements.txt` 安装 `onnxruntime-directml`，无需配置 CUDA Toolkit 即可启用显卡加速；Linux / macOS 自动安装 `onnxruntime`，全平台校验逻辑完全一致。
- FFmpeg 优先使用 `PATH` 中的版本，找不到时回退到 `imageio-ffmpeg` 自带的二进制；目录探测优先 `ffprobe` JSON 结构化解析，缺失时平滑回退 `ffmpeg -i`。

<a id="testing"></a>

## 测试与 CI

```bash
QT_QPA_PLATFORM=offscreen pytest -v --timeout=60 tests/test_roadmap_mf01_to_mf27.py
```

- `tests/test_roadmap_mf01_to_mf27.py`：纯 CPU 自动化回归套件（23 组用例覆盖全部 MF-01～MF-27 与 REG-01～REG-09），由 GitHub Actions（`.github/workflows/ci.yml`）在 **Ubuntu + Windows** 双平台矩阵自动运行，并配置作业级（15 分钟）与单用例级（60 秒）超时保护。
- `tests/verify_*.py`：端到端集成验证脚本，供本地功能与真机 GPU 引擎验证使用。

---

<a id="roadmap"></a>

## 审计问题与回归闭环清单

> 基于 `main @ 5114809` 交叉复验发现的全部 27 项审计条目（MF-01～MF-27）与 9 项新引入回归（REG-01～REG-09），本分支已按三轮计划全部闭环，并为每一项补齐自动化回归测试验证。下文仅写相对文件路径与函数 / 类 / 字段名。

<a id="overview"></a>

### 总览

**MF-01～MF-27 闭环状态**

| 状态 | 数量 | 条目 |
| --- | ---: | --- |
| 已闭环 `[x]` | 27 | MF-01～MF-27 |
| 待处理 `[ ]` | 0 | — |
| **合计** | **27** | **全部 27 / 27 已闭环** |

**`5114809` 回归项（REG-01～REG-09）闭环状态**

| 严重度 | 数量 | 已闭环 | 条目 |
| --- | ---: | ---: | --- |
| **P1** | 7 | 7 | REG-01～REG-07 |
| **P2** | 2 | 2 | REG-08、REG-09 |
| **合计** | **9** | **9** | **全部 9 / 9 已闭环** |

---

<a id="mf-all"></a>

### 一、MF-01～MF-27 闭环明细（27 / 27）

**P0 阻断项（3 项）**

- [x] **MF-01 · P0** — 排他原子发布与进程级路径预留：`core/atomic_io.py`（`publish_staged_file`、`staged_output_path`）默认改为不覆盖的排他发布（优先 `os.link` + `unlink`，跨卷回退 `O_CREAT|O_EXCL` 排他拷贝），并新增 `is_case_insensitive_dir`、`normalize_path_key` 与进程级 `claim_unique_output_path`/`release_output_path`，`TaskManager` 与 `execute_pipeline` 共用同一全局预留表，大小写不敏感卷与已存在目标均绝不静默覆盖。
- [x] **MF-04 · P0** — 安全进程终止顺序：`core/video_io.py`（`terminate_process_safely`）改为先 `terminate()` / `kill()` 并限时 `wait()` 回收子进程，再关闭 `stdin`/`stderr`/`stdout`，不读 `stdin` 且永不退出的子进程在 5 秒内可靠回收。
- [x] **MF-05 · P0** — 逐帧管线与读线程安全收尾：`core/video_io.py`（`VideoFrameStream`）新增 `abort()` 与 `_cap_lock`；`core/video_ops.py`、`core/tracker_crop.py`、`core/enhance_ops.py` 退出与异常时均先调用 `stream.abort()` 唤醒阻塞管道、再 `join()` 读线程，最后释放解码器并清理临时目录。

**P1 / P2 全部条目（24 项）**

- [x] **MF-02 · P1** — 队列执行代次隔离与锁外回调：`core/task_manager.py`（`MediaTask.generation`、`start_pending_tasks`、`stop_all`、`_run_single_task`）引入每代次独立 `cancel_event` 与代次校验，`stop_all` 不对已运行的 `Future` 提前重置 `submitted`，彻底消除停止后立即重试导致的双执行；全部 `_notify` 移出锁外消除自锁。
- [x] **MF-03 · P2** — 可写默认目录与跨平台引擎契约：`ui/main_window.py`（`resolve_default_output_dir`）改用唯一临时写探针（详见 [REG-08](#reg-08)）；超分全面迁移至跨平台 ONNX Runtime（详见 [REG-07](#reg-07)）。
- [x] **MF-06 · P1** — 完整帧数与解码错误校验：随 [REG-04](#reg-04) 修复，`VideoFrameStream.read` 在解码异常或半帧截断时严格抛 `RuntimeError`，`core/enhance_ops.py`（`process_video_enhance`）独立捕获读线程异常并在编码结束后校验完整帧数，截断视频不再被发布。
- [x] **MF-07 · P1** — 直转剪辑与倍速叠加：`core/video_ops.py`（`_process_video_ffmpeg_direct`）输入侧先裁切再统一变速，0.5× 与 2× 时长与尾帧准确。
- [x] **MF-08 · P1** — WebM 容器编解码协同：`core/video_io.py`（`resolve_container_video_codec`、`select_container_audio_args`）与 `core/video_ops.py` 统一在 WebM 容器下切换 VP9 + Opus，直转与逐帧管线均通过实测。
- [x] **MF-09 · P1** — 字幕映射、长音轨裁剪与全段 VFR 检测：`core/media_info.py`（`probe_media`、`_sample_pts_vfr`）扩展片头/中段/尾段三窗口 VFR 检测并解析字幕流与音轨时长；`core/video_ops.py`、`core/enhance_ops.py`、`core/tracker_crop.py` 在双输入音频侧按视频时长添加 `-t` 截断超长音轨（不加 `-shortest`），MKV 自动映射 `-map 1:s? -c:s copy`，视觉分支导出 WebM 自动转码 Opus。
- [x] **MF-10 · P1** — 音轨三态模型：`core/media_info.py`（`MediaInfo`、`probe_media`）优先使用 `ffprobe` JSON，明确区分 `audio_state` 三态（`"present"` / `"absent"` / `"unknown"`）及 `has_audio: Optional[bool]`，三条视频管线统一按三态映射音轨。
- [x] **MF-11 · P1** — 16 位 EXIF 转正、灰度通道与 ICC/EXIF 保真：`core/media_info.py`（`imread_unicode`、`imwrite_unicode`、`extract_image_metadata`）为 `uint16` 快速路径补齐 EXIF 方向无损转正，新增 `preserve_grayscale` 保留 2D 灰度单通道，并通过 Pillow 透传 ICC 色彩配置与已复位方向的 EXIF 元数据（接入 `core/image_ops.py`）。
- [x] **MF-12 · P1** — 负亮度反折消除与 LUT 加速：`core/image_ops.py`（`_apply_transform_and_color`）采用 `cv2.LUT` / 浮点裁剪，彻底消除暗部反折并完整保留 Alpha 通道。
- [x] **MF-13 · P1** — 对话框 `QThread` 非阻塞安全托管：新增 `ui/thread_guard.py`（`retire_qthread`），接入 `ui/pipeline_dialog.py`、`ui/enhance_dialog.py`、`ui/track_crop_dialog.py`、`ui/workflow_dialog.py`、`ui/undistort_dialog.py`，关闭对话框时不阻塞 GUI 主线程，运行中的线程托管至 `finished` 后再安全释放。
- [x] **MF-14 · P1** — 联合工作流保留 Lensfun 标定：`ui/workflow_dialog.py`（`CombinedWorkflowDialog`）通过 `diagnosis_to_params` 完整保留 `lensfun_profile`。
- [x] **MF-15 · P1** — 批量透视构图差异确认：`ui/perspective_dialog.py` 与 `ui/workflow_dialog.py` 在多文件批量入队前检测分辨率/构图差异并弹窗要求用户明确确认。
- [x] **MF-16 · P2** — 归一化四角点批量契约：`core/perspective.py`（`PerspectiveParams`、`resolve_points_for_shape`）与两个透视对话框统一以 `normalized=True` 坐标跨分辨率换算，并补齐回归测试。
- [x] **MF-17 · P2** — 拖放异步扫描与有界探测池：`ui/drop_helpers.py`（`dispatch_dropped_urls`）与 `ui/interactive_canvas.py` 将三种画布的目录拖放统一迁移至后台 `AsyncMediaScanWorker`；`ui/perspective_dialog.py`、`ui/workflow_dialog.py` 及 `core/task_manager.py`（`_probe_pool`）均使用 4 线程有界线程池探测，不阻塞主线程。
- [x] **MF-18 · P1** — 前缀溢出磁盘配额与反向追踪进度：`core/tracker_crop.py`（`track_video_trajectory_with_status`）新增 `prefix_disk_budget_bytes` 配额上限保护（超限即报错并清理临时目录），并在反向回溯阶段持续上报进度回调。
- [x] **MF-19 · P2** — 锚点帧缺失显式报错：`core/tracker_crop.py`（`track_video_trajectory_with_status`）在锚点帧超出实际可读帧数时直接抛出 `ValueError` 提示重新定位确认，不再静默将旧框套用到尾帧。
- [x] **MF-20 · P1** — 真实峰值内存预算：`core/perspective.py`（`build_perspective_maps`）全链路改用 `float32` 计算 LUT 并加入像素上限保护；`core/enhance_ops.py` 将 `STRIP_REDUCE_THRESHOLD_PIXELS` 下调至 `12_000_000`，`compute_adaptive_enhance_batch_size` 同时计入输入帧与输出帧字节预算。
- [x] **MF-21 · P1** — ONNX 模型缓存键感知文件替换：`core/enhance_ops.py`（`get_cached_onnx_runner`）以 `(normalize_path_key, st_dev, st_ino, st_size, st_mtime_ns, known_scale)` 建键，区分大小写敏感卷并即时感知同名替换。
- [x] **MF-22 · P1** — 自定义 ONNX 入队前契约校验：`core/enhance_ops.py` 新增 `validate_onnx_superres_model` 并接入 `ui/enhance_dialog.py`，入队前即拒绝多输入、非 4D/RGB 或不合法固定尺寸模型并给出明确提示。
- [x] **MF-23 · P1** — 不可变依赖源与原子部署：`setup_engines.py` 将 `GEOCALIB_URL` 固定到不可变 commit SHA（`be336ae0c41faa403940fc52e5b95deefcd628cc`），所有内置 ONNX 模型均锁定固定 commit、先下载至临时文件再 SHA-256 校验后原子发布；`core/integrity.py` 保留 ZipSlip 校验与哈希白名单。
- [x] **MF-24 · P2** — 并发冷启动与失败重试回归：补齐 `LensfunDatabase.ensure_loaded` 6 线程 `threading.Barrier` 并发冷启动与 `get_geocalib_last_error` 回归测试。
- [x] **MF-25 · P2** — 超宽 / 超高画面 GeoCalib 精度验证：补齐 3:1 超宽与 1:3 超高合成投影场反算俯仰/滚转/焦距数值误差测试（均 < 1.5°）。
- [x] **MF-26 · P2** — 清理未消费模板死字段与空适配提示：移除 `EnhanceParams` 上未生效的 `preset` / `denoise_strength` / `sharpen_strength` / `sharpen_threshold` / `clarity_strength` / `vibrance` 字段及死模板；`ui/pipeline_dialog.py`（`_adapt_steps_to_media_type`）在无兼容步骤时明确回退并输出日志提示。
- [x] **MF-27 · P2** — 双平台 CI、依赖约束与超时保护：`.github/workflows/ci.yml` 升级为 `ubuntu-latest` + `windows-latest` 双平台矩阵，配置 15 分钟作业超时与 `pytest --timeout=60`；`requirements.txt` 为核心依赖补充明确版本上下界。

---

<a id="regressions"></a>

### 二、`5114809` 回归项闭环明细（REG-01～REG-09，9 / 9）

<a id="reg-01"></a>

- [x] **REG-01 · P1 · `AttributeError`** — `core/video_io.py`（`adapt_encoder_for_hdr`）修正为读取 `HardwareCapabilities` 真实字段 `caps.nvenc_hevc` / `caps.qsv_hevc` / `caps.amf_hevc`，HDR / 10-bit 素材默认 H.264 自动升级 HEVC 并纳入回归测试。

<a id="reg-02"></a>

- [x] **REG-02 · P1 · `NameError`** — `ui/pipeline_dialog.py` 补齐 `ImageProcessOptions` 与 `EnhanceParams` 导入，图片与视频间模板切换纳入回归测试。

<a id="reg-03"></a>

- [x] **REG-03 · P1 · FFmpeg 9 兼容与滤镜探测** — `core/video_io.py` 新增 `probe_ffmpeg_features`，优先输出 `-fps_mode cfr`（兼容 FFmpeg 5.1～9+），启动前探测 `zscale+tonemap` / `colorspace` 并在缺失时平滑降级。

<a id="reg-04"></a>

- [x] **REG-04 · P1 · 禁止交付截断成品** — `core/video_io.py`（`VideoFrameStream.read`）严格区分正常 EOF 与解码器非零退出 / 半帧截断，异常时直接抛 `RuntimeError` 中止发布。

<a id="reg-05"></a>

- [x] **REG-05 · P1 · VFR 锚点时间戳对齐** — `core/tracker_crop.py`（`TrackCropParams.init_time_sec`、`keyframe_times`）与 `ui/track_crop_dialog.py` 记录源帧真实时间戳，在 CFR 重采样流上按时间戳映射锚点与关键帧序号。

<a id="reg-06"></a>

- [x] **REG-06 · P1 · 消除慢任务 30 秒误杀** — `core/enhance_ops.py`（`process_video_enhance`）取消固定 30 秒硬超时，改为响应取消信号并持续等待编码线程正常排空，CPU ONNX 慢任务不再被误杀。

<a id="reg-07"></a>

- [x] **REG-07 · P1 · 全平台统一引擎校验** — 彻底移除仅限 Windows `.exe` 的 Real-ESRGAN NCNN 校验与执行路径矛盾，全平台统一采用纯 `.onnx` 模型文件与 `SUPERRES_MODEL_SHA256` 校验。

<a id="reg-08"></a>

- [x] **REG-08 · P2 · 写探针零副作用** — `ui/main_window.py`（`resolve_default_output_dir`）改为使用 `tempfile.NamedTemporaryFile(prefix=".mf_write_probe_", delete=True)`，绝不触碰或删除用户已存在的 `.mf_write_probe` 文件。

<a id="reg-09"></a>

- [x] **REG-09 · P2 · 全内存无损原帧融合** — 视频 AI 超分全面迁移至纯内存 `OnnxSuperResRunner` 双缓冲流水线，原帧直接留在内存中与 AI 重建帧融合，不再读写临时 JPEG，彻底消除二次有损压缩。

---

<a id="license"></a>

## 许可证

MIT License。依赖并致谢 [GeoCalib](https://github.com/cvg/GeoCalib)、[OpenModelDB (DAT-2 / RealPLKSR / SPAN)](https://openmodeldb.info/) 与 [Lensfun](https://lensfun.github.io/)。
