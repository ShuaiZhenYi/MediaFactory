"""视界工厂 (MediaFactory) 中/英双语实时国际化引擎（持久化保存 + 全弹窗自动热切换）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTextEdit,
    QWidget,
)

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
_CURRENT_LANG: str = "zh"
_FILTER_INSTANCE: Optional["_I18nAutoEventFilter"] = None


def get_language() -> str:
    return _CURRENT_LANG


def is_english() -> bool:
    return _CURRENT_LANG == "en"


def load_saved_language() -> str:
    try:
        if _CONFIG_PATH.is_file():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
            lang = str(data.get("language", "zh")).lower()
            if lang in ("zh", "en"):
                return lang
    except Exception:
        pass
    return "zh"


def save_language(lang: str) -> None:
    try:
        data = {}
        if _CONFIG_PATH.is_file():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        data["language"] = lang
        _CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


# 精准短语词典（按最长优先自动匹配，覆盖主界面与全部工作台）
ZH_TO_EN: Dict[str, str] = {
    # 品牌与主窗口
    "视界工厂 MediaFactory": "MediaFactory",
    "视界工厂": "MediaFactory",
    "开始队列": "Start Queue",
    "停止": "Stop",
    "清除已完成": "Clear Done",
    "清空列表": "Clear All",
    "输出目录": "Output",
    "硬件加速": "Hardware",
    "浅色": "Light",
    "深色": "Dark",
    "智能视觉": "SMART VISION",
    "图像处理": "IMAGE",
    "视频处理": "VIDEO",
    "智能任务链": "Task Pipeline",
    "多步串联 · 运行前交互确认": "Multi-step · Interactive",
    "四点透视拉平": "Perspective Rectify",
    "黑板 / 白板 / 文档平面矫正": "Blackboard & doc flatten",
    "镜头去畸变": "Lens Undistort",
    "AI 标定 · 实测镜头库 · 移轴": "AI Calib · Lensfun · Upright",
    "跟随剪切": "Follow Crop",
    "目标锁定 · 云台防抖 · 出画重捕": "Track · Gimbal · Re-Acquire",
    "画质增强": "AI Enhance",
    "DAT-2 照片旗舰 / SPAN 视频超清": "DAT-2 Photo / SPAN Video SR",
    "平坦区防假纹保护:": "Artifact Guard:",
    "AI 重建融合强度:": "AI Blend:",
    "运行真实 AI 对比预览": "Run AI Preview",
    "去畸变与拍平融合": "Undistort + Rectify",
    "两步合一 · 单次重映射输出": "Single-pass combined LUT",
    "图片格式转换": "Image Convert",
    "缩放与调色": "Resize & Color",
    "分辨率缩放 · 旋转 · 锐化调色": "Resize · Rotate · Color",
    "视频格式转换": "Video Convert",
    "MP4 / MKV / MOV / WebM 硬编": "MP4 / MKV / MOV / WebM",
    "剪辑与压缩": "Trim & Compress",
    "片段裁切 · 倍速 · 码率控制": "Trim · Speed · Bitrate",
    "视频转 GIF": "Video to GIF",
    "自适应调色板高清动图": "Adaptive palette GIF",
    "提取音频": "Extract Audio",
    "留空默认使用上方内置新一代照片 / 视频 ONNX 模型": "Leave blank to use built-in ONNX model above",
    "拖入图片或视频开始处理": "Drop images or videos here to start",
    "支持多文件批量队列、多步任务链编排，或从左侧选择专业工具": "Batch queue, multi-step pipelines, or pick a tool from the sidebar",
    "四点拉平": "Perspective",
    "输出路径": "Output Dir",
    "更改": "Browse",
    "检测硬件中...": "Detecting hardware...",
    "文件": "File",
    "功能": "Task",
    "媒体信息": "Media Info",
    "参数配置": "Settings",
    "进度": "Progress",
    "硬件引擎 / 速度": "Engine / Speed",
    "状态": "Status",
    "就绪": "Ready",
    "等待中": "Pending",
    "处理中": "Running",
    "已完成": "Done",
    "失败": "Failed",
    "已取消": "Canceled",
    # 通用弹窗操作
    "选择文件...": "Open File...",
    "选择图片/视频...": "Open Media...",
    "选择视频/图片...": "Open Media...",
    "添加文件": "Add Files",
    "清空": "Clear",
    "撤销": "Undo",
    "复位缩放": "Reset Zoom",
    "取消": "Cancel",
    "关闭": "Close",
    "确定": "OK",
    "套用": "Apply",
    "清除": "Clear",
    "加入任务队列": "Add to Queue",
    "立即执行": "Run Now",
    "立即增强": "Enhance Now",
    "输出设置": "Export",
    "输出格式:": "Format:",
    "输出质量:": "Quality:",
    "画质/编码质量:": "Quality:",
    "输出格式与质量": "Output & Quality",
    "视频抽帧位置:": "Preview Frame:",
    "未选择文件（拖入图片或视频开始）": "No file selected (drop an image or video)",
    "未选择文件（可直接拖入视频或图片到下方黑框）": "No file selected (drop a video or image below)",
    "未选择文件（可直接拖入图片或视频到下方黑框）": "No file selected (drop an image or video below)",
    # 镜头去畸变
    "自动标定": "Auto Calibrate",
    "移轴扶正": "Auto Upright",
    "画线标定 (3点)": "Line Calib (3 pts)",
    "清空标定线": "Clear Lines",
    "显示 AI 优选参考线": "Show Detected Curves",
    "显示直线校验网格": "Show Alignment Grid",
    "光学标定诊断": "OPTICAL CALIBRATION",
    "等待加载文件...": "Waiting for media...",
    "置信度:": "Confidence:",
    "实测焦距 / 视角: --": "Focal / FOV: --",
    "相机/镜头: --": "Camera / Lens: --",
    "加载图片/视频后，GeoCalib AI 自动测算真实焦距、3D 倾角与畸变，并同步匹配 Lensfun 1100+ 实测镜头库。": "Load an image or video to calibrate focal length, tilt-shift angles, distortion, and match Lensfun profiles.",
    "AI 诊断后自动联动扶正与广角防拉肥（推荐，一步到位）": "Auto-apply upright & volume fix after calibration",
    "镜头曲线与实测库": "Lens Curve & Lensfun DB",
    "实测镜头库:": "Search DB:",
    "搜索镜头（GoPro / DJI / Sony / Canon）": "Search lens (GoPro / DJI / Sony / Canon)",
    "匹配型号:": "Lens Profile:",
    "当前模式：自由全阶多项式 (k1/k2/k3)": "Mode: Polynomial (k1 / k2 / k3)",
    "快速预设:": "Preset:",
    "自动推荐参数": "Auto Recommended",
    "无矫正 (原图)": "None (Original)",
    "手机 0.6x 超广角（轻度残余）": "Phone 0.6x Ultra-Wide (Mild)",
    "手机 0.5x 超广角（明显桶形）": "Phone 0.5x Ultra-Wide (Barrel)",
    "手机主摄轻微广角": "Phone Main Wide (Light)",
    "运动相机 (GoPro / DJI Wide)": "Action Cam (GoPro / DJI Wide)",
    "重度广角 / 鱼眼镜头": "Heavy Wide / Fisheye",
    "长焦轻度枕形畸变": "Telephoto Pincushion",
    "主畸变 k1:": "Radial k1:",
    "边缘补偿 k2:": "Edge k2:",
    "四角胡须 k3:": "Corner k3:",
    "自动裁切边缘黑角（取消勾选可看完整弯曲边界）": "Auto-crop black borders (uncheck to view curved edges)",
    "批量处理时，每个文件独立运行 AI 全维检测": "Run independent AI calibration per file in batch",
    "移轴扶正与广角比例": "Tilt-Shift & Wide Proportion",
    "等效焦距 FOV:": "Equiv. Focal:",
    "俯仰梯形 Pitch:": "Pitch:",
    "左右斜拍 Yaw:": "Yaw:",
    "地平线 Roll:": "Roll:",
    "边缘防拉肥模式:": "Volume Mode:",
    "绝对保直线模式（推荐，横竖斜线保持笔直）": "Rectilinear (Keep all lines straight)",
    "纯局部护脸（背景直线不弯，靠边人脸自然回正）": "Portrait Local Guard (Straight background)",
    "全局广角体积压缩 Panini（压边缘拉宽，微弯横线）": "Global Panini Volume Fix (Curves horizontals)",
    "防拉肥强度:": "Volume Fix:",
    "自动扶正": "Auto Upright",
    "重置角度与防拉肥": "Reset Angles",
    "已裁剪画幅光心还原": "Cropped Frame Optical Center",
    "该素材已被提前裁剪（例：原 1080×720 被裁成了 720×720）": "Input was pre-cropped (e.g. 1080x720 cropped to 720x720)",
    "裁剪前原尺寸:": "Original Size:",
    "原 16:9 横屏": "16:9",
    "原 4:3": "4:3",
    "原 9:16 竖屏": "9:16",
    "当前还原原镜头中心: cx=0.50, cy=0.50, 等效倍率=1.00x": "Optical Center: cx=0.50, cy=0.50, scale=1.00x",
    "🧠 自动推算该裁剪画幅的畸变与原光心": "Estimate Cropped Distortion & Center",
    # 跟随剪切
    "自动识别人物": "Auto Detect Subject",
    "实时裁切构图预览": "Crop Composition Preview",
    "在左侧画面拉框选中人物或物品，此处预览裁切效果": "Draw a box on the left to preview crop",
    "预计输出分辨率: --": "Output Resolution: --",
    "跟随剪切与云台平滑参数": "Tracking & Gimbal Settings",
    "输出画幅比例:": "Aspect Ratio:",
    "9:16 竖屏（抖音 / 小红书 / 短视频）": "9:16 Vertical (Reels / Shorts)",
    "3:4 竖版人像": "3:4 Portrait",
    "1:1 方形特写": "1:1 Square",
    "4:3 经典画幅": "4:3 Classic",
    "16:9 横屏跟拍特写": "16:9 Widescreen",
    "自由比例（按所拉绿框形状跟随）": "Free (Match drawn box)",
    "构图视野留白:": "Framing Scale:",
    "垂直构图微调:": "Vertical Bias:",
    "云台平滑阻尼:": "Gimbal Smooth:",
    "电影柔和跟拍（死区防抖+亚像素极稳，推荐）": "Cinematic (Deadband + Sub-pixel)",
    "标准云台（稳重丝滑，兼顾响应）": "Balanced Gimbal",
    "三脚架死区锁稳（小幅晃动镜头纹丝不动）": "Tripod Lock (Static on micro-motion)",
    "紧密跟随（适合快跑/球类高速运动）": "Tight (Fast motion)",
    "出画/遮挡后停稳等待，重入镜头自动全画面重捕获": "Hold & auto re-acquire if subject leaves frame",
    "开启缓慢动态跟焦（目标走远自动拉近）": "Enable subtle dynamic zoom",
    "试算跟随轨迹（拖时间轴检验）": "Preview Track Trajectory",
    "框选目标后可直接执行，或先试算轨迹校验全程锁定效果。": "Draw a box and run, or preview trajectory on the timeline.",
    # 智能任务链
    "源文件": "Source Files",
    "常用模板": "Templates",
    "追加处理步骤": "Add Steps",
    "执行步骤（自上而下依次传递）": "Pipeline Steps (Top to Bottom)",
    "执行监控与最终输出": "Execution & Output",
    "标记为「运行前确认」的步骤会在上一步完成后自动暂停，并基于最新输出画面弹出交互画布供框选确认。": "Steps marked 'Confirm' pause after the previous step and open an interactive canvas on the latest frame.",
    "广角视频跟拍竖屏（去畸变 → 跟随剪切 → 增强）": "Wide Video to Vertical (Undistort → Follow Crop → Enhance)",
    "先裁剪跟拍 → 后偏心去畸变 → 增强": "Follow Crop → Cropped Undistort → Enhance",
    "广角黑板精修（去畸变 → 四点拍平 → 超清）": "Blackboard Polish (Undistort → Perspective → Enhance)",
    "老旧模糊视频翻新（2x 超分 → HEVC 压缩）": "Old Video Restore (2x Super-Res → HEVC)",
    "照片精修打包（去畸变 → 超清 → 缩放转换）": "Photo Polish (Undistort → Enhance → Resize)",
    "上移": "Up",
    "下移": "Down",
    "配置参数": "Configure",
    "切换运行前确认": "Toggle Confirm",
    "删除": "Remove",
    "步骤": "Step",
    "处理模块": "Module",
    "执行方式": "Mode",
    "参数摘要": "Summary",
    "自动执行": "Auto",
    "运行前确认": "Confirm",
    "最终输出格式:": "Final Format:",
    "打开成品位置": "Open Output",
    "中止任务链": "Stop",
    "■ 中止任务链": "Stop",
    "启动任务链": "Start Pipeline",
    "启动任务链后，此处实时显示每步耗时、硬件引擎与输出路径...": "Run the pipeline to view per-step timing, hardware engine, and output paths...",
    "拖入视频或图片\n支持多文件依次执行": "Drop videos or images\nBatch execution supported",
    "将图片或视频拖入此处，或点击上方「选择文件」": "Drop an image or video here, or click Open File above",
    "将图片或视频拖入此处（滚轮可放大至 1000% 检视细节）": "Drop an image or video here (scroll to zoom up to 1000%)",
    "将视频或图片拖入此处，拉框锁定要跟随剪切的目标": "Drop a video or image here, then draw a box to track",
    "将文件或文件夹拖入此处添加": "Drop files or folders here",
    "松开以添加到列表": "Release to add files",
    "智能去畸变": "Lens Undistort",
    "画质与超分增强": "AI Super-Res",
    "视频剪辑与压缩": "Video Trim & Encode",
    "图片缩放与调色": "Image Resize & Edit",
    "全自动智能诊断并裁切黑角": "Auto calibrate & crop black edges",
    "等待基于上一步画面框选人物/物品": "Wait to select subject on previous output",
    "等待基于上一步画面选 4 个角点": "Wait to pick 4 corners on previous output",
    # 画质增强与四点拉平
    "画质与分辨率增强": "AI Quality & Super-Res",
    "AI 超分神经网络配置": "AI Super-Resolution Engine",
    "进阶可选：自定义本地 .onnx 超分模型": "Optional: Custom Local .onnx Model",
    "运行真实 AI 对比预览": "Run Real AI Preview",
    "增强前 · 原画": "Before · Original",
    "增强后 · 新一代 AI 重建": "After · Next-Gen AI",
    "预览清晰度模式:": "Preview Mode:",
    "1:1 原始像素细节切片（高清不糊 · 推荐）": "1:1 Native Detail Crop (Sharp · Recommended)",
    "整图缩放预览（全局构图）": "Fit Full Frame Preview",
    "切片位置:": "Crop Region:",
    "中心细节区": "Center",
    "左上角": "Top-Left",
    "右上角": "Top-Right",
    "左下角": "Bottom-Left",
    "右下角": "Bottom-Right",
    "AI 模型:": "AI Model:",
    "目标分辨率倍率:": "Target Scale:",
    "平坦区防假纹保护:": "Artifact Guard:",
    "AI 重建融合强度:": "AI Blend:",
    "清除": "Clear",
    "立即增强": "Enhance Now",
    "AI 照片画质重塑": "AI Photo Restore",
    "AI 视频高清增强": "AI Video Super-Res",
    "四点透视拉平": "Perspective Rectify",
    "自动识别四角": "Auto Detect Quad",
    "实时拍平效果预览": "Rectified Preview",
    "拍平与画质增强设置": "Rectify & Enhancement",
    "矫正前 · 原图": "Before",
    "矫正后 · 去畸变": "After",
    "原图": "Before",
    "增强后": "Enhanced",
    # --- 补充全工作台英文翻译（消除英文模式中文残留） ---
    "复位缩放 (100%)": "Reset Zoom (100%)",
    "浏览...": "Browse...",
    "当前模式：照片画质优化（DAT-2 / RealPLKSR 最高画质优先）": "Mode: Photo Quality (DAT-2 / RealPLKSR)",
    "当前模式：视频画质优化（SPAN 高速均衡，兼顾清晰度与导出时间）": "Mode: Video Super-Res (Balanced SPAN)",
    "[推荐] 旗舰照片重塑 (Nomos2 HQ · DAT-2 Transformer)": "[Rec] Flagship Photo (Nomos2 HQ · DAT-2)",
    "[推荐] 高速照片精修 (PurePhoto · RealPLKSR)": "[Rec] Fast Photo (PurePhoto · RealPLKSR)",
    "[推荐] 网图 / 压图专修 (RealWebPhoto v4 · DAT-2)": "[Rec] Web Photo Fix (RealWebPhoto v4 · DAT-2)",
    "[跨类可选] 视频均衡高清 (Nomos8k · SPAN NTIRE24)": "[Cross] Video Balanced (Nomos8k · SPAN)",
    "[跨类可选] 长视频极速 2x (SPAN 2x-ch48)": "[Cross] Fast 2x Video (SPAN 2x-ch48)",
    "[跨类可选] 文字 / PPT / 线条清晰化 (ClearReality · SPAN)": "[Cross] Text / PPT / Lines (ClearReality · SPAN)",
    "[推荐] 视频均衡高清 (Nomos8k · SPAN NTIRE24)": "[Rec] Video Balanced (Nomos8k · SPAN)",
    "[推荐] 长视频极速 2x (SPAN 2x-ch48)": "[Rec] Fast 2x Video (SPAN 2x-ch48)",
    "[推荐] 文字 / PPT / 线条清晰化 (ClearReality · SPAN)": "[Rec] Text / PPT / Lines (ClearReality · SPAN)",
    "[跨类可选] 旗舰照片重塑 (Nomos2 HQ · DAT-2 Transformer)": "[Cross] Flagship Photo (Nomos2 HQ · DAT-2)",
    "[跨类可选] 高速照片精修 (PurePhoto · RealPLKSR)": "[Cross] Fast Photo (PurePhoto · RealPLKSR)",
    "[跨类可选] 网图 / 压图专修 (RealWebPhoto v4 · DAT-2)": "[Cross] Web Photo Fix (RealWebPhoto v4 · DAT-2)",
    "2024–2025 双聚合 Transformer，毛发、纹理与光影最接近实拍（首次加载需编译计算图约 30~60s）": "2024-2025 Dual-Aggregation Transformer for natural textures (~30-60s first-run graph compile)",
    "2025 大卷积核实拍架构，冷启动仅 <1s 且快约 5 倍，质感锐利干净，适合日常修图与批量导出": "2025 RealPLKSR large-kernel photo model (<1s cold start, ~5x faster, ideal for batch)",
    "专治微信传输、网页二次压缩导致的模糊与块状伪影（首次加载需编译计算图约 30~60s）": "Fixes heavy web/chat JPEG compression artifacts (~30-60s first-run graph compile)",
    "NTIRE 2024 冠军轻量化架构（仅 1.7 MB），实拍视频清晰自然、速度快且不起假纹": "NTIRE 2024 winning lightweight SPAN (1.7 MB): clean, fast, artifact-free video SR",
    "原生 2x 极速轻量化模型（仅 1.66 MB），720p→1440p / 1080p→4K 吞吐最高且零假纹": "Native 2x ultra-fast SPAN (1.66 MB): highest throughput for 720p/1080p upscaling",
    "轻量高速 SPAN 架构，专为板书、PPT、录屏界面与清晰线条优化，边缘干净利落": "Lightweight SPAN tuned for blackboards, slides, screen recordings, and crisp lines",
    "1.0x 原分辨率 AI 超采样修复（不改尺寸，画质重塑）": "1.0x Native Res AI Restoration (Same Size)",
    "2.0x 双倍分辨率（如 720p→1440p / 1080p→4K）": "2.0x Upscale (720p->1440p / 1080p->4K)",
    "3.0x 三倍超清放大": "3.0x Super-Resolution",
    "4.0x 四倍极限超清放大": "4.0x Ultra Super-Resolution",
    "⏳ GeoCalib AI + Lensfun 正在联合标定镜头...": "⏳ Calibrating lens with GeoCalib AI + Lensfun...",
    "正在分析语义重力场、真实焦距 FOV 与镜头畸变（视频自动多帧投票），请稍候...": "Analyzing semantic gravity field, focal FOV & distortion (multi-frame voting for video)...",
    "重置角点": "Reset Corners",
    "视频预览帧位置:": "Video Preview Frame:",
    "输出比例:": "Aspect Ratio:",
    "智能估算真实比例（推荐，防拉扁）": "Smart Aspect Estimation (Recommended)",
    "按选中边长自然比例": "Natural Edge Aspect",
    "16:9 宽屏 / 黑板横幅": "16:9 Widescreen / Board",
    "4:3 标准投影 / 白板": "4:3 Standard / Whiteboard",
    "A4 横向文档": "A4 Landscape",
    "A4 纵向文档": "A4 Portrait",
    "自定义像素尺寸": "Custom Resolution",
    "自定义宽高:": "Custom Size:",
    "板书画质增强:": "Board Enhancement:",
    "保持原色（最自然）": "Original Color (Natural)",
    "黑板粉笔字增强（抑反光+锐化）": "Blackboard Chalk Enhance",
    "白板/纸质文档漂白（去阴影）": "Whiteboard / Doc Bleaching",
    "PPT / 投影清晰度锐化": "PPT / Projection Sharpen",
    "时间轴:": "Timeline:",
    "📌 记录当前帧为纠偏关键帧": "📌 Add Keyframe Here",
    "MP4 (硬件加速 H.264)": "MP4 (HW H.264)",
    "MKV (硬件加速 H.264)": "MKV (HW H.264)",
    "MOV (硬件加速 H.264)": "MOV (HW H.264)",
    "请在左侧画面上直接按住左键拉框，选中你要跟随的人物或物品。": "Drag on the left canvas to box the subject you want to follow.",
    "步骤 1 / 2：自动识别并去除广角镜头畸变 → 随后进入四点黑板拉平": "Step 1 / 2: Auto remove wide-angle distortion -> then 4-point flatten",
    "最终拍平预览": "Final Rectified Preview",
    "预览区": "Preview",
    "第 2 步：黑板拍平与输出设置": "Step 2: Perspective Flatten & Export",
    "✨ 自动找四边角点": "✨ Auto Detect Corners",
    "智能估算真实比例": "Smart Aspect Estimation",
    "按边长自然比例": "Natural Edge Aspect",
    "16:9 宽屏": "16:9 Widescreen",
    "4:3 标准": "4:3 Standard",
    "A4 横向": "A4 Landscape",
    "板书增强:": "Board Enhance:",
    "黑板粉笔字增强": "Blackboard Chalk Enhance",
    "白板/文档去阴影漂白": "Whiteboard / Doc Bleach",
    "保持原色": "Original Color",
    "清晰度锐化": "Sharpen",
    "第 1 步：智能去畸变参数": "Step 1: Smart Undistort Settings",
    "⏳ 正在智能诊断镜头畸变...": "⏳ Diagnosing lens distortion...",
    "自动裁切边缘黑角": "Auto-crop black borders",
    "💡 技术亮点：两步完成后，引擎会把「去畸变」和「透视拉平」合并成单次像素重映射（Combined LUT），避免二次模糊，文字更清晰、视频处理提速近 2 倍！": "💡 Combined LUT merges undistort and perspective warp into one remap pass for sharper text and ~2x faster video.",
    "← 返回第 1 步（调去畸变）": "← Back to Step 1 (Undistort)",
    "下一步：四点拉平黑板 →": "Next: 4-Point Flatten →",
    "▶ 立即执行融合渲染": "▶ Run Combined Render",
    "待处理图片列表:": "Images Queue:",
    "+ 添加图片": "+ Add Images",
    "格式与压缩": "Format & Compression",
    "图像质量:": "Image Quality:",
    "尺寸缩放:": "Resize Mode:",
    "保持原分辨率": "Keep Original Resolution",
    "按百分比缩放": "Scale by Percentage",
    "限制最长边像素": "Max Long Edge",
    "自定义宽高": "Custom Width / Height",
    "缩放比例:": "Scale %:",
    "最长边限制:": "Max Edge:",
    "自定义尺寸:": "Custom Size:",
    "旋转与画质调色": "Rotate & Color Grading",
    "旋转:": "Rotate:",
    "不旋转": "None",
    "顺时针 90°": "Rotate 90° CW",
    "旋转 180°": "Rotate 180°",
    "逆时针 90°": "Rotate 90° CCW",
    "翻转/色彩:": "Flip / Color:",
    "水平镜像": "Flip Horizontal",
    "垂直翻转": "Flip Vertical",
    "黑白灰度": "Grayscale",
    "亮度 (-80~80):": "Brightness (-80~80):",
    "对比度 (1.0=原图):": "Contrast (1.0=Orig):",
    "清晰度锐化:": "Sharpen:",
    "文档/板书增强:": "Board Enhance:",
    "无专项增强": "None",
    "▶ 立即转换": "▶ Convert Now",
    "待处理视频列表:": "Videos Queue:",
    "+ 添加视频": "+ Add Videos",
    "输出与编码参数": "Output & Codec Settings",
    "视频编码器:": "Video Codec:",
    "H.264（兼容性最强 · NVENC/QSV 极速）": "H.264 (Best Compatibility · HW Fast)",
    "H.265 / HEVC（体积小画质高 · 硬件加速）": "H.265 / HEVC (Compact & Sharp · HW)",
    "AV1（新一代极限压缩 · RTX 40/50 硬编）": "AV1 (Next-Gen Compression · HW)",
    "压缩质量 CRF:": "Quality CRF:",
    "目标分辨率:": "Target Resolution:",
    "1080p 全高清": "1080p Full HD",
    "720p 高清": "720p HD",
    "480p 轻量": "480p Lite",
    "播放倍速:": "Playback Speed:",
    "音频策略:": "Audio Mode:",
    "无损直通原音轨（最快）": "Stream Copy Audio (Fastest)",
    "重新编码 AAC 192k": "Re-encode AAC 192k",
    "静音（去除音轨）": "Mute (No Audio)",
    "可选：片段时间裁剪（单位：秒，结束填 0 表示到结尾）": "Optional: Trim Range (seconds, 0 end = full length)",
    "开始时间:": "Start Time:",
    "结束时间:": "End Time:",
    "▶ 立即开始": "▶ Start Now",
    "已探测到的本机硬件能力": "Detected Hardware Capabilities",
    "调度与加速策略": "Acceleration & Concurrency",
    "视频编码引擎:": "Video Encoder:",
    "自动选择最优硬件引擎（推荐）": "Auto Best Hardware Backend (Rec)",
    "强制 NVIDIA NVENC GPU 编码": "Force NVIDIA NVENC GPU",
    "纯 CPU 多核软件编码 (x264/x265)": "CPU Multi-Core Software (x264/x265)",
    "开启 OpenCV OpenCL GPU 加速（加速去畸变/透视重映射）": "Enable OpenCV OpenCL GPU (Undistort / Warp)",
    "开启 CUDA 硬件视频解码（支持常规转码极速通道）": "Enable CUDA Hardware Video Decode",
    "批量图片并行数:": "Image Workers:",
    "批量视频并行数:": "Video Workers:",
    "保存配置": "Save Settings",
    "自定义 ONNX 模型不兼容": "Incompatible Custom ONNX Model",
    "批量透视构图确认": "Confirm Batch Perspective Framing",
    "仅直线扶正 (k1=0)": "Straighten Only (k1=0)",
    "清零径向弯线畸变 (k1/k2/k3)，仅保留不弯直线的 3D 移轴扶正": "Zero out radial distortion (k1/k2/k3) and keep strictly straight-line 3D perspective rectification",
    "恢复共识线": "Restore Consensus Lines",
    "恢复自动 RANSAC 共识参考线勾选状态并重算": "Restore auto RANSAC consensus reference lines and recompute",
    "AI 诊断后自动叠加 3D 仰俯梯形扶正（纯建筑仰拍专用，带人像建议关闭）": "Auto-apply 3D Keystone Tilt after AI diagnosis (architecture only, disable for portraits)",
    "自动裁切边缘黑边（默认保留黑边以便观察真实变形程度）": "Auto-crop black borders (keep uncropped by default to inspect edge warp)",
    "绝对保直线（纯光学去畸变，不改边缘比例）": "Rectilinear (Pure Optical Undistortion Only)",
    "球极保角（广角合影/边缘人防拉肥拉歪，推荐）": "Stereographic Conformal (Anti-Stretch Wide Portraits, Rec)",
    "局部共形护脸（背景直线不弯，仅修复边缘人头肩拉伸）": "Local Portrait Mesh (Keep Straight Lines + Un-stretch Edge Faces)",
    "Panini 广角体积压缩（保竖线笔直，微弯横线）": "Panini Volume Compression (Straight Verticals)",
}


def _translate_dynamic(text: str) -> Optional[str]:
    """匹配含动态数值/文件名的中文状态文案。"""
    m = re.fullmatch(r"队列\s*(\d+)\s*项", text)
    if m:
        return f"Queue: {m.group(1)}"
    m = re.fullmatch(r"第\s*(\d+)\s*步", text)
    if m:
        return f"Step {m.group(1)}"
    m = re.fullmatch(r"预计输出分辨率:\s*(.+)", text)
    if m:
        return f"Est. Output: {m.group(1)}"
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)\s*帧", text)
    if m:
        return f"{m.group(1)} / {m.group(2)} frames"
    m = re.fullmatch(r"新一代 ONNX AI 引擎已就绪（(\d+/\d+) 模型）", text)
    if m:
        return f"Next-Gen ONNX AI Ready ({m.group(1)} models)"
    if text.startswith("推理后端："):
        lines = text.splitlines()
        backend = lines[0].replace("推理后端：", "Backend: ", 1)
        backend = backend.replace("Windows DirectML GPU 加速", "Windows DirectML GPU")
        backend = backend.replace("NVIDIA CUDA GPU 加速", "NVIDIA CUDA GPU")
        backend = backend.replace("CPU 多核模式（安装 onnxruntime-directml 可开启全系 GPU 加速）", "CPU Multi-core (install onnxruntime-directml for GPU)")
        out_lines = [backend]
        for ln in lines[1:]:
            if "照片轨" in ln:
                out_lines.append("Photo track (DAT-2 / RealPLKSR) for crisp detail; Video track (SPAN) for fast artifact-guarded SR.")
            elif "纯 CPU 模式" in ln:
                out_lines.append("Tip: CPU mode defaults to fast RealPLKSR; install onnxruntime-directml for GPU acceleration.")
            else:
                out_lines.append(ln)
        return "\n".join(out_lines)
    if text.startswith("正在运行新一代 ONNX 模型"):
        m2 = re.match(r"正在运行新一代 ONNX 模型 \(([^)]+)\) 生成 (.+)\.\.\.", text)
        if m2:
            reg = m2.group(2).replace("1:1 原始细节切片", "1:1 Native Crop").replace("原图", "orig").replace("整图缩放预览", "Full Fit").replace("1:1 原始全图", "1:1 Full")
            return f"Running ONNX model ({m2.group(1)}) for {reg}..."
    if text.startswith("正在加载并编译 DAT-2 模型"):
        m2 = re.match(r"正在加载并编译 DAT-2 模型 \(([^)]+)\).*", text)
        if m2:
            return f"Compiling DAT-2 graph ({m2.group(1)}, ~30-60s on first load)..."
    if text.startswith("✨ 已自动锁定画面主角："):
        m2 = re.match(r"✨ 已自动锁定画面主角：([^（]+)（也可以直接用鼠标重新拉框选任意物品）", text)
        if m2:
            src_tag = (
                m2.group(1)
                .replace("检测到人物(人脸)", "Person (Face)")
                .replace("检测到人物(全身)", "Person (Full Body)")
                .replace("检测到人物(轮廓估计)", "Subject (Contour)")
            )
            return f"✨ Auto-locked subject: {src_tag} (drag to redraw any box)"
    if "1:1 原始细节切片" in text or "整图缩放预览" in text or "1:1 原始全图" in text or "成品输出" in text:
        out_t = text
        out_t = out_t.replace("预览完成", "Preview Done").replace("预览", "Preview")
        out_t = out_t.replace("1:1 原始细节切片", "1:1 Native Crop").replace("1:1 原始全图", "1:1 Full Frame")
        out_t = out_t.replace("整图缩放预览", "Full Fit Preview").replace("原图", "orig")
        out_t = out_t.replace("成品输出", "Output").replace("已实时更新防假纹", "Guard").replace("融合", "Blend")
        return out_t
    if "• CPU：" in text:
        out_lines = []
        for ln in text.splitlines():
            ln2 = ln
            ln2 = re.sub(r"• CPU：物理 (\d+) 核 / 逻辑 (\d+) 线程", r"• CPU: \1 Physical / \2 Logical Threads", ln2)
            ln2 = ln2.replace("• GPU：", "• GPU: ").replace("未检测到独立显卡", "No discrete GPU")
            ln2 = ln2.replace("• NVIDIA NVENC 硬件编码：", "• NVIDIA NVENC: ")
            ln2 = ln2.replace("• Intel QSV / AMD AMF：未启用（已优先 NVENC）", "• Intel QSV / AMD AMF: Standby (NVENC preferred)")
            ln2 = ln2.replace("• Intel QSV 硬件编码：", "• Intel QSV: ").replace("• AMD AMF 硬件编码：", "• AMD AMF: ")
            ln2 = ln2.replace("• OpenCV OpenCL GPU 图像加速：已就绪", "• OpenCV OpenCL GPU: Ready")
            ln2 = ln2.replace("• OpenCV OpenCL GPU 图像加速：不可用", "• OpenCV OpenCL GPU: Unavailable")
            ln2 = ln2.replace("不可用", "Unavailable")
            out_lines.append(ln2)
        return "\n".join(out_lines)
    return None


def tr_text(text: str) -> str:
    """将中文 UI 文本按当前语言设置翻译（中文模式下原样返回）。"""
    if not text or _CURRENT_LANG != "en":
        return text
    if text in ZH_TO_EN:
        return ZH_TO_EN[text]

    dyn = _translate_dynamic(text)
    if dyn is not None:
        return dyn

    if text.startswith("▾  ") or text.startswith("▸  "):
        prefix, body = text[:3], text[3:]
        return prefix + tr_text(body)
    if text.startswith("+ "):
        body = text[2:]
        suffix = ""
        if body.endswith(" · 交互"):
            body = body[:-5]
            suffix = " · Interactive"
        return "+ " + tr_text(body) + suffix
    return text


def _apply_widget_language(w: QWidget) -> None:
    """递归将某个窗口及其所有子控件切换到当前语言，保留原始中文以支持随时切回。"""
    is_en = _CURRENT_LANG == "en"

    # 窗口标题
    wt = w.windowTitle()
    if wt:
        orig_wt = w.property("_i18n_wt")
        if orig_wt is None:
            w.setProperty("_i18n_wt", wt)
            orig_wt = wt
        w.setWindowTitle(tr_text(str(orig_wt)) if is_en else str(orig_wt))

    for child in [w, *w.findChildren(QWidget)]:
        # 跳过纯数据展示输入框（如输出路径）
        if isinstance(child, QLineEdit):
            ph = child.placeholderText()
            if ph:
                orig_ph = child.property("_i18n_ph")
                if orig_ph is None:
                    child.setProperty("_i18n_ph", ph)
                    orig_ph = ph
                child.setPlaceholderText(tr_text(str(orig_ph)) if is_en else str(orig_ph))
            continue

        if isinstance(child, QTextEdit):
            ph = child.placeholderText()
            if ph:
                orig_ph = child.property("_i18n_ph")
                if orig_ph is None:
                    child.setProperty("_i18n_ph", ph)
                    orig_ph = ph
                child.setPlaceholderText(tr_text(str(orig_ph)) if is_en else str(orig_ph))
            continue

        if isinstance(child, QGroupBox):
            t = child.title()
            if t:
                orig = child.property("_i18n_txt")
                if orig is None:
                    child.setProperty("_i18n_txt", t)
                    orig = t
                txt = tr_text(str(orig)) if is_en else str(orig)
                child.setTitle(txt.replace("&", "&&") if is_en else txt)
            continue

        if isinstance(child, (QLabel, QAbstractButton)):
            # 忽略语言切换按钮本身（由主窗口单独维护）
            if child.objectName() in ("LangBtn", "HwBadgeBtn"):
                continue
            t = child.text()
            if t:
                orig = child.property("_i18n_txt")
                if orig is None:
                    child.setProperty("_i18n_txt", t)
                    orig = t
                txt = tr_text(str(orig)) if is_en else str(orig)
                if isinstance(child, QAbstractButton) and is_en:
                    txt = txt.replace("&", "&&")
                child.setText(txt)
            continue

        if isinstance(child, QComboBox):
            orig_items = child.property("_i18n_items")
            cur_items = [child.itemText(i) for i in range(child.count())]
            if orig_items is None or len(orig_items) != len(cur_items):
                child.setProperty("_i18n_items", cur_items)
                orig_items = cur_items
            for i, zh_txt in enumerate(orig_items):
                child.setItemText(i, tr_text(str(zh_txt)) if is_en else str(zh_txt))
            continue

        if isinstance(child, QTableWidget):
            cols = child.columnCount()
            orig_hdrs = child.property("_i18n_hdrs")
            if orig_hdrs is None or len(orig_hdrs) != cols:
                orig_hdrs = [
                    child.horizontalHeaderItem(c).text() if child.horizontalHeaderItem(c) else ""
                    for c in range(cols)
                ]
                child.setProperty("_i18n_hdrs", orig_hdrs)
            for c, zh_h in enumerate(orig_hdrs):
                item = child.horizontalHeaderItem(c)
                if item and zh_h:
                    item.setText(tr_text(str(zh_h)) if is_en else str(zh_h))

            for r in range(child.rowCount()):
                for c in range(cols):
                    it = child.item(r, c)
                    if it is None:
                        continue
                    zh_cell = it.data(0x0100 + 77)
                    if zh_cell is None:
                        zh_cell = it.text()
                        it.setData(0x0100 + 77, zh_cell)
                    if zh_cell:
                        it.setText(tr_text(str(zh_cell)) if is_en else str(zh_cell))


class _I18nAutoEventFilter(QObject):
    """全局事件过滤器：任意新打开的弹窗/子窗口在 Show 时自动适配当前语言。"""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Show and isinstance(watched, QWidget) and watched.isWindow():
            _apply_widget_language(watched)
        return False


def install_i18n_filter(app: QApplication) -> None:
    global _FILTER_INSTANCE
    if _FILTER_INSTANCE is None:
        _FILTER_INSTANCE = _I18nAutoEventFilter(app)
        app.installEventFilter(_FILTER_INSTANCE)


def apply_language(app: QApplication, lang: str = "zh", persist: bool = True) -> str:
    """全局一键切换中文 / English，实时更新所有窗口并持久化到 config.json。"""
    global _CURRENT_LANG
    target = "en" if lang == "en" else "zh"
    _CURRENT_LANG = target
    install_i18n_filter(app)
    if persist:
        save_language(target)

    for w in app.topLevelWidgets():
        _apply_widget_language(w)
        if hasattr(w, "refresh_language_ui"):
            try:
                w.refresh_language_ui()
            except Exception:
                pass
        w.update()
    return target
