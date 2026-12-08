"""格式工厂风格常规批量配置弹窗（图片转换/压缩调色、视频转换/剪辑倍速/GIF/提音频）及硬件加速设置弹窗。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.hardware import HardwareCapabilities, HardwareSettings
from core.image_ops import ImageProcessOptions
from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media
from core.video_ops import VideoProcessOptions
from .drop_helpers import DropListWidget


class BatchImageDialog(QDialog):
    """图片批量格式转换 / 压缩缩放 / 旋转调色弹窗。"""

    def __init__(
        self,
        preset_mode: str = "convert",  # "convert" | "edit"
        initial_files: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._preset_mode = preset_mode
        self.setWindowTitle("🖼️ 图片批量格式转换" if preset_mode == "convert" else "🎨 图片批量压缩 / 缩放 / 调色")
        self.resize(780, 560)
        self._files: List[str] = []
        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately = False

        self._build_ui()
        if initial_files:
            self._add_files(initial_files)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左列：待处理文件列表
        left = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(QLabel("待处理图片列表:"))
        btn_add = QPushButton("+ 添加图片")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._pick_files)
        btn_clr = QPushButton("清空")
        btn_clr.setObjectName("SecondaryBtn")
        btn_clr.clicked.connect(self._clear_files)
        top.addStretch(1)
        top.addWidget(btn_add)
        top.addWidget(btn_clr)
        left.addLayout(top)

        self.list_widget = DropListWidget({"image"}, "📥 将图片或图片文件夹直接拖到此框内添加")
        self.list_widget.filesDropped.connect(self._add_files)
        left.addWidget(self.list_widget, 1)
        root.addLayout(left, 1)

        # 右列：配置卡片
        right = QVBoxLayout()
        fmt_box = QGroupBox("格式与压缩")
        f1 = QFormLayout(fmt_box)
        self.fmt_combo = QComboBox()
        for fmt in ("jpg", "png", "webp", "bmp", "tiff", "ico"):
            self.fmt_combo.addItem(fmt.upper(), fmt)
        f1.addRow("输出格式:", self.fmt_combo)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(10, 100)
        self.quality_spin.setValue(88 if self._preset_mode == "edit" else 94)
        self.quality_spin.setSuffix(" %")
        f1.addRow("图像质量:", self.quality_spin)

        self.resize_combo = QComboBox()
        self.resize_combo.addItem("保持原分辨率", "none")
        self.resize_combo.addItem("按百分比缩放", "percent")
        self.resize_combo.addItem("限制最长边像素", "max_side")
        self.resize_combo.addItem("自定义宽高", "custom")
        self.resize_combo.currentIndexChanged.connect(self._sync_resize_ui)
        f1.addRow("尺寸缩放:", self.resize_combo)

        self.pct_spin = QSpinBox()
        self.pct_spin.setRange(10, 300)
        self.pct_spin.setValue(50)
        self.pct_spin.setSuffix(" %")
        f1.addRow("缩放比例:", self.pct_spin)

        self.max_side_spin = QSpinBox()
        self.max_side_spin.setRange(128, 8192)
        self.max_side_spin.setValue(1920)
        self.max_side_spin.setSuffix(" px")
        f1.addRow("最长边限制:", self.max_side_spin)

        cw_row = QHBoxLayout()
        self.w_spin = QSpinBox()
        self.w_spin.setRange(0, 8192)
        self.w_spin.setValue(1920)
        self.h_spin = QSpinBox()
        self.h_spin.setRange(0, 8192)
        self.h_spin.setValue(1080)
        cw_row.addWidget(self.w_spin)
        cw_row.addWidget(QLabel("×"))
        cw_row.addWidget(self.h_spin)
        self.custom_wh_box = QWidget()
        self.custom_wh_box.setLayout(cw_row)
        f1.addRow("自定义尺寸:", self.custom_wh_box)

        right.addWidget(fmt_box)

        # 旋转与调色
        edit_box = QGroupBox("旋转与画质调色")
        f2 = QFormLayout(edit_box)
        self.rot_combo = QComboBox()
        for deg, txt in ((0, "不旋转"), (90, "顺时针 90°"), (180, "旋转 180°"), (270, "逆时针 90°")):
            self.rot_combo.addItem(txt, deg)
        f2.addRow("旋转:", self.rot_combo)

        flip_row = QHBoxLayout()
        self.chk_fh = QCheckBox("水平镜像")
        self.chk_fv = QCheckBox("垂直翻转")
        self.chk_gray = QCheckBox("黑白灰度")
        flip_row.addWidget(self.chk_fh)
        flip_row.addWidget(self.chk_fv)
        flip_row.addWidget(self.chk_gray)
        f2.addRow("翻转/色彩:", flip_row)

        self.bright_spin = QSpinBox()
        self.bright_spin.setRange(-80, 80)
        self.bright_spin.setValue(0)
        f2.addRow("亮度 (-80~80):", self.bright_spin)

        self.contrast_spin = QDoubleSpinBox()
        self.contrast_spin.setRange(0.5, 2.0)
        self.contrast_spin.setSingleStep(0.05)
        self.contrast_spin.setValue(1.0)
        f2.addRow("对比度 (1.0=原图):", self.contrast_spin)

        self.sharpen_spin = QDoubleSpinBox()
        self.sharpen_spin.setRange(0.0, 1.5)
        self.sharpen_spin.setSingleStep(0.1)
        self.sharpen_spin.setValue(0.0)
        f2.addRow("清晰度锐化:", self.sharpen_spin)

        self.board_enh_combo = QComboBox()
        self.board_enh_combo.addItem("无专项增强", "none")
        self.board_enh_combo.addItem("黑板粉笔字增强", "blackboard")
        self.board_enh_combo.addItem("白板/文档去阴影漂白", "whiteboard")
        f2.addRow("文档/板书增强:", self.board_enh_combo)

        right.addWidget(edit_box)
        right.addStretch(1)

        btns = QHBoxLayout()
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("SecondaryBtn")
        b_cancel.clicked.connect(self.reject)
        b_queue = QPushButton("加入任务队列")
        b_queue.setObjectName("PrimaryBtn")
        b_queue.clicked.connect(lambda: self._accept(False))
        b_now = QPushButton("▶ 立即转换")
        b_now.setObjectName("SuccessBtn")
        b_now.clicked.connect(lambda: self._accept(True))
        btns.addWidget(b_cancel)
        btns.addWidget(b_queue)
        btns.addWidget(b_now)
        right.addLayout(btns)
        root.addLayout(right, 1)

        self._sync_resize_ui()

    def _sync_resize_ui(self) -> None:
        m = self.resize_combo.currentData()
        self.pct_spin.setEnabled(m == "percent")
        self.max_side_spin.setEnabled(m == "max_side")
        self.custom_wh_box.setEnabled(m == "custom")

    def _pick_files(self) -> None:
        pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "选择图片文件", "", f"图片文件 ({pat})")
        if files:
            self._add_files(files)

    def _add_files(self, files: List[str]) -> None:
        for f in files:
            if classify_media(f) == "image" and f not in self._files:
                self._files.append(f)
                self.list_widget.addItem(Path(f).name)

    def _clear_files(self) -> None:
        self._files.clear()
        self.list_widget.clear()

    def _accept(self, run_now: bool) -> None:
        if not self._files:
            QMessageBox.warning(self, "提示", "请先添加至少一张图片。")
            return
        fmt = str(self.fmt_combo.currentData())
        rmode = str(self.resize_combo.currentData())
        opt = ImageProcessOptions(
            output_format=fmt,
            quality=int(self.quality_spin.value()),
            resize_mode=rmode,
            resize_percent=int(self.pct_spin.value()),
            resize_max_side=int(self.max_side_spin.value()),
            resize_width=int(self.w_spin.value()),
            resize_height=int(self.h_spin.value()),
            rotate_deg=int(self.rot_combo.currentData()),
            flip_h=self.chk_fh.isChecked(),
            flip_v=self.chk_fv.isChecked(),
            brightness=int(self.bright_spin.value()),
            contrast=float(self.contrast_spin.value()),
            sharpen=float(self.sharpen_spin.value()),
            grayscale=self.chk_gray.isChecked(),
            board_enhance=str(self.board_enh_combo.currentData()),
        )
        parts = [f"→ {fmt.upper()}", f"质量{opt.quality}%"]
        if rmode == "percent":
            parts.append(f"缩放{opt.resize_percent}%")
        elif rmode == "max_side":
            parts.append(f"长边≤{opt.resize_max_side}")
        elif rmode == "custom":
            parts.append(f"{opt.resize_width}×{opt.resize_height}")
        if opt.rotate_deg:
            parts.append(f"旋转{opt.rotate_deg}°")
        summary = " · ".join(parts)
        label = "🖼️ 图片转换" if self._preset_mode == "convert" else "🎨 图片处理"

        self.result_tasks = [(f, label, summary, opt, f"_{fmt}") for f in self._files]
        self.run_immediately = run_now
        self.accept()


class BatchVideoDialog(QDialog):
    """格式工厂风格视频批量处理弹窗（转换 / 压缩剪辑倍速 / 高清 GIF / 提取音频）。"""

    def __init__(
        self,
        mode: str = "convert",  # "convert" | "edit" | "to_gif" | "extract_audio"
        initial_files: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        titles = {
            "convert": "🎬 视频批量格式转换（硬件加速）",
            "edit": "✂️ 视频压缩 / 片段剪辑 / 倍速",
            "to_gif": "🎞️ 视频转高清动态 GIF",
            "extract_audio": "🎵 视频批量提取音频",
        }
        self.setWindowTitle(titles.get(mode, "视频处理"))
        self.resize(800, 560)
        self._files: List[str] = []
        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately = False

        self._build_ui()
        if initial_files:
            self._add_files(initial_files)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        left = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(QLabel("待处理视频列表:"))
        btn_add = QPushButton("+ 添加视频")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._pick_files)
        btn_clr = QPushButton("清空")
        btn_clr.setObjectName("SecondaryBtn")
        btn_clr.clicked.connect(self._clear_files)
        top.addStretch(1)
        top.addWidget(btn_add)
        top.addWidget(btn_clr)
        left.addLayout(top)

        self.list_widget = DropListWidget({"video"}, "📥 将视频或视频文件夹直接拖到此框内添加")
        self.list_widget.filesDropped.connect(self._add_files)
        left.addWidget(self.list_widget, 1)
        root.addLayout(left, 1)

        right = QVBoxLayout()

        cfg_box = QGroupBox("输出与编码参数")
        form = QFormLayout(cfg_box)

        self.fmt_combo = QComboBox()
        if self._mode == "extract_audio":
            for f, t in (("mp3", "MP3 (通用)"), ("aac", "AAC / M4A"), ("wav", "WAV (无损)"), ("flac", "FLAC (无损压缩)")):
                self.fmt_combo.addItem(t, f)
        elif self._mode == "to_gif":
            self.fmt_combo.addItem("GIF 高质量自适应色板", "gif")
        else:
            for f in ("mp4", "mkv", "mov", "avi", "webm"):
                self.fmt_combo.addItem(f.upper(), f)
        form.addRow("输出格式:", self.fmt_combo)

        if self._mode in ("convert", "edit"):
            self.codec_combo = QComboBox()
            self.codec_combo.addItem("H.264（兼容性最强 · NVENC/QSV 极速）", "h264")
            self.codec_combo.addItem("H.265 / HEVC（体积小画质高 · 硬件加速）", "hevc")
            self.codec_combo.addItem("AV1（新一代极限压缩 · RTX 40/50 硬编）", "av1")
            form.addRow("视频编码器:", self.codec_combo)

            self.crf_spin = QSpinBox()
            self.crf_spin.setRange(16, 34)
            self.crf_spin.setValue(24 if self._mode == "edit" else 21)
            self.crf_spin.setSuffix(" (越小越清晰)")
            form.addRow("压缩质量 CRF:", self.crf_spin)

            self.res_combo = QComboBox()
            for h, txt in ((0, "保持原分辨率"), (2160, "4K (2160p)"), (1080, "1080p 全高清"), (720, "720p 高清"), (480, "480p 轻量")):
                self.res_combo.addItem(txt, h)
            form.addRow("目标分辨率:", self.res_combo)

            self.speed_spin = QDoubleSpinBox()
            self.speed_spin.setRange(0.5, 4.0)
            self.speed_spin.setSingleStep(0.25)
            self.speed_spin.setValue(1.0)
            self.speed_spin.setSuffix(" x")
            form.addRow("播放倍速:", self.speed_spin)

            self.audio_combo = QComboBox()
            self.audio_combo.addItem("无损直通原音轨（最快）", "copy")
            self.audio_combo.addItem("重新编码 AAC 192k", "aac")
            self.audio_combo.addItem("静音（去除音轨）", "mute")
            form.addRow("音频策略:", self.audio_combo)

        if self._mode == "to_gif":
            self.gif_fps = QSpinBox()
            self.gif_fps.setRange(5, 25)
            self.gif_fps.setValue(12)
            self.gif_fps.setSuffix(" fps")
            form.addRow("GIF 帧率:", self.gif_fps)

            self.gif_w = QSpinBox()
            self.gif_w.setRange(240, 1280)
            self.gif_w.setValue(640)
            self.gif_w.setSuffix(" px")
            form.addRow("GIF 宽度:", self.gif_w)

        if self._mode == "extract_audio":
            self.ab_combo = QComboBox()
            for br in ("128k", "192k", "256k", "320k"):
                self.ab_combo.addItem(br, br)
            self.ab_combo.setCurrentText("192k")
            form.addRow("音频码率:", self.ab_combo)

        right.addWidget(cfg_box)

        # 剪辑起止时间（所有视频模式通用！）
        trim_box = QGroupBox("可选：片段时间裁剪（单位：秒，结束填 0 表示到结尾）")
        tf = QFormLayout(trim_box)
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, 86400.0)
        self.start_spin.setDecimals(1)
        self.start_spin.setSuffix(" 秒")
        self.end_spin = QDoubleSpinBox()
        self.end_spin.setRange(0.0, 86400.0)
        self.end_spin.setDecimals(1)
        self.end_spin.setSuffix(" 秒 (0=不限)")
        tf.addRow("开始时间:", self.start_spin)
        tf.addRow("结束时间:", self.end_spin)
        right.addWidget(trim_box)

        right.addStretch(1)

        btns = QHBoxLayout()
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("SecondaryBtn")
        b_cancel.clicked.connect(self.reject)
        b_queue = QPushButton("加入任务队列")
        b_queue.setObjectName("PrimaryBtn")
        b_queue.clicked.connect(lambda: self._accept(False))
        b_now = QPushButton("▶ 立即开始")
        b_now.setObjectName("SuccessBtn")
        b_now.clicked.connect(lambda: self._accept(True))
        btns.addWidget(b_cancel)
        btns.addWidget(b_queue)
        btns.addWidget(b_now)
        right.addLayout(btns)
        root.addLayout(right, 1)

    def _pick_files(self) -> None:
        pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", "", f"视频文件 ({pat})")
        if files:
            self._add_files(files)

    def _add_files(self, files: List[str]) -> None:
        for f in files:
            if classify_media(f) == "video" and f not in self._files:
                self._files.append(f)
                self.list_widget.addItem(Path(f).name)

    def _clear_files(self) -> None:
        self._files.clear()
        self.list_widget.clear()

    def _accept(self, run_now: bool) -> None:
        if not self._files:
            QMessageBox.warning(self, "提示", "请先添加至少一个视频文件。")
            return

        fmt = str(self.fmt_combo.currentData())
        start_s = float(self.start_spin.value())
        end_s = float(self.end_spin.value())

        if self._mode == "extract_audio":
            opt = VideoProcessOptions(
                mode="extract_audio",
                output_format="m4a" if fmt == "aac" else fmt,
                audio_bitrate=str(self.ab_combo.currentData()),
                start_sec=start_s,
                end_sec=end_s,
            )
            label = "🎵 提取音频"
            summary = f"→ {fmt.upper()} · {opt.audio_bitrate}"
            suffix = "_音频"
        elif self._mode == "to_gif":
            opt = VideoProcessOptions(
                mode="to_gif",
                output_format="gif",
                gif_fps=int(self.gif_fps.value()),
                gif_width=int(self.gif_w.value()),
                start_sec=start_s,
                end_sec=end_s,
            )
            label = "🎞️ 视频转 GIF"
            summary = f"GIF · {opt.gif_width}px · {opt.gif_fps}fps"
            suffix = "_动图"
        else:
            codec = str(self.codec_combo.currentData())
            res_h = int(self.res_combo.currentData())
            spd = float(self.speed_spin.value())
            opt = VideoProcessOptions(
                mode="convert",
                output_format=fmt,
                video_codec=codec,
                quality_crf=int(self.crf_spin.value()),
                scale_height=res_h,
                speed_factor=spd,
                audio_mode=str(self.audio_combo.currentData()),
                start_sec=start_s,
                end_sec=end_s,
            )
            parts = [f"→ {fmt.upper()}", codec.upper(), f"CRF {opt.quality_crf}"]
            if res_h > 0:
                parts.append(f"{res_h}p")
            if abs(spd - 1.0) > 1e-3:
                parts.append(f"{spd}x倍速")
            label = "🎬 视频转换" if self._mode == "convert" else "✂️ 视频压缩/剪辑"
            summary = " · ".join(parts)
            suffix = f"_{fmt}"

        self.result_tasks = [(f, label, summary, opt, suffix) for f in self._files]
        self.run_immediately = run_now
        self.accept()


class HardwareSettingsDialog(QDialog):
    """硬件加速与并发性能配置弹窗。"""

    def __init__(self, caps: HardwareCapabilities, settings: HardwareSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("⚡ 硬件加速与并发性能优化")
        self.resize(520, 380)
        self._caps = caps
        self.settings = HardwareSettings(
            preferred_backend=settings.preferred_backend,
            use_opencl=settings.use_opencl,
            image_workers=settings.image_workers,
            video_workers=settings.video_workers,
            use_hw_decode=settings.use_hw_decode,
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)

        info_box = QGroupBox("已探测到的本机硬件能力")
        il = QVBoxLayout(info_box)
        gpu_str = " / ".join(caps.gpu_names) if caps.gpu_names else "未检测到独立 NVIDIA GPU"
        nv_codecs = [c for c, ok in (("H.264", caps.nvenc_h264), ("HEVC", caps.nvenc_hevc), ("AV1", caps.nvenc_av1)) if ok]
        nv_str = ", ".join(nv_codecs) if nv_codecs else "不可用"
        lbl = QLabel(
            f"• CPU：物理 {caps.cpu_physical_cores} 核 / 逻辑 {caps.cpu_logical_cores} 线程\n"
            f"• GPU：{gpu_str}\n"
            f"• NVIDIA NVENC 硬件编码：{nv_str}\n"
            f"• Intel QSV / AMD AMF：{'可用' if (caps.qsv_h264 or caps.amf_h264) else '未启用（已优先 NVENC）'}\n"
            f"• OpenCV OpenCL GPU 图像加速：{'已就绪 (' + caps.opencl_device + ')' if caps.opencl_available else '不可用'}"
        )
        lbl.setStyleSheet("line-height: 1.5;")
        il.addWidget(lbl)
        lay.addWidget(info_box)

        cfg_box = QGroupBox("调度与加速策略")
        form = QFormLayout(cfg_box)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("自动选择最优硬件引擎（推荐）", "auto")
        if caps.nvenc_h264:
            self.backend_combo.addItem("强制 NVIDIA NVENC GPU 编码", "nvenc")
        if caps.qsv_h264:
            self.backend_combo.addItem("强制 Intel QSV 核显编码", "qsv")
        if caps.amf_h264:
            self.backend_combo.addItem("强制 AMD AMF 编码", "amf")
        self.backend_combo.addItem("纯 CPU 多核软件编码 (x264/x265)", "cpu")
        idx = self.backend_combo.findData(self.settings.preferred_backend)
        if idx >= 0:
            self.backend_combo.setCurrentIndex(idx)
        form.addRow("视频编码引擎:", self.backend_combo)

        self.chk_opencl = QCheckBox("开启 OpenCV OpenCL GPU 加速（加速去畸变/透视重映射）")
        self.chk_opencl.setChecked(self.settings.use_opencl)
        self.chk_opencl.setEnabled(caps.opencl_available)
        form.addRow("", self.chk_opencl)

        self.chk_hwdec = QCheckBox("开启 CUDA 硬件视频解码（支持常规转码极速通道）")
        self.chk_hwdec.setChecked(self.settings.use_hw_decode)
        self.chk_hwdec.setEnabled(caps.cuda_hwaccel)
        form.addRow("", self.chk_hwdec)

        self.img_workers_spin = QSpinBox()
        self.img_workers_spin.setRange(1, max(2, caps.cpu_logical_cores))
        self.img_workers_spin.setValue(self.settings.image_workers)
        self.img_workers_spin.setSuffix(" 路并发")
        form.addRow("批量图片并行数:", self.img_workers_spin)

        self.vid_workers_spin = QSpinBox()
        self.vid_workers_spin.setRange(1, 6)
        self.vid_workers_spin.setValue(self.settings.video_workers)
        self.vid_workers_spin.setSuffix(" 路并发")
        form.addRow("批量视频并行数:", self.vid_workers_spin)

        lay.addWidget(cfg_box)
        lay.addStretch(1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("SecondaryBtn")
        b_cancel.clicked.connect(self.reject)
        b_ok = QPushButton("保存配置")
        b_ok.setObjectName("PrimaryBtn")
        b_ok.clicked.connect(self._save)
        btns.addWidget(b_cancel)
        btns.addWidget(b_ok)
        lay.addLayout(btns)

    def _save(self) -> None:
        self.settings.preferred_backend = str(self.backend_combo.currentData())
        self.settings.use_opencl = self.chk_opencl.isChecked()
        self.settings.use_hw_decode = self.chk_hwdec.isChecked()
        self.settings.image_workers = int(self.img_workers_spin.value())
        self.settings.video_workers = int(self.vid_workers_spin.value())
        self.accept()
