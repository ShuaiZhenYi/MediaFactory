"""四点透视矫正（黑板/白板/PPT/文档拍平）交互工作台弹窗，同时支持图片与视频。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.image_ops import ImageProcessOptions
from core.media_info import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    classify_media,
    extract_video_frame,
    imread_unicode,
)
from core.perspective import (
    PerspectiveParams,
    compute_output_size,
    detect_quad_auto,
    order_quad_points,
    warp_perspective_image,
)
from core.video_ops import VideoProcessOptions
from .interactive_canvas import QuadSelectCanvas, bgr_to_qpixmap


class PerspectiveDialog(QDialog):
    """四点透视拉平工作台：选点 + 放大镜 + 实时拉平预览，支持加入队列或立即处理。"""

    def __init__(self, initial_files: Optional[List[str]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("四点透视拉平")
        self.resize(1160, 740)

        self._files: List[str] = []
        self._media_type: str = "image"
        self._frame_bgr: Optional[np.ndarray] = None
        self._preview_scale: float = 1.0
        self._preview_src: Optional[np.ndarray] = None
        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately: bool = False

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(45)
        self._debounce.timeout.connect(self._update_warped_preview)

        self._build_ui()

        if initial_files:
            self._load_files(initial_files)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左侧：文件条 + 交互四点选点画布
        left_col = QVBoxLayout()
        top_bar = QHBoxLayout()
        self.file_label = QLabel("未选择文件（支持图片或固定机位视频）")
        self.file_label.setObjectName("HeaderInfo")
        btn_pick = QPushButton("选择图片/视频...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_files)

        btn_auto = QPushButton("自动识别四角")
        btn_auto.setObjectName("PrimaryBtn")
        btn_auto.clicked.connect(self._run_auto_detect)

        btn_reset = QPushButton("重置角点")
        btn_reset.setObjectName("SecondaryBtn")
        btn_reset.clicked.connect(self._reset_points)

        top_bar.addWidget(self.file_label, 1)
        top_bar.addWidget(btn_pick)
        top_bar.addWidget(btn_auto)
        top_bar.addWidget(btn_reset)
        left_col.addLayout(top_bar)

        self.canvas = QuadSelectCanvas()
        self.canvas.pointsChanged.connect(lambda _: self._debounce.start())
        self.canvas.filesDropped.connect(self._load_files)
        left_col.addWidget(self.canvas, 1)

        # 视频抽帧条（仅视频模式可见）
        self.video_bar = QWidget()
        vb_lay = QHBoxLayout(self.video_bar)
        vb_lay.setContentsMargins(0, 2, 0, 0)
        vb_lay.addWidget(QLabel("视频预览帧位置:"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 95)
        self.frame_slider.setValue(15)
        self.frame_slider.sliderReleased.connect(self._reload_video_frame)
        self.frame_ts_label = QLabel("0.0s")
        vb_lay.addWidget(self.frame_slider, 1)
        vb_lay.addWidget(self.frame_ts_label)
        self.video_bar.setVisible(False)
        left_col.addWidget(self.video_bar)

        root.addLayout(left_col, 3)

        # 右侧：实时拍平预览 + 参数配置 + 确认按钮
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # 实时拍平预览小窗
        pv_box = QGroupBox("实时拍平效果预览")
        pv_lay = QVBoxLayout(pv_box)
        self.preview_label = QLabel("调整左侧四个角点，此处实时预览拉平效果")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(310, 210)
        self.preview_label.setStyleSheet("background: #1E242D; color: #94A3B8; border-radius: 6px;")
        self.size_info_label = QLabel("预计输出尺寸: --")
        self.size_info_label.setObjectName("MutedText")
        pv_lay.addWidget(self.preview_label)
        pv_lay.addWidget(self.size_info_label)
        right_col.addWidget(pv_box)

        # 参数设置卡片
        cfg_box = QGroupBox("拍平与画质增强设置")
        self.cfg_form = QFormLayout(cfg_box)
        form = self.cfg_form
        form.setSpacing(8)

        self.aspect_combo = QComboBox()
        self.aspect_combo.addItem("智能估算真实比例（推荐，防拉扁）", "auto")
        self.aspect_combo.addItem("按选中边长自然比例", "edge")
        self.aspect_combo.addItem("16:9 宽屏 / 黑板横幅", "16:9")
        self.aspect_combo.addItem("4:3 标准投影 / 白板", "4:3")
        self.aspect_combo.addItem("A4 横向文档", "a4_h")
        self.aspect_combo.addItem("A4 纵向文档", "a4_v")
        self.aspect_combo.addItem("自定义像素尺寸", "custom")
        self.aspect_combo.currentIndexChanged.connect(self._on_aspect_changed)
        form.addRow("输出比例:", self.aspect_combo)

        custom_row = QHBoxLayout()
        self.spin_w = QSpinBox()
        self.spin_w.setRange(64, 8192)
        self.spin_w.setValue(1920)
        self.spin_w.valueChanged.connect(lambda _: self._debounce.start())
        self.spin_h = QSpinBox()
        self.spin_h.setRange(64, 8192)
        self.spin_h.setValue(1080)
        self.spin_h.valueChanged.connect(lambda _: self._debounce.start())
        custom_row.addWidget(self.spin_w)
        custom_row.addWidget(QLabel("×"))
        custom_row.addWidget(self.spin_h)
        self.custom_size_widget = QWidget()
        self.custom_size_widget.setLayout(custom_row)
        form.addRow("自定义宽高:", self.custom_size_widget)
        form.setRowVisible(self.custom_size_widget, False)

        self.enhance_combo = QComboBox()
        self.enhance_combo.addItem("保持原色（最自然）", "none")
        self.enhance_combo.addItem("黑板粉笔字增强（抑反光+锐化）", "blackboard")
        self.enhance_combo.addItem("白板/纸质文档漂白（去阴影）", "whiteboard")
        self.enhance_combo.addItem("PPT / 投影清晰度锐化", "sharpen")
        self.enhance_combo.currentIndexChanged.connect(lambda _: self._debounce.start())
        form.addRow("板书画质增强:", self.enhance_combo)

        self.fmt_combo = QComboBox()
        form.addRow("输出格式:", self.fmt_combo)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(94)
        self.quality_spin.setSuffix(" %")
        form.addRow("画质/编码质量:", self.quality_spin)

        right_col.addWidget(cfg_box)
        right_col.addStretch(1)

        # 底部操作按钮
        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.clicked.connect(self.reject)

        self.btn_queue = QPushButton("加入任务队列")
        self.btn_queue.setObjectName("PrimaryBtn")
        self.btn_queue.clicked.connect(lambda: self._accept_task(run_now=False))

        self.btn_run_now = QPushButton("立即执行")
        self.btn_run_now.setObjectName("SuccessBtn")
        self.btn_run_now.clicked.connect(lambda: self._accept_task(run_now=True))

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(self.btn_queue)
        btn_row.addWidget(self.btn_run_now)
        right_col.addLayout(btn_row)

        root.addLayout(right_col, 1)

    def _pick_files(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择需要四点透视拉平的图片或视频",
            "",
            f"图片与视频 ({img_pat} {vid_pat});;图片 ({img_pat});;视频 ({vid_pat})",
        )
        if files:
            self._load_files(files)

    def _load_files(self, files: List[str]) -> None:
        first = files[0]
        mtype = classify_media(first)
        if mtype not in ("image", "video"):
            QMessageBox.warning(self, "不支持的格式", f"无法识别媒体类型: {first}")
            return

        # 保持同一批类型一致
        same_type = [f for f in files if classify_media(f) == mtype]
        self._files = same_type
        self._media_type = mtype

        try:
            if mtype == "image":
                self._frame_bgr = imread_unicode(first)
                self.video_bar.setVisible(False)
                self.fmt_combo.clear()
                for f in ("jpg", "png", "webp", "bmp"):
                    self.fmt_combo.addItem(f.upper(), f)
                self.quality_spin.setRange(50, 100)
                self.quality_spin.setValue(94)
                self.quality_spin.setSuffix(" %")
            else:
                self._frame_bgr, ts = extract_video_frame(first, self.frame_slider.value() / 100.0)
                self.frame_ts_label.setText(f"{ts:.1f}s")
                self.video_bar.setVisible(True)
                self.fmt_combo.clear()
                for f in ("mp4", "mkv", "mov"):
                    self.fmt_combo.addItem(f"{f.upper()} (硬件加速 H.264)", f)
                self.quality_spin.setRange(16, 30)
                self.quality_spin.setValue(20)
                self.quality_spin.setSuffix(" CRF(越小越清晰)")
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", f"无法打开文件:\n{exc}")
            return

        # 制作降采样源用于拖动角点时毫秒级预览
        h, w = self._frame_bgr.shape[:2]
        self._preview_scale = min(1.0, 900.0 / max(h, w))
        if self._preview_scale < 1.0:
            self._preview_src = cv2.resize(
                self._frame_bgr,
                (int(w * self._preview_scale), int(h * self._preview_scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self._preview_src = self._frame_bgr

        name = Path(first).name
        extra = f" 等 {len(self._files)} 个文件（同机位批量应用）" if len(self._files) > 1 else ""
        self.file_label.setText(f"{'🎬' if mtype == 'video' else '🖼️'} {name}{extra} ({w}×{h})")

        # 加载后自动尝试找一次四边角点，省去手动初调
        quad, detected = detect_quad_auto(self._frame_bgr)
        self.canvas.set_image(self._frame_bgr, quad)
        if detected:
            self.size_info_label.setText("✨ 已自动定位主体四边形，可拖动角点微调")
        self._update_warped_preview()

    def _reload_video_frame(self) -> None:
        if self._media_type != "video" or not self._files:
            return
        try:
            pts = self.canvas.get_points()
            self._frame_bgr, ts = extract_video_frame(self._files[0], self.frame_slider.value() / 100.0)
            self.frame_ts_label.setText(f"{ts:.1f}s")
            h, w = self._frame_bgr.shape[:2]
            self._preview_scale = min(1.0, 900.0 / max(h, w))
            self._preview_src = (
                cv2.resize(self._frame_bgr, (int(w * self._preview_scale), int(h * self._preview_scale)), interpolation=cv2.INTER_AREA)
                if self._preview_scale < 1.0
                else self._frame_bgr
            )
            self.canvas.set_image(self._frame_bgr, pts)
            self._update_warped_preview()
        except Exception:
            pass

    def _run_auto_detect(self) -> None:
        if self._frame_bgr is None:
            return
        quad, detected = detect_quad_auto(self._frame_bgr)
        self.canvas.set_points(quad)
        if not detected:
            QMessageBox.information(self, "提示", "未检测到足够清晰的高对比度四边形轮廓，已重置为居中参考框，请直接拖动 4 个角点精准定位。")

    def _reset_points(self) -> None:
        if self._frame_bgr is None:
            return
        h, w = self._frame_bgr.shape[:2]
        mx, my = w * 0.12, h * 0.12
        self.canvas.set_points([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]])

    def _on_aspect_changed(self) -> None:
        is_custom = self.aspect_combo.currentData() == "custom"
        self.cfg_form.setRowVisible(self.custom_size_widget, is_custom)
        self._debounce.start()

    def _current_params(self) -> PerspectiveParams:
        pts = order_quad_points(self.canvas.get_points())
        pts_tuple = tuple((float(p[0]), float(p[1])) for p in pts)
        ref_sz: Optional[Tuple[int, int]] = None
        if self._frame_bgr is not None:
            ref_h, ref_w = self._frame_bgr.shape[:2]
            ref_sz = (int(ref_w), int(ref_h))
        return PerspectiveParams(
            points=pts_tuple,  # type: ignore[arg-type]
            aspect_mode=str(self.aspect_combo.currentData()),
            custom_width=int(self.spin_w.value()),
            custom_height=int(self.spin_h.value()),
            enhance_mode=str(self.enhance_combo.currentData()),
            ensure_even_size=(self._media_type == "video"),
            reference_size=ref_sz,
        )

    def _update_warped_preview(self) -> None:
        if self._frame_bgr is None or self._preview_src is None:
            return
        params_full = self._current_params()
        ordered_full = order_quad_points(params_full.points)
        out_w, out_h = compute_output_size(
            ordered_full,
            self._frame_bgr.shape[:2],
            aspect_mode=params_full.aspect_mode,
            custom_width=params_full.custom_width,
            custom_height=params_full.custom_height,
            ensure_even=params_full.ensure_even_size,
        )
        self.size_info_label.setText(f"预计输出分辨率: {out_w} × {out_h} px")

        # 在降采样图上执行极速实时预览
        pts_small = ordered_full * self._preview_scale
        p_small = PerspectiveParams(
            points=tuple((float(p[0]), float(p[1])) for p in pts_small),  # type: ignore[arg-type]
            aspect_mode="custom",
            custom_width=max(64, int(out_w * min(1.0, 420.0 / max(out_w, out_h)))),
            custom_height=max(64, int(out_h * min(1.0, 420.0 / max(out_w, out_h)))),
            enhance_mode=params_full.enhance_mode,
        )
        warped = warp_perspective_image(self._preview_src, p_small, use_opencl=False)
        pm = bgr_to_qpixmap(warped)
        scaled = pm.scaled(
            self.preview_label.width() - 8,
            self.preview_label.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled)

    def _accept_task(self, run_now: bool) -> None:
        if not self._files or self._frame_bgr is None:
            QMessageBox.warning(self, "未选择文件", "请先选择需要处理的图片或视频文件。")
            return

        params = self._current_params()
        fmt = str(self.fmt_combo.currentData())
        enh_text = self.enhance_combo.currentText().split("（")[0]
        ordered = order_quad_points(params.points)
        out_w, out_h = compute_output_size(
            ordered,
            self._frame_bgr.shape[:2],
            aspect_mode=params.aspect_mode,
            custom_width=params.custom_width,
            custom_height=params.custom_height,
            ensure_even=params.ensure_even_size,
        )

        from concurrent.futures import ThreadPoolExecutor
        from core.media_info import probe_media
        from core.perspective import resolve_points_for_shape

        ref_h, ref_w = self._frame_bgr.shape[:2]
        with ThreadPoolExecutor(max_workers=4) as probe_pool:
            probed_infos = list(probe_pool.map(probe_media, self._files))

        if len(self._files) > 1:
            sizes = {(fi.width or ref_w, fi.height or ref_h) for fi in probed_infos}
            diff_note = "检测到分辨率/宽高比不一致，" if len(sizes) > 1 else ""
            ans = QMessageBox.question(
                self,
                "批量透视构图确认",
                f"当前待处理共 {len(self._files)} 个文件（{diff_note}仅预览了首张构图）。\n"
                "是否将当前归一化四角点统一套用到整批素材？若各素材视角不同，请点「No」逐个确认。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self.result_tasks = []
        for fpath, f_info in zip(self._files, probed_infos):
            # 统一换算为归一化坐标契约 (MF-16)，兼容跨分辨率批量安全映射
            tw = f_info.width if f_info.width > 0 else ref_w
            th = f_info.height if f_info.height > 0 else ref_h
            mapped_pts = resolve_points_for_shape(params, (th, tw))
            norm_pts = tuple(
                (float(p[0]) / float(max(1, tw)), float(p[1]) / float(max(1, th)))
                for p in mapped_pts
            )
            file_params = PerspectiveParams(
                points=norm_pts,  # type: ignore[arg-type]
                aspect_mode=params.aspect_mode,
                custom_width=params.custom_width,
                custom_height=params.custom_height,
                enhance_mode=params.enhance_mode,
                ensure_even_size=params.ensure_even_size,
                normalized=True,
                reference_size=(tw, th),
            )
            f_out_w, f_out_h = compute_output_size(
                mapped_pts,
                (th, tw),
                aspect_mode=file_params.aspect_mode,
                custom_width=file_params.custom_width,
                custom_height=file_params.custom_height,
                ensure_even=file_params.ensure_even_size,
            )
            if self._media_type == "image":
                opt = ImageProcessOptions(
                    output_format=fmt,
                    quality=int(self.quality_spin.value()),
                    enable_perspective=True,
                    perspective=file_params,
                )
                summary = f"{fmt.upper()} · {f_out_w}×{f_out_h} · {enh_text}"
                label = "📐 图片四点拍平"
            else:
                opt = VideoProcessOptions(
                    mode="visual_pipeline",
                    output_format=fmt,
                    video_codec="h264",
                    quality_crf=int(self.quality_spin.value()),
                    enable_perspective=True,
                    perspective=file_params,
                )
                summary = f"{fmt.upper()} · {f_out_w}×{f_out_h} · {enh_text}"
                label = "📐 视频四点拍平"
            self.result_tasks.append((fpath, label, summary, opt, "_平面矫正"))

        self.run_immediately = run_now
        self.accept()
