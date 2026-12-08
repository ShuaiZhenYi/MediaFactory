"""组合一键视觉链路工作台：先智能去除镜头畸变 -> 再四点透视拉平黑板（单次融合 LUT 重映射）。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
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
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.image_ops import ImageProcessOptions
from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media, extract_video_frame, imread_unicode
from core.perspective import PerspectiveParams, detect_quad_auto, order_quad_points, warp_perspective_image
from core.undistort import DistortionDiagnosis, UndistortParams, auto_estimate_distortion, undistort_image
from core.video_ops import VideoProcessOptions
from .interactive_canvas import CompareCanvas, QuadSelectCanvas, bgr_to_qpixmap


class _DiagThread(QThread):
    done = Signal(object)

    def __init__(self, img: np.ndarray, path: Optional[str]) -> None:
        super().__init__()
        self._img = img
        self._path = path

    def run(self) -> None:
        self.done.emit(auto_estimate_distortion(self._img, self._path))


class CombinedWorkflowDialog(QDialog):
    """两步式组合链路：第 1 步智能去畸变，第 2 步在笔直画面上四点拉平黑板，底层单次重映射出片。"""

    def __init__(self, initial_files: Optional[List[str]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("✨ 组合链路：智能去畸变 + 四点黑板拍平（单次重映射无损画质）")
        self.resize(1180, 760)

        self._files: List[str] = []
        self._media_type = "image"
        self._raw_bgr: Optional[np.ndarray] = None
        self._undist_bgr: Optional[np.ndarray] = None
        self._step = 0
        self._worker: Optional[_DiagThread] = None

        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately = False

        self._debounce_u = QTimer(self)
        self._debounce_u.setSingleShot(True)
        self._debounce_u.setInterval(50)
        self._debounce_u.timeout.connect(self._update_step1_preview)

        self._debounce_p = QTimer(self)
        self._debounce_p.setSingleShot(True)
        self._debounce_p.setInterval(50)
        self._debounce_p.timeout.connect(self._update_step2_preview)

        self._build_ui()
        if initial_files:
            self._load_files(initial_files)

    def _build_ui(self) -> None:
        main = QVBoxLayout(self)
        main.setContentsMargins(12, 12, 12, 12)
        main.setSpacing(10)

        # 顶部步骤引导栏
        header = QHBoxLayout()
        self.step_banner = QLabel("步骤 1 / 2：自动识别并去除广角镜头畸变 → 随后进入四点黑板拉平")
        self.step_banner.setStyleSheet("font-size: 14px; font-weight: 700; color: #1D4ED8;")
        btn_pick = QPushButton("选择图片/视频...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_files)
        header.addWidget(self.step_banner, 1)
        header.addWidget(btn_pick)
        main.addLayout(header)

        # 步骤栈
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_step1_page())
        self.stack.addWidget(self._build_step2_page())
        main.addWidget(self.stack, 1)

        # 底部导航栏
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("← 返回第 1 步（调去畸变）")
        self.btn_prev.setObjectName("SecondaryBtn")
        self.btn_prev.clicked.connect(self._go_step1)
        self.btn_prev.setVisible(False)

        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.clicked.connect(self.reject)

        self.btn_next = QPushButton("下一步：四点拉平黑板 →")
        self.btn_next.setObjectName("PrimaryBtn")
        self.btn_next.clicked.connect(self._go_step2)

        self.btn_queue = QPushButton("加入任务队列")
        self.btn_queue.setObjectName("PrimaryBtn")
        self.btn_queue.clicked.connect(lambda: self._finish(run_now=False))
        self.btn_queue.setVisible(False)

        self.btn_run = QPushButton("▶ 立即执行融合渲染")
        self.btn_run.setObjectName("SuccessBtn")
        self.btn_run.clicked.connect(lambda: self._finish(run_now=True))
        self.btn_run.setVisible(False)

        nav.addWidget(self.btn_prev)
        nav.addStretch(1)
        nav.addWidget(btn_cancel)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_queue)
        nav.addWidget(self.btn_run)
        main.addLayout(nav)

    def _build_step1_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        self.compare_canvas = CompareCanvas()
        self.compare_canvas.filesDropped.connect(self._load_files)
        lay.addWidget(self.compare_canvas, 3)

        right = QVBoxLayout()
        box = QGroupBox("第 1 步：智能去畸变参数")
        form = QFormLayout(box)

        self.diag_lbl = QLabel("请选择图片或视频以自动诊断镜头畸变")
        self.diag_lbl.setWordWrap(True)
        self.diag_lbl.setStyleSheet("color: #1E3A5F; font-weight: 600;")
        form.addRow(self.diag_lbl)

        self.k1_spin = QDoubleSpinBox()
        self.k1_spin.setRange(-0.70, 0.40)
        self.k1_spin.setSingleStep(0.01)
        self.k1_spin.setDecimals(3)
        self.k1_spin.valueChanged.connect(lambda _: self._debounce_u.start())
        form.addRow("主畸变 k1:", self.k1_spin)

        self.k2_spin = QDoubleSpinBox()
        self.k2_spin.setRange(-0.20, 0.35)
        self.k2_spin.setSingleStep(0.01)
        self.k2_spin.setDecimals(3)
        self.k2_spin.valueChanged.connect(lambda _: self._debounce_u.start())
        form.addRow("边缘补偿 k2:", self.k2_spin)

        self.chk_crop = QCheckBox("自动裁切边缘黑角")
        self.chk_crop.setChecked(True)
        self.chk_crop.toggled.connect(lambda _: self._debounce_u.start())
        form.addRow("", self.chk_crop)

        right.addWidget(box)
        tip = QLabel("💡 技术亮点：两步完成后，引擎会把「去畸变」和「透视拉平」合并成单次像素重映射（Combined LUT），避免二次模糊，文字更清晰、视频处理提速近 2 倍！")
        tip.setWordWrap(True)
        tip.setStyleSheet("background: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 6px; padding: 10px; color: #065F46;")
        right.addWidget(tip)
        right.addStretch(1)
        lay.addLayout(right, 1)
        return page

    def _build_step2_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        self.quad_canvas = QuadSelectCanvas()
        self.quad_canvas.pointsChanged.connect(lambda _: self._debounce_p.start())
        lay.addWidget(self.quad_canvas, 3)

        right = QVBoxLayout()
        pv_box = QGroupBox("最终拍平预览")
        pv_l = QVBoxLayout(pv_box)
        self.final_preview = QLabel("预览区")
        self.final_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.final_preview.setMinimumSize(290, 190)
        self.final_preview.setStyleSheet("background: #1E242D; color: #94A3B8; border-radius: 6px;")
        pv_l.addWidget(self.final_preview)
        right.addWidget(pv_box)

        cfg = QGroupBox("第 2 步：黑板拍平与输出设置")
        form = QFormLayout(cfg)

        btn_auto_q = QPushButton("✨ 自动找四边角点")
        btn_auto_q.setObjectName("SecondaryBtn")
        btn_auto_q.clicked.connect(self._auto_quad)
        form.addRow(btn_auto_q)

        self.aspect_combo = QComboBox()
        self.aspect_combo.addItem("智能估算真实比例", "auto")
        self.aspect_combo.addItem("按边长自然比例", "edge")
        self.aspect_combo.addItem("16:9 宽屏", "16:9")
        self.aspect_combo.addItem("4:3 标准", "4:3")
        self.aspect_combo.addItem("A4 横向", "a4_h")
        self.aspect_combo.currentIndexChanged.connect(lambda _: self._debounce_p.start())
        form.addRow("输出比例:", self.aspect_combo)

        self.enhance_combo = QComboBox()
        self.enhance_combo.addItem("黑板粉笔字增强", "blackboard")
        self.enhance_combo.addItem("白板/文档去阴影漂白", "whiteboard")
        self.enhance_combo.addItem("保持原色", "none")
        self.enhance_combo.addItem("清晰度锐化", "sharpen")
        self.enhance_combo.currentIndexChanged.connect(lambda _: self._debounce_p.start())
        form.addRow("板书增强:", self.enhance_combo)

        self.fmt_combo = QComboBox()
        form.addRow("输出格式:", self.fmt_combo)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(94)
        form.addRow("输出质量:", self.quality_spin)

        right.addWidget(cfg)
        right.addStretch(1)
        lay.addLayout(right, 1)
        return page

    def _pick_files(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图片或视频", "", f"图片与视频 ({img_pat} {vid_pat})"
        )
        if files:
            self._load_files(files)

    def _load_files(self, files: List[str]) -> None:
        first = files[0]
        mtype = classify_media(first)
        if mtype not in ("image", "video"):
            return
        self._files = [f for f in files if classify_media(f) == mtype]
        self._media_type = mtype

        try:
            if mtype == "image":
                self._raw_bgr = imread_unicode(first)
                self.fmt_combo.clear()
                for f in ("jpg", "png", "webp"):
                    self.fmt_combo.addItem(f.upper(), f)
                self.quality_spin.setRange(50, 100)
                self.quality_spin.setValue(94)
            else:
                self._raw_bgr, _ = extract_video_frame(first, 0.15)
                self.fmt_combo.clear()
                for f in ("mp4", "mkv", "mov"):
                    self.fmt_combo.addItem(f"{f.upper()} (硬件加速)", f)
                self.quality_spin.setRange(16, 30)
                self.quality_spin.setValue(20)
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", str(exc))
            return

        self.compare_canvas.set_images(self._raw_bgr, self._raw_bgr)
        self.diag_lbl.setText("⏳ 正在智能诊断镜头畸变...")
        self._worker = _DiagThread(self._raw_bgr, first if mtype == "image" else None)
        self._worker.done.connect(self._on_diag)
        self._worker.start()

    def _on_diag(self, diag: DistortionDiagnosis) -> None:
        self.diag_lbl.setText(f"诊断结果：{diag.distortion_type}（置信度 {int(diag.confidence * 100)}%）\n{diag.reason}")
        self._raw_curves = diag.detected_curves
        self.k1_spin.setValue(diag.recommended_k1)
        self.k2_spin.setValue(diag.recommended_k2)
        self._update_step1_preview()

    def _current_u_params(self) -> UndistortParams:
        return UndistortParams(
            k1=float(self.k1_spin.value()),
            k2=float(self.k2_spin.value()),
            auto_crop=self.chk_crop.isChecked(),
            ensure_even_size=(self._media_type == "video"),
        )

    def _update_step1_preview(self) -> None:
        if self._raw_bgr is None:
            return
        h, w = self._raw_bgr.shape[:2]
        scale = min(1.0, 1000.0 / max(h, w))
        src = cv2.resize(self._raw_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else self._raw_bgr
        proc = undistort_image(src, self._current_u_params(), use_opencl=False)
        self.compare_canvas.set_images(src, proc)
        raw_curves = getattr(self, "_raw_curves", None)
        if raw_curves:
            sx = src.shape[1] / float(w)
            sy = src.shape[0] / float(h)
            scaled = [c * np.array([sx, sy], dtype=np.float32) for c in raw_curves]
            self.compare_canvas.set_detected_curves(scaled)

    def _go_step2(self) -> None:
        if self._raw_bgr is None:
            QMessageBox.warning(self, "提示", "请先选择图片或视频文件。")
            return
        self._undist_bgr = undistort_image(self._raw_bgr, self._current_u_params(), use_opencl=True)
        quad, _ = detect_quad_auto(self._undist_bgr)
        self.quad_canvas.set_image(self._undist_bgr, quad)
        self.stack.setCurrentIndex(1)
        self.step_banner.setText("步骤 2 / 2：在已去畸变的画面上精确选中黑板/文档 4 个角点")
        self.btn_prev.setVisible(True)
        self.btn_next.setVisible(False)
        self.btn_queue.setVisible(True)
        self.btn_run.setVisible(True)
        self._update_step2_preview()

    def _go_step1(self) -> None:
        self.stack.setCurrentIndex(0)
        self.step_banner.setText("步骤 1 / 2：自动识别并去除广角镜头畸变 → 随后进入四点黑板拉平")
        self.btn_prev.setVisible(False)
        self.btn_next.setVisible(True)
        self.btn_queue.setVisible(False)
        self.btn_run.setVisible(False)

    def _auto_quad(self) -> None:
        if self._undist_bgr is None:
            return
        quad, _ = detect_quad_auto(self._undist_bgr)
        self.quad_canvas.set_points(quad)

    def _current_p_params(self) -> PerspectiveParams:
        ordered = order_quad_points(self.quad_canvas.get_points())
        return PerspectiveParams(
            points=tuple((float(p[0]), float(p[1])) for p in ordered),  # type: ignore[arg-type]
            aspect_mode=str(self.aspect_combo.currentData()),
            enhance_mode=str(self.enhance_combo.currentData()),
            ensure_even_size=(self._media_type == "video"),
        )

    def _update_step2_preview(self) -> None:
        if self._undist_bgr is None:
            return
        h, w = self._undist_bgr.shape[:2]
        scale = min(1.0, 720.0 / max(h, w))
        src = cv2.resize(self._undist_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else self._undist_bgr
        pts_s = order_quad_points(self.quad_canvas.get_points()) * scale
        p_s = PerspectiveParams(
            points=tuple((float(p[0]), float(p[1])) for p in pts_s),  # type: ignore[arg-type]
            aspect_mode=str(self.aspect_combo.currentData()),
            enhance_mode=str(self.enhance_combo.currentData()),
        )
        warped = warp_perspective_image(src, p_s, use_opencl=False)
        pm = bgr_to_qpixmap(warped).scaled(
            self.final_preview.width() - 8,
            self.final_preview.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.final_preview.setPixmap(pm)

    def _finish(self, run_now: bool) -> None:
        if not self._files or self._undist_bgr is None:
            return
        u_p = self._current_u_params()
        p_p = self._current_p_params()
        fmt = str(self.fmt_combo.currentData())

        self.result_tasks = []
        for fpath in self._files:
            if self._media_type == "image":
                opt = ImageProcessOptions(
                    output_format=fmt,
                    quality=int(self.quality_spin.value()),
                    enable_undistort=True,
                    undistort=u_p,
                    enable_perspective=True,
                    perspective=p_p,
                )
                label = "✨ 图片去畸变+拍平"
            else:
                opt = VideoProcessOptions(
                    mode="visual_pipeline",
                    output_format=fmt,
                    video_codec="h264",
                    quality_crf=int(self.quality_spin.value()),
                    enable_undistort=True,
                    undistort=u_p,
                    enable_perspective=True,
                    perspective=p_p,
                )
                label = "✨ 视频去畸变+拍平"
            summary = f"{fmt.upper()} · k1={u_p.k1:+.2f} + 四点拍平（单次融合映射）"
            self.result_tasks.append((fpath, label, summary, opt, "_去畸变拍平"))

        self.run_immediately = run_now
        self.accept()
