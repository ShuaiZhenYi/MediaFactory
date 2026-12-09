"""新一代照片 / 视频双轨 AI 神经网络画质与分辨率增强工作台（DAT-2 / RealPLKSR / SPAN + 实时 10x 对比）。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.enhance_ops import (
    AI_MODELS,
    DEFAULT_PHOTO_MODEL,
    DEFAULT_VIDEO_MODEL,
    EnhanceParams,
    detect_onnx_acceleration_summary,
    enhance_frame_with_engine,
    get_models_for_media,
    is_superres_model_available,
)
from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media, extract_video_frame, imread_unicode
from .interactive_canvas import CompareCanvas


class _AiPreviewWorker(QThread):
    """后台运行与导出完全一致的新一代 ONNX 超分引擎生成预览图，不卡 UI。"""

    done = Signal(int, object, str)  # seq, proc_bgr, info_text
    failed = Signal(int, str)

    def __init__(self, seq: int, src_bgr: np.ndarray, params: EnhanceParams, media_type: str) -> None:
        super().__init__()
        self._seq = seq
        self._src = src_bgr.copy()
        self._params = params
        self._media_type = media_type
        self.cancel_event = threading.Event()

    def run(self) -> None:
        import time

        t0 = time.perf_counter()
        try:
            out, engine_label = enhance_frame_with_engine(
                self._src,
                self._params,
                ensure_even_size=False,
                cancel_event=self.cancel_event,
                media_type=self._media_type,
            )
            if self.cancel_event.is_set():
                return
            dt = time.perf_counter() - t0
            self.done.emit(self._seq, out, f"{engine_label} 预览完成 ({dt:.2f}s · {out.shape[1]}×{out.shape[0]})")
        except InterruptedError:
            return
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.failed.emit(self._seq, str(exc))


class EnhanceDialog(QDialog):
    """新一代照片 / 视频双轨 AI 画质增强与超分辨率工作台。"""

    def __init__(self, initial_files: Optional[List[str]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("画质与分辨率增强")
        self.resize(1180, 760)

        self._files: List[str] = []
        self._media_type = "image"
        self._frame_bgr: Optional[np.ndarray] = None
        self._preview_src: Optional[np.ndarray] = None
        self._worker: Optional[_AiPreviewWorker] = None
        self._retired_workers: List[QThread] = []
        self._preview_seq: int = 0

        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately = False

        self._build_ui()
        if initial_files:
            self._load_files(initial_files)

    def _retire_worker(self, worker: Optional[_AiPreviewWorker]) -> None:
        if worker is None:
            return
        worker.cancel_event.set()
        try:
            worker.disconnect()
        except Exception:
            pass
        if worker.isRunning():
            if worker not in self._retired_workers:
                self._retired_workers.append(worker)
                worker.finished.connect(lambda w=worker: self._cleanup_retired(w))
        else:
            worker.deleteLater()

    def _cleanup_retired(self, worker: QThread) -> None:
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        worker.deleteLater()

    def _shutdown_workers(self) -> None:
        self._preview_seq += 1
        workers: List[QThread] = []
        for w in (self._worker, *self._retired_workers):
            if w is not None and w not in workers:
                workers.append(w)
        self._worker = None
        for w in workers:
            if isinstance(w, _AiPreviewWorker):
                w.cancel_event.set()
            try:
                w.disconnect()
            except Exception:
                pass
            if w.isRunning():
                w.wait(30000)
        self._retired_workers.clear()

    def close(self) -> bool:
        self._shutdown_workers()
        return super().close()

    def done(self, result: int) -> None:
        self._shutdown_workers()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左侧：文件栏 + 10x 滚轮前后对比画布 + 视频时间轴
        left = QVBoxLayout()
        top = QHBoxLayout()
        self.file_label = QLabel("未选择文件（可直接将图片或视频拖入下方画布）")
        self.file_label.setObjectName("HeaderInfo")
        btn_pick = QPushButton("选择图片/视频...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_files)

        self.btn_ai_preview = QPushButton("运行真实 AI 对比预览")
        self.btn_ai_preview.setObjectName("PrimaryBtn")
        self.btn_ai_preview.clicked.connect(self._run_ai_preview)

        top.addWidget(self.file_label, 1)
        top.addWidget(btn_pick)
        top.addWidget(self.btn_ai_preview)
        left.addLayout(top)

        self.canvas = CompareCanvas()
        self.canvas.set_labels("增强前 · 原画", "增强后 · 新一代 AI 重建")
        self.canvas.set_overlays(show_curves=False, show_grid=False)
        self.canvas.filesDropped.connect(self._load_files)
        left.addWidget(self.canvas, 1)

        self.video_bar = QWidget()
        vb = QHBoxLayout(self.video_bar)
        vb.setContentsMargins(0, 2, 0, 0)
        vb.addWidget(QLabel("视频抽帧位置:"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 95)
        self.frame_slider.setValue(15)
        self.frame_slider.sliderReleased.connect(self._reload_video_frame)
        self.frame_ts_lbl = QLabel("0.0s")
        vb.addWidget(self.frame_slider, 1)
        vb.addWidget(self.frame_ts_lbl)
        self.video_bar.setVisible(False)
        left.addWidget(self.video_bar)

        bar_bot = QHBoxLayout()
        self.res_banner = QLabel("照片默认 DAT-2 旗舰模型 · 视频默认 SPAN 均衡模型 · 滚轮放大至 1000% 细看纹理")
        self.res_banner.setObjectName("HeaderInfo")
        btn_rst = QPushButton("复位缩放 (100%)")
        btn_rst.setObjectName("SecondaryBtn")
        btn_rst.clicked.connect(self.canvas.reset_view)
        bar_bot.addWidget(self.res_banner, 1)
        bar_bot.addWidget(btn_rst)
        left.addLayout(bar_bot)
        root.addLayout(left, 3)

        # 右侧：AI 引擎状态 + 双轨模型与反假纹配置
        right = QVBoxLayout()
        right.setSpacing(10)

        badge = QFrame()
        badge.setObjectName("DiagCard")
        bl = QVBoxLayout(badge)
        bl.setContentsMargins(12, 10, 12, 10)
        accel_txt, has_gpu = detect_onnx_acceleration_summary()
        ready_cnt = sum(1 for k in AI_MODELS if is_superres_model_available(k))
        if ready_cnt > 0:
            st_title = QLabel(f"新一代 ONNX AI 引擎已就绪（{ready_cnt}/{len(AI_MODELS)} 模型）")
            st_title.setStyleSheet(
                f"font-size: 13px; font-weight: 700; color: {'#10B981' if has_gpu else '#3B82F6'};"
            )
            st_desc = QLabel(
                f"推理后端：{accel_txt}\n"
                "照片默认 DAT-2 / RealPLKSR 追求真实质感；视频默认 NTIRE 2024 冠军 SPAN 兼顾高清与极速，并内置平坦区防假纹保护。"
            )
        else:
            st_title = QLabel("未检测到本地新一代 ONNX 模型")
            st_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #EF4444;")
            st_desc = QLabel("请先运行 `python setup_engines.py` 下载并校验新一代模型，或在下方导入自定义本地 .onnx 模型。")
        st_desc.setWordWrap(True)
        st_desc.setObjectName("DiagBanner")
        bl.addWidget(st_title)
        bl.addWidget(st_desc)
        right.addWidget(badge)

        ai_box = QGroupBox("AI 超分神经网络配置")
        form = QFormLayout(ai_box)
        form.setSpacing(9)

        self.track_badge_lbl = QLabel("当前模式：照片画质优化（优先极致实拍细节）")
        self.track_badge_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #3B82F6;")
        form.addRow("", self.track_badge_lbl)

        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("AI 模型:", self.model_combo)

        self.model_desc_lbl = QLabel("")
        self.model_desc_lbl.setWordWrap(True)
        self.model_desc_lbl.setStyleSheet("font-size: 11px; color: #64748B;")
        form.addRow("", self.model_desc_lbl)
        self._populate_models_for_media("image")

        self.scale_combo = QComboBox()
        self.scale_combo.addItem("1.0x 原分辨率 AI 超采样修复（不改尺寸，画质重塑）", 1.0)
        self.scale_combo.addItem("2.0x 双倍分辨率（如 720p→1440p / 1080p→4K）", 2.0)
        self.scale_combo.addItem("3.0x 三倍超清放大", 3.0)
        self.scale_combo.addItem("4.0x 四倍极限超清放大", 4.0)
        self.scale_combo.setCurrentIndex(1)
        self.scale_combo.currentIndexChanged.connect(self._update_res_text)
        form.addRow("目标分辨率倍率:", self.scale_combo)

        self.guard_spin = QDoubleSpinBox()
        self.guard_spin.setRange(0.00, 1.00)
        self.guard_spin.setSingleStep(0.10)
        self.guard_spin.setValue(0.65)
        self.guard_spin.setToolTip("保护光滑门板/白墙不出现错误网纹，同时完整保留门锁、文字、毛发等真实边缘细节（0=关闭，推荐 0.65）")
        form.addRow("平坦区防假纹保护:", self.guard_spin)

        self.blend_spin = QDoubleSpinBox()
        self.blend_spin.setRange(0.30, 1.00)
        self.blend_spin.setSingleStep(0.05)
        self.blend_spin.setValue(1.00)
        self.blend_spin.setToolTip("1.0 为纯 AI 重建；调至 0.80~0.92 可混入部分原始胶片质感")
        form.addRow("AI 重建融合强度:", self.blend_spin)

        right.addWidget(ai_box)

        # 进阶自定义 ONNX 模型
        onnx_box = QGroupBox("进阶可选：自定义本地 .onnx 超分模型")
        ol = QHBoxLayout(onnx_box)
        self.onnx_edit = QLineEdit()
        self.onnx_edit.setPlaceholderText("留空默认使用上方内置新一代照片 / 视频 ONNX 模型")
        btn_onnx = QPushButton("浏览...")
        btn_onnx.setObjectName("SecondaryBtn")
        btn_onnx.clicked.connect(self._pick_onnx)
        ol.addWidget(self.onnx_edit, 1)
        ol.addWidget(btn_onnx)
        right.addWidget(onnx_box)

        # 输出设置
        out_box = QGroupBox("输出格式与质量")
        of = QFormLayout(out_box)
        self.fmt_combo = QComboBox()
        for f in ("png", "jpg", "webp"):
            self.fmt_combo.addItem(f.upper(), f)
        of.addRow("输出格式:", self.fmt_combo)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(95)
        self.quality_spin.setSuffix(" %")
        of.addRow("画质/编码质量:", self.quality_spin)
        right.addWidget(out_box)

        right.addStretch(1)

        btns = QHBoxLayout()
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("SecondaryBtn")
        b_cancel.clicked.connect(self.reject)
        b_queue = QPushButton("加入任务队列")
        b_queue.setObjectName("PrimaryBtn")
        b_queue.clicked.connect(lambda: self._accept(False))
        b_run = QPushButton("立即增强")
        b_run.setObjectName("SuccessBtn")
        b_run.clicked.connect(lambda: self._accept(True))
        btns.addWidget(b_cancel)
        btns.addWidget(b_queue)
        btns.addWidget(b_run)
        right.addLayout(btns)
        root.addLayout(right, 1)

    def _populate_models_for_media(self, media_type: str) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        want_kind = "video" if media_type == "video" else "photo"
        for mkey, meta in get_models_for_media(media_type):
            tag = "[推荐] " if meta.get("media_kind") == want_kind else "[跨类可选] "
            self.model_combo.addItem(f"{tag}{meta['label']}", mkey)
        default_key = DEFAULT_VIDEO_MODEL if media_type == "video" else DEFAULT_PHOTO_MODEL
        idx = self.model_combo.findData(default_key)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        cur_key = str(self.model_combo.currentData() or default_key)
        self.model_desc_lbl.setText(str(AI_MODELS[cur_key]["desc"]))
        self.track_badge_lbl.setText(
            "当前模式：视频画质优化（SPAN 高速均衡，兼顾清晰度与导出时间）"
            if media_type == "video"
            else "当前模式：照片画质优化（DAT-2 / RealPLKSR 最高画质优先）"
        )
        self.model_combo.blockSignals(False)

    def _pick_files(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择需要 AI 增强的图片或视频", "", f"图片与视频 ({img_pat} {vid_pat})"
        )
        if files:
            self._load_files(files)

    def _pick_onnx(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择本地 ONNX 模型", "", "ONNX 模型 (*.onnx)")
        if p:
            self.onnx_edit.setText(p)
            if self._preview_src is not None:
                self._run_ai_preview()

    def _on_model_changed(self) -> None:
        key = str(self.model_combo.currentData())
        if key in AI_MODELS:
            self.model_desc_lbl.setText(str(AI_MODELS[key]["desc"]))
        if self._preview_src is not None:
            self._run_ai_preview()

    def _load_files(self, files: List[str]) -> None:
        first = files[0]
        mtype = classify_media(first)
        if mtype not in ("image", "video"):
            return
        self._files = [f for f in files if classify_media(f) == mtype]
        self._media_type = mtype

        try:
            if mtype == "image":
                self._frame_bgr = imread_unicode(first)
                self.video_bar.setVisible(False)
                self._populate_models_for_media("image")
                self.fmt_combo.clear()
                for f in ("png", "jpg", "webp"):
                    self.fmt_combo.addItem(f.upper(), f)
                self.quality_spin.setRange(50, 100)
                self.quality_spin.setValue(95)
                self.quality_spin.setSuffix(" %")
            else:
                self._frame_bgr, ts = extract_video_frame(first, self.frame_slider.value() / 100.0)
                self.frame_ts_lbl.setText(f"{ts:.1f}s")
                self.video_bar.setVisible(True)
                self._populate_models_for_media("video")
                self.fmt_combo.clear()
                for f in ("mp4", "mkv", "mov"):
                    self.fmt_combo.addItem(f"{f.upper()} (硬件加速 H.264)", f)
                self.quality_spin.setRange(16, 26)
                self.quality_spin.setValue(18)
                self.quality_spin.setSuffix(" CRF")
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", str(exc))
            return

        h, w = self._frame_bgr.shape[:2]
        _, has_gpu = detect_onnx_acceleration_summary()
        # 有 DirectML/CUDA GPU 时高清快速预览；纯 CPU 模式下对重型照片模型缩至单 tile 保证秒级响应与优雅退出
        if mtype == "video":
            max_side = 960.0 if has_gpu else 480.0
        else:
            max_side = 640.0 if has_gpu else 128.0
        scale = min(1.0, max_side / max(h, w))
        self._preview_src = (
            cv2.resize(self._frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else self._frame_bgr
        )
        extra = f" 等 {len(self._files)} 个文件" if len(self._files) > 1 else ""
        self.file_label.setText(f"{'🎬' if mtype == 'video' else '🖼️'} {Path(first).name}{extra} ({w}×{h})")
        self.canvas.set_images(self._preview_src, self._preview_src, reset_zoom=True)
        self._run_ai_preview()

    def _reload_video_frame(self) -> None:
        if self._media_type != "video" or not self._files:
            return
        try:
            self._frame_bgr, ts = extract_video_frame(self._files[0], self.frame_slider.value() / 100.0)
            self.frame_ts_lbl.setText(f"{ts:.1f}s")
            h, w = self._frame_bgr.shape[:2]
            scale = min(1.0, 960.0 / max(h, w))
            self._preview_src = (
                cv2.resize(self._frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else self._frame_bgr
            )
            self.canvas.set_images(self._preview_src, self._preview_src)
            self._run_ai_preview()
        except Exception:
            pass

    def _update_res_text(self) -> None:
        if self._frame_bgr is None:
            return
        h, w = self._frame_bgr.shape[:2]
        sc = float(self.scale_combo.currentData())
        self.res_banner.setText(f"输出分辨率：{w}×{h} → {int(round(w * sc))}×{int(round(h * sc))} ({sc:g}x AI 超分)")

    def build_params(self) -> EnhanceParams:
        return EnhanceParams(
            model_name=str(self.model_combo.currentData() or (DEFAULT_VIDEO_MODEL if self._media_type == "video" else DEFAULT_PHOTO_MODEL)),
            scale_factor=float(self.scale_combo.currentData()),
            ai_blend=float(self.blend_spin.value()),
            artifact_guard=float(self.guard_spin.value()),
            gpu_id=0,
            onnx_model_path=self.onnx_edit.text().strip(),
            output_format=str(self.fmt_combo.currentData() or ("png" if self._media_type == "image" else "mp4")),
            image_quality=int(self.quality_spin.value()) if self._media_type == "image" else 95,
            quality_crf=int(self.quality_spin.value()) if self._media_type == "video" else 18,
        )

    def _run_ai_preview(self) -> None:
        if self._preview_src is None:
            return
        self._preview_seq += 1
        seq = self._preview_seq
        self._retire_worker(self._worker)
        self.btn_ai_preview.setEnabled(False)
        p_pv = self.build_params()
        if p_pv.onnx_model_path:
            self.res_banner.setText(f"正在使用自定义 ONNX 模型 ({Path(p_pv.onnx_model_path).name}) 运行预览...")
        elif is_superres_model_available(p_pv.model_name, media_type=self._media_type):
            self.res_banner.setText(f"正在运行新一代 ONNX 模型 ({p_pv.model_name}) 实时预览...")
        else:
            self.res_banner.setText("未检测到本地 ONNX 模型，正在使用 Lanczos4 兜底预览...")
        p_pv.scale_factor = min(2.0, p_pv.scale_factor)
        self._worker = _AiPreviewWorker(seq, self._preview_src, p_pv, self._media_type)
        self._worker.done.connect(self._on_ai_preview_done)
        self._worker.failed.connect(self._on_ai_preview_fail)
        self._worker.start()

    def _on_ai_preview_done(self, seq: int, proc_bgr: np.ndarray, msg: str) -> None:
        if seq != self._preview_seq:
            return
        self.btn_ai_preview.setEnabled(True)
        self.canvas.set_processed_image(proc_bgr)
        if self._frame_bgr is not None:
            h, w = self._frame_bgr.shape[:2]
            sc = float(self.scale_combo.currentData())
            self.res_banner.setText(f"✅ {msg} · 成品将输出 {int(round(w * sc))}×{int(round(h * sc))} · 滚轮放大看真实 AI 细节")
        else:
            self.res_banner.setText(f"✅ {msg}")

    def _on_ai_preview_fail(self, seq: int, err: str) -> None:
        if seq != self._preview_seq:
            return
        self.btn_ai_preview.setEnabled(True)
        self.res_banner.setText(f"❌ AI 预览失败: {err}")

    def _accept(self, run_now: bool) -> None:
        if not self._files:
            QMessageBox.warning(self, "未选择文件", "请先选择或拖入需要增强的图片或视频。")
            return
        params = self.build_params()
        label = "AI 照片画质重塑" if self._media_type == "image" else "AI 视频高清增强"
        summary = f"{params.output_format.upper()} · {params.scale_factor:g}x · {params.model_name}"
        self.result_tasks = [(f, label, summary, params, f"_AI增强{params.scale_factor:g}x") for f in self._files]
        self.run_immediately = run_now
        self.accept()
