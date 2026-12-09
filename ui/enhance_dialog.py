"""真正的 GPU AI 神经网络画质与分辨率增强工作台（Real-ESRGAN Vulkan GPU + 实时 10x 对比）。"""

from __future__ import annotations

from pathlib import Path
import threading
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
    EnhanceParams,
    enhance_frame_with_engine,
    is_realesrgan_available,
)
from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media, extract_video_frame, imread_unicode
from .interactive_canvas import CompareCanvas


class _AiPreviewWorker(QThread):
    """后台运行与导出完全一致的超分引擎（自定义 ONNX / Real-ESRGAN Vulkan / Lanczos4）生成预览图。"""

    done = Signal(int, object, str)  # seq, proc_bgr, info_text
    failed = Signal(int, str)

    def __init__(self, seq: int, src_bgr: np.ndarray, params: EnhanceParams) -> None:
        super().__init__()
        self._seq = seq
        self._src = src_bgr.copy()
        self._params = params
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
    """GPU AI 神经网络画质增强与超分辨率工作台。"""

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
                w.wait(5000)
        self._retired_workers.clear()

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
        self.file_label = QLabel("未选择文件（可直接将图片或视频拖入下方黑框）")
        self.file_label.setObjectName("HeaderInfo")
        btn_pick = QPushButton("选择图片/视频...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_files)

        self.btn_ai_preview = QPushButton("⚡ 运行真实 AI 对比预览")
        self.btn_ai_preview.setObjectName("PrimaryBtn")
        self.btn_ai_preview.clicked.connect(self._run_ai_preview)

        top.addWidget(self.file_label, 1)
        top.addWidget(btn_pick)
        top.addWidget(self.btn_ai_preview)
        left.addLayout(top)

        self.canvas = CompareCanvas()
        self.canvas.set_labels("增强前 · 原画", "增强后 · AI 重建")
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
        self.res_banner = QLabel("加载后自动用 RTX GPU 跑真 AI 模型对比 · 滚轮放大至 1000% 细看纹理与文字")
        self.res_banner.setObjectName("HeaderInfo")
        btn_rst = QPushButton("复位缩放 (100%)")
        btn_rst.setObjectName("SecondaryBtn")
        btn_rst.clicked.connect(self.canvas.reset_view)
        bar_bot.addWidget(self.res_banner, 1)
        bar_bot.addWidget(btn_rst)
        left.addLayout(bar_bot)
        root.addLayout(left, 3)

        # 右侧：AI 引擎状态 + 模型与倍率配置
        right = QVBoxLayout()
        right.setSpacing(10)

        badge = QFrame()
        badge.setObjectName("DiagCard")
        bl = QVBoxLayout(badge)
        bl.setContentsMargins(12, 10, 12, 10)
        if is_realesrgan_available():
            st_title = QLabel("⚡ GPU AI 神经网络引擎已就绪")
            st_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #10B981;")
            st_desc = QLabel(
                "引擎：Real-ESRGAN NCNN Vulkan（RTX 独显 FP16 加速）\n"
                "真正基于深度神经网络重建纹理、毛发与文字，不靠传统降噪涂抹或硬锐化，低对比度细节完整保留！"
            )
        else:
            st_title = QLabel("⚠️ 未检测到本地 Real-ESRGAN 引擎")
            st_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #EF4444;")
            st_desc = QLabel("请将 realesrgan-ncnn-vulkan.exe 与 models 置于 engines/realesrgan/ 目录，或导入本地 .onnx 模型。")
        st_desc.setWordWrap(True)
        st_desc.setObjectName("DiagBanner")
        bl.addWidget(st_title)
        bl.addWidget(st_desc)
        right.addWidget(badge)

        ai_box = QGroupBox("AI 超分神经网络配置")
        form = QFormLayout(ai_box)
        form.setSpacing(9)

        self.model_combo = QComboBox()
        for mkey, meta in AI_MODELS.items():
            self.model_combo.addItem(str(meta["label"]), mkey)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("AI 模型:", self.model_combo)

        self.model_desc_lbl = QLabel(str(AI_MODELS["realesrgan-x4plus"]["desc"]))
        self.model_desc_lbl.setWordWrap(True)
        self.model_desc_lbl.setStyleSheet("font-size: 11px; color: #64748B;")
        form.addRow("", self.model_desc_lbl)

        self.scale_combo = QComboBox()
        self.scale_combo.addItem("1.0x 原分辨率 AI 超采样修复（不改尺寸，画质重塑）", 1.0)
        self.scale_combo.addItem("2.0x 双倍分辨率（如 720p→1440p / 1080p→4K）", 2.0)
        self.scale_combo.addItem("3.0x 三倍超清放大", 3.0)
        self.scale_combo.addItem("4.0x 四倍极限超清放大", 4.0)
        self.scale_combo.setCurrentIndex(1)
        self.scale_combo.currentIndexChanged.connect(self._update_res_text)
        form.addRow("目标分辨率倍率:", self.scale_combo)

        self.blend_spin = QDoubleSpinBox()
        self.blend_spin.setRange(0.30, 1.00)
        self.blend_spin.setSingleStep(0.05)
        self.blend_spin.setValue(1.00)
        self.blend_spin.setToolTip("1.0 为纯 AI 重建；调至 0.75~0.90 可混入部分原始胶片质感")
        form.addRow("AI 重建融合强度:", self.blend_spin)

        right.addWidget(ai_box)

        # 进阶自定义 ONNX 模型
        onnx_box = QGroupBox("进阶可选：自定义本地 .onnx 超分模型")
        ol = QHBoxLayout(onnx_box)
        self.onnx_edit = QLineEdit()
        self.onnx_edit.setPlaceholderText("留空默认使用上方内置 Real-ESRGAN Vulkan GPU")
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
                # 视频默认推荐极速视频 AI 模型
                idx = self.model_combo.findData("realesr-animevideov3")
                if idx >= 0:
                    self.model_combo.blockSignals(True)
                    self.model_combo.setCurrentIndex(idx)
                    self.model_desc_lbl.setText(str(AI_MODELS["realesr-animevideov3"]["desc"]))
                    self.model_combo.blockSignals(False)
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
        # 预览帧控制在长边 <= 960px 以保证 GPU 1~2 秒快速出真实 AI 对比图
        scale = min(1.0, 960.0 / max(h, w))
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
            model_name=str(self.model_combo.currentData()),
            scale_factor=float(self.scale_combo.currentData()),
            ai_blend=float(self.blend_spin.value()),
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
        elif is_realesrgan_available():
            self.res_banner.setText("正在运行 Real-ESRGAN Vulkan GPU 神经网络预览...")
        else:
            self.res_banner.setText("未检测到本地 Real-ESRGAN 引擎，正在使用 Lanczos4 兜底预览...")
        # 预览最高以 2x 返回给画布对比，速度飞快且细节全真
        p_pv.scale_factor = min(2.0, p_pv.scale_factor)
        self._worker = _AiPreviewWorker(seq, self._preview_src, p_pv)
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
        label = "✨ AI 图片超分" if self._media_type == "image" else "✨ AI 视频超分"
        summary = f"{params.output_format.upper()} · {params.scale_factor:g}x · {params.model_name}"
        self.result_tasks = [(f, label, summary, params, f"_AI超分{params.scale_factor:g}x") for f in self._files]
        self.run_immediately = run_now
        self.accept()
