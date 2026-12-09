"""人物 / 物品智能跟随剪切工作台弹窗（支持视频云台级自动追踪裁切与图片主角构图裁切）。"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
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
    QVBoxLayout,
    QWidget,
)

from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media, imread_unicode, probe_media
from core.tracker_crop import (
    BBox,
    TrackCropParams,
    TrackTrajectoryReport,
    compute_crop_box_for_frame,
    compute_target_crop_dimensions,
    detect_subject_boxes,
    smooth_crop_trajectory,
    track_video_trajectory_with_status,
)
from .interactive_canvas import SubjectTrackCanvas, bgr_to_qpixmap
from .thread_guard import retire_qthread


class _TrackPreviewWorker(QThread):
    """后台快速试算整段视频追踪轨迹（含出画全画面重捕获统计），方便拖时间轴检查跟随效果。"""

    progress = Signal(int, str)
    finishedTrack = Signal(int, object, object, object, object)  # seq, raw_boxes, crop_boxes, (out_w, out_h), report
    failed = Signal(int, str)

    def __init__(self, seq: int, path: str, params: TrackCropParams) -> None:
        super().__init__()
        self._seq = seq
        self._path = path
        self._params = params
        self.cancel_event = threading.Event()

    def run(self) -> None:
        try:
            raw, lost_flags, report, (sw, sh, fps) = track_video_trajectory_with_status(
                self._path,
                self._params,
                progress_cb=lambda pct, msg: self.progress.emit(self._seq, f"{int(pct * 2)}% | {msg}"),
                cancel_event=self.cancel_event,
            )
            if self.cancel_event.is_set():
                return
            crops, out_sz = smooth_crop_trajectory(raw, sw, sh, self._params, fps=fps, lost_flags=lost_flags)
            if not self.cancel_event.is_set():
                self.finishedTrack.emit(self._seq, raw, crops, out_sz, report)
        except InterruptedError:
            return
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.failed.emit(self._seq, str(exc))


class TrackCropDialog(QDialog):
    """人物/物品跟随剪切工作台。"""

    def __init__(self, initial_files: Optional[List[str]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("跟随剪切")
        self.resize(1180, 760)

        self._file_path: str = ""
        self._media_type: str = "video"
        self._frame_bgr: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._total_frames: int = 1
        self._fps: float = 30.0
        self._cur_frame_idx: int = 0
        self._cur_time_sec: float = 0.0

        self._anchor_frame_idx: int = 0
        self._anchor_time_sec: Optional[float] = None
        self._anchor_bbox: Optional[BBox] = None
        self._keyframes: Dict[int, BBox] = {}
        self._keyframe_times: Dict[float, BBox] = {}
        self._tracked_raw: Optional[List[BBox]] = None
        self._tracked_crops: Optional[List[Tuple[int, int, int, int]]] = None
        self._worker: Optional[_TrackPreviewWorker] = None
        self._retired_workers: List[QThread] = []
        self._track_seq: int = 0

        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately = False

        self._build_ui()
        if initial_files:
            self._load_file(initial_files[0])

    def _retire_worker(self, worker: Optional[_TrackPreviewWorker]) -> None:
        retire_qthread(worker, wait_ms=30)

    def _cleanup_retired(self, worker: QThread) -> None:
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        worker.deleteLater()

    def _shutdown_workers(self) -> None:
        self._track_seq += 1
        workers: List[QThread] = []
        for w in (self._worker, *self._retired_workers):
            if w is not None and w not in workers:
                workers.append(w)
        self._worker = None
        self._retired_workers.clear()
        for w in workers:
            retire_qthread(w, wait_ms=50)

    def done(self, result: int) -> None:
        self._shutdown_workers()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        super().done(result)

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左侧：顶部栏 + 交互框选画布 + 时间轴
        left = QVBoxLayout()
        top = QHBoxLayout()
        self.file_label = QLabel("未选择文件（可直接拖入视频或图片到下方黑框）")
        self.file_label.setObjectName("HeaderInfo")

        btn_pick = QPushButton("选择视频/图片...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_file)

        btn_auto = QPushButton("自动识别人物")
        btn_auto.setObjectName("PrimaryBtn")
        btn_auto.clicked.connect(self._auto_detect_subject)

        top.addWidget(self.file_label, 1)
        top.addWidget(btn_pick)
        top.addWidget(btn_auto)
        left.addLayout(top)

        self.canvas = SubjectTrackCanvas()
        self.canvas.filesDropped.connect(lambda fs: self._load_file(fs[0]))
        self.canvas.bboxChanged.connect(self._on_bbox_drawn)
        left.addWidget(self.canvas, 1)

        # 视频时间轴与纠偏关键帧控制条
        self.timeline_widget = QWidget()
        tl = QHBoxLayout(self.timeline_widget)
        tl.setContentsMargins(0, 2, 0, 0)
        tl.addWidget(QLabel("时间轴:"))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self._on_slider_moved)
        self.frame_info_lbl = QLabel("0 / 0 帧")
        self.btn_add_kf = QPushButton("📌 记录当前帧为纠偏关键帧")
        self.btn_add_kf.setObjectName("SecondaryBtn")
        self.btn_add_kf.setToolTip("若视频中途被长时间遮挡或切换镜头，拖到该帧重新画绿框后点此记录纠偏")
        self.btn_add_kf.clicked.connect(self._add_keyframe)
        tl.addWidget(self.frame_slider, 1)
        tl.addWidget(self.frame_info_lbl)
        tl.addWidget(self.btn_add_kf)
        self.timeline_widget.setVisible(False)
        left.addWidget(self.timeline_widget)

        root.addLayout(left, 3)

        # 右侧：实时裁切预览 + 跟随参数 + 试算轨迹 + 按钮
        right = QVBoxLayout()
        right.setSpacing(10)

        pv_box = QGroupBox("实时裁切构图预览")
        pv_l = QVBoxLayout(pv_box)
        self.crop_preview = QLabel("在左侧画面拉框选中人物或物品，此处预览裁切效果")
        self.crop_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop_preview.setMinimumSize(300, 195)
        self.crop_preview.setStyleSheet("background: #1E242D; color: #94A3B8; border-radius: 6px;")
        self.out_size_lbl = QLabel("预计输出分辨率: --")
        self.out_size_lbl.setObjectName("MutedText")
        pv_l.addWidget(self.crop_preview)
        pv_l.addWidget(self.out_size_lbl)
        right.addWidget(pv_box)

        cfg_box = QGroupBox("跟随剪切与云台平滑参数")
        form = QFormLayout(cfg_box)
        form.setSpacing(8)

        self.aspect_combo = QComboBox()
        self.aspect_combo.addItem("9:16 竖屏（抖音 / 小红书 / 短视频）", "9:16")
        self.aspect_combo.addItem("3:4 竖版人像", "3:4")
        self.aspect_combo.addItem("1:1 方形特写", "1:1")
        self.aspect_combo.addItem("4:3 经典画幅", "4:3")
        self.aspect_combo.addItem("16:9 横屏跟拍特写", "16:9")
        self.aspect_combo.addItem("自由比例（按所拉绿框形状跟随）", "free")
        self.aspect_combo.currentIndexChanged.connect(self._refresh_crop_overlay)
        form.addRow("输出画幅比例:", self.aspect_combo)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(1.1, 6.0)
        self.scale_spin.setSingleStep(0.15)
        self.scale_spin.setValue(2.4)
        self.scale_spin.setSuffix(" 倍视野")
        self.scale_spin.valueChanged.connect(self._refresh_crop_overlay)
        form.addRow("构图视野留白:", self.scale_spin)

        self.bias_spin = QDoubleSpinBox()
        self.bias_spin.setRange(-0.20, 0.20)
        self.bias_spin.setSingleStep(0.02)
        self.bias_spin.setValue(-0.04)
        self.bias_spin.setToolTip("负值让人物头顶留白更舒适，0 为绝对居中")
        self.bias_spin.valueChanged.connect(self._refresh_crop_overlay)
        form.addRow("垂直构图微调:", self.bias_spin)

        self.smooth_combo = QComboBox()
        self.smooth_combo.addItem("电影柔和跟拍（死区防抖+亚像素极稳，推荐）", "cinematic")
        self.smooth_combo.addItem("标准云台（稳重丝滑，兼顾响应）", "balanced")
        self.smooth_combo.addItem("三脚架死区锁稳（小幅晃动镜头纹丝不动）", "tripod")
        self.smooth_combo.addItem("紧密跟随（适合快跑/球类高速运动）", "tight")
        form.addRow("云台平滑阻尼:", self.smooth_combo)

        self.chk_redetect = QCheckBox("出画/遮挡后停稳等待，重入镜头自动全画面重捕获")
        self.chk_redetect.setChecked(True)
        self.chk_redetect.setToolTip("目标暂时离开镜头范围时镜头优雅停稳不乱飘，再次进入画面任意位置自动重新锁定跟拍")
        form.addRow("", self.chk_redetect)

        self.chk_dyn_zoom = QCheckBox("开启缓慢动态跟焦（目标走远自动拉近）")
        self.chk_dyn_zoom.setChecked(False)
        form.addRow("", self.chk_dyn_zoom)

        self.fmt_combo = QComboBox()
        form.addRow("输出格式:", self.fmt_combo)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(16, 30)
        self.quality_spin.setValue(20)
        self.quality_spin.setSuffix(" CRF")
        form.addRow("输出质量:", self.quality_spin)

        right.addWidget(cfg_box)

        # 快速预览追踪轨迹按钮（视频模式可用）
        self.btn_test_track = QPushButton("试算跟随轨迹（拖时间轴检验）")
        self.btn_test_track.setObjectName("SecondaryBtn")
        self.btn_test_track.clicked.connect(self._run_track_preview)
        self.track_status_lbl = QLabel("框选目标后可直接执行，或先试算轨迹校验全程锁定效果。")
        self.track_status_lbl.setWordWrap(True)
        self.track_status_lbl.setObjectName("MutedText")
        right.addWidget(self.btn_test_track)
        right.addWidget(self.track_status_lbl)

        right.addStretch(1)

        btns = QHBoxLayout()
        b_cancel = QPushButton("取消")
        b_cancel.setObjectName("SecondaryBtn")
        b_cancel.clicked.connect(self.reject)
        b_queue = QPushButton("加入任务队列")
        b_queue.setObjectName("PrimaryBtn")
        b_queue.clicked.connect(lambda: self._accept(False))
        b_run = QPushButton("立即执行")
        b_run.setObjectName("SuccessBtn")
        b_run.clicked.connect(lambda: self._accept(True))
        btns.addWidget(b_cancel)
        btns.addWidget(b_queue)
        btns.addWidget(b_run)
        right.addLayout(btns)

        root.addLayout(right, 1)

    def _pick_file(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "选择要进行人物/物品跟随剪切的视频或图片",
            "",
            f"视频与图片 ({vid_pat} {img_pat});;视频 ({vid_pat});;图片 ({img_pat})",
        )
        if fpath:
            self._load_file(fpath)

    def _load_file(self, fpath: str) -> None:
        mtype = classify_media(fpath)
        if mtype not in ("image", "video"):
            QMessageBox.warning(self, "不支持的格式", f"无法识别媒体文件: {fpath}")
            return

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self._track_seq += 1
        self._retire_worker(self._worker)
        self._worker = None
        self.btn_test_track.setEnabled(True)

        self._file_path = fpath
        self._media_type = mtype
        self._keyframes.clear()
        self._keyframe_times.clear()
        self._tracked_raw = None
        self._tracked_crops = None
        self._cur_frame_idx = 0
        self._cur_time_sec = 0.0
        self._anchor_frame_idx = 0
        self._anchor_time_sec = 0.0 if mtype == "video" else None
        self._anchor_bbox = None

        try:
            if mtype == "image":
                self._frame_bgr = imread_unicode(fpath)
                self._total_frames = 1
                self.timeline_widget.setVisible(False)
                self.btn_test_track.setVisible(False)
                self.fmt_combo.clear()
                for f in ("jpg", "png", "webp"):
                    self.fmt_combo.addItem(f.upper(), f)
                self.quality_spin.setRange(50, 100)
                self.quality_spin.setValue(94)
                self.quality_spin.setSuffix(" %")
            else:
                info = probe_media(fpath)
                self._cap = cv2.VideoCapture(fpath)
                if not self._cap.isOpened():
                    raise ValueError("无法打开视频文件")
                self._total_frames = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or info.frame_count or 1))
                self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or info.fps or 25.0)
                ok, fr = self._cap.read()
                if not ok or fr is None:
                    raise ValueError("无法读取视频首帧")
                self._frame_bgr = fr
                self.timeline_widget.setVisible(True)
                self.btn_test_track.setVisible(True)
                self.frame_slider.blockSignals(True)
                self.frame_slider.setRange(0, max(0, self._total_frames - 1))
                self.frame_slider.setValue(0)
                self.frame_slider.blockSignals(False)
                self.frame_info_lbl.setText(f"0 / {self._total_frames - 1} 帧")
                self.fmt_combo.clear()
                for f in ("mp4", "mkv", "mov"):
                    self.fmt_combo.addItem(f"{f.upper()} (硬件加速 H.264)", f)
                self.quality_spin.setRange(16, 30)
                self.quality_spin.setValue(20)
                self.quality_spin.setSuffix(" CRF")
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", str(exc))
            return

        h, w = self._frame_bgr.shape[:2]
        self.file_label.setText(f"{'🎬' if mtype == 'video' else '🖼️'} {Path(fpath).name} ({w}×{h})")

        # 载入后默认尝试自动检测画面主角；若未检出人物则给一个柔和居中默认框供用户直接拉框
        subjects = detect_subject_boxes(self._frame_bgr)
        if subjects:
            init_box, tag = subjects[0]
            self.track_status_lbl.setText(f"✨ 已自动锁定画面主角：{tag}（也可以直接用鼠标重新拉框选任意物品）")
        else:
            bw, bh = w * 0.28, h * 0.45
            init_box = ((w - bw) * 0.5, (h - bh) * 0.5, bw, bh)
            self.track_status_lbl.setText("请在左侧画面上直接按住左键拉框，选中你要跟随的人物或物品。")

        self._anchor_frame_idx = 0
        self._anchor_bbox = tuple(float(v) for v in init_box)  # type: ignore[assignment]
        self.canvas.set_frame(self._frame_bgr, bbox=init_box)
        self._refresh_crop_overlay()

    def _on_slider_moved(self, frame_idx: int) -> None:
        if self._cap is None or self._media_type != "video":
            return
        self._cur_frame_idx = frame_idx
        self.frame_info_lbl.setText(f"{frame_idx} / {self._total_frames - 1} 帧")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, fr = self._cap.read()
        if not ok or fr is None:
            return
        pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if pos_ms > 0.0 or frame_idx == 0:
            self._cur_time_sec = max(0.0, pos_ms / 1000.0)
        else:
            self._cur_time_sec = float(frame_idx) / max(1.0, self._fps)
        self._frame_bgr = fr

        # 如果已经试算过追踪轨迹，拖时间轴时直接实时展示追踪绿框与平滑蓝裁切框！
        if self._tracked_raw is not None and self._tracked_crops is not None and frame_idx < len(self._tracked_raw):
            tb = self._tracked_raw[frame_idx]
            cb = self._tracked_crops[frame_idx]
            self.canvas.set_frame(fr, bbox=tb, crop_box=cb)
            self._render_crop_thumb(fr, cb)
        else:
            self.canvas.set_frame(fr)
            self._refresh_crop_overlay()

    def _auto_detect_subject(self) -> None:
        if self._frame_bgr is None:
            return
        subjects = detect_subject_boxes(self._frame_bgr)
        if not subjects:
            QMessageBox.information(self, "未识别到正面人物", "未检测到明确正面人脸/全身行人，请直接用鼠标在左侧画布上拉框选择任意人物或物品。")
            return
        box, tag = subjects[0]
        self._anchor_frame_idx = self._cur_frame_idx
        self._anchor_time_sec = self._cur_time_sec if self._media_type == "video" else None
        self._anchor_bbox = tuple(float(v) for v in box)  # type: ignore[assignment]
        self._tracked_raw = None
        self._tracked_crops = None
        self.canvas.set_boxes(box)
        self.track_status_lbl.setText(f"✨ {tag}（可拉框微调）")
        self._refresh_crop_overlay()

    def _on_bbox_drawn(self, bbox: BBox) -> None:
        # 用户每次手动画框时，更新权威锚帧/时间戳与锚框并作废旧试算轨迹，防止预览帧与导出起点错位
        self._anchor_frame_idx = self._cur_frame_idx
        self._anchor_time_sec = self._cur_time_sec if self._media_type == "video" else None
        self._anchor_bbox = tuple(float(v) for v in bbox)  # type: ignore[assignment]
        self._tracked_raw = None
        self._tracked_crops = None
        self._refresh_crop_overlay()

    def _add_keyframe(self) -> None:
        box = self.canvas.get_bbox()
        if box is None:
            return
        box_t = tuple(float(v) for v in box)
        self._keyframes[self._cur_frame_idx] = box_t  # type: ignore[assignment]
        if self._media_type == "video":
            self._keyframe_times[self._cur_time_sec] = box_t  # type: ignore[assignment]
        self._tracked_raw = None
        self._tracked_crops = None
        self.track_status_lbl.setText(f"📌 已记录第 {self._cur_frame_idx} 帧为纠偏关键帧（共 {len(self._keyframes)} 个关键帧），点击试算或立即执行生效。")

    def _refresh_crop_overlay(self) -> None:
        if self._frame_bgr is None:
            return
        box = self.canvas.get_bbox()
        if box is None:
            return
        h, w = self._frame_bgr.shape[:2]
        bx, by, bw, bh = box
        cw, ch = compute_target_crop_dimensions(
            w, h, bw, bh,
            aspect_mode=str(self.aspect_combo.currentData()),
            view_scale=float(self.scale_spin.value()),
            ensure_even=(self._media_type == "video"),
        )
        crop_box = compute_crop_box_for_frame(
            bx + bw * 0.5, by + bh * 0.5, cw, ch, w, h,
            vertical_bias=float(self.bias_spin.value()),
        )
        self.canvas.set_boxes(box, crop_box)
        self.out_size_lbl.setText(f"预计输出分辨率: {crop_box[2]} × {crop_box[3]} px")
        self._render_crop_thumb(self._frame_bgr, crop_box)

    def _render_crop_thumb(self, frame: np.ndarray, crop_box: Tuple[int, int, int, int]) -> None:
        x1, y1, cw, ch = crop_box
        patch = frame[y1 : y1 + ch, x1 : x1 + cw]
        if patch.size == 0:
            return
        pm = bgr_to_qpixmap(patch).scaled(
            self.crop_preview.width() - 8,
            self.crop_preview.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.crop_preview.setPixmap(pm)

    def _build_params(self) -> TrackCropParams:
        # 始终优先使用权威锚框 + 锚帧，杜绝试算后拖动时间轴把后续帧的追踪框误配给旧锚帧
        box = self._anchor_bbox if self._anchor_bbox is not None else self.canvas.get_bbox()
        assert box is not None
        return TrackCropParams(
            init_bbox=box,
            init_frame_idx=self._anchor_frame_idx,
            init_time_sec=self._anchor_time_sec if self._media_type == "video" else None,
            keyframes=dict(self._keyframes),
            keyframe_times=dict(self._keyframe_times) if self._media_type == "video" else {},
            aspect_mode=str(self.aspect_combo.currentData()),
            view_scale=float(self.scale_spin.value()),
            vertical_bias=float(self.bias_spin.value()),
            smooth_level=str(self.smooth_combo.currentData()),
            dynamic_zoom=self.chk_dyn_zoom.isChecked(),
            enable_redetect=self.chk_redetect.isChecked(),
            output_format=str(self.fmt_combo.currentData()),
            video_codec="h264",
            quality_crf=int(self.quality_spin.value()) if self._media_type == "video" else 20,
            image_quality=int(self.quality_spin.value()) if self._media_type == "image" else 94,
        )

    def _run_track_preview(self) -> None:
        if not self._file_path or self._media_type != "video":
            return
        if self._anchor_bbox is None and self.canvas.get_bbox() is None:
            return
        self._track_seq += 1
        seq = self._track_seq
        self._retire_worker(self._worker)
        self.btn_test_track.setEnabled(False)
        self.track_status_lbl.setText("⏳ 正在高速追踪整段视频轨迹...")
        self._worker = _TrackPreviewWorker(seq, self._file_path, self._build_params())
        self._worker.progress.connect(self._on_track_preview_progress)
        self._worker.finishedTrack.connect(self._on_track_preview_done)
        self._worker.failed.connect(self._on_track_preview_fail)
        self._worker.start()

    def _on_track_preview_progress(self, seq: int, msg: str) -> None:
        if seq != self._track_seq:
            return
        self.track_status_lbl.setText(f"⏳ {msg}")

    def _on_track_preview_done(self, seq: int, raw_boxes, crop_boxes, out_sz, report: TrackTrajectoryReport) -> None:
        if seq != self._track_seq:
            return
        self.btn_test_track.setEnabled(True)
        self._tracked_raw = raw_boxes
        self._tracked_crops = crop_boxes
        self.out_size_lbl.setText(f"预计输出分辨率: {out_sz[0]} × {out_sz[1]} px（共 {len(crop_boxes)} 帧）")
        extra = ""
        if report.lost_frames > 0:
            extra = f"（检测到 {report.lost_frames} 帧出画/遮挡，已自动重捕获 {report.reacquired_count} 次并平滑衔接）"
        self.track_status_lbl.setText(f"✅ 轨迹试算完成{extra}！拖下方时间轴即可实时检查云台跟随效果。")
        self._on_slider_moved(self._cur_frame_idx)

    def _on_track_preview_fail(self, seq: int, err: str) -> None:
        if seq != self._track_seq:
            return
        self.btn_test_track.setEnabled(True)
        self.track_status_lbl.setText(f"试算失败: {err}")

    def _accept(self, run_now: bool) -> None:
        if not self._file_path or (self._anchor_bbox is None and self.canvas.get_bbox() is None):
            QMessageBox.warning(self, "未完成选择", "请先选择视频或图片，并在画面中框选要跟随的目标。")
            return
        params = self._build_params()
        ratio_txt = self.aspect_combo.currentText().split("（")[0]
        smooth_txt = self.smooth_combo.currentText().split("（")[0]
        label = "🎯 视频跟随剪切" if self._media_type == "video" else "🎯 图片主角裁切"
        summary = f"{params.output_format.upper()} · {ratio_txt} · {smooth_txt}" if self._media_type == "video" else f"{params.output_format.upper()} · {ratio_txt}"
        self.result_tasks = [(self._file_path, label, summary, params, "_跟随剪切")]
        self.run_immediately = run_now
        self.accept()
