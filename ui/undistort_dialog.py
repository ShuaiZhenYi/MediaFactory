"""新一代 AI 视觉标定 + Lensfun 实测镜头库 + 真实 FOV 移轴扶正与广角护脸去畸变工作台。"""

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
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.image_ops import ImageProcessOptions
from core.lensfun_db import LensfunLensEntry, LensfunProfile, get_lensfun_db
from core.media_info import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    classify_media,
    extract_video_frame,
    imread_unicode,
)
from core.undistort import (
    LENS_PRESETS,
    DistortionDiagnosis,
    UndistortParams,
    UprightDiagnosis,
    auto_estimate_distortion,
    auto_estimate_upright,
    detect_edge_face_boxes,
    solve_distortion_from_selected_curves,
    solve_distortion_from_user_lines,
    undistort_image,
)
from core.video_ops import VideoProcessOptions
from .crop_origin_widget import CropOriginWidget
from .interactive_canvas import CompareCanvas
from .thread_guard import retire_qthread


class _DiagnosisWorker(QThread):
    finishedDiag = Signal(int, object)
    failedDiag = Signal(int, str)

    def __init__(
        self,
        seq: int,
        img_bgr: np.ndarray,
        file_path: Optional[str],
        cropped_mode: bool,
        init_cx: float,
        init_cy: float,
        focal_scale: float,
    ) -> None:
        super().__init__()
        self._seq = seq
        self._img = img_bgr.copy()
        self._path = file_path
        self._cropped = cropped_mode
        self._cx = init_cx
        self._cy = init_cy
        self._fscale = focal_scale

    def run(self) -> None:
        try:
            diag = auto_estimate_distortion(
                self._img,
                file_path=self._path,
                cropped_mode=self._cropped,
                init_cx=self._cx,
                init_cy=self._cy,
                focal_scale=self._fscale,
                use_ai=True,
            )
            if not self.isInterruptionRequested():
                self.finishedDiag.emit(self._seq, diag)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failedDiag.emit(self._seq, str(exc))


class _UprightWorker(QThread):
    finishedUp = Signal(int, object)
    failedUp = Signal(int, str)

    def __init__(self, seq: int, img_bgr: np.ndarray, cur_params: UndistortParams) -> None:
        super().__init__()
        self._seq = seq
        self._img = img_bgr.copy()
        self._params = cur_params

    def run(self) -> None:
        try:
            up = auto_estimate_upright(self._img, self._params, use_ai=True)
            if not self.isInterruptionRequested():
                self.finishedUp.emit(self._seq, up)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failedUp.emit(self._seq, str(exc))


class UndistortDialog(QDialog):
    """AI + 物理实测全能光学去畸变工作台。"""

    def __init__(self, initial_files: Optional[List[str]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("镜头去畸变")
        self.resize(1280, 820)

        self._files: List[str] = []
        self._media_type: str = "image"
        self._frame_bgr: Optional[np.ndarray] = None
        self._preview_src: Optional[np.ndarray] = None
        self._cached_face_boxes: Tuple[Tuple[float, float, float, float], ...] = ()
        self._worker: Optional[_DiagnosisWorker] = None
        self._up_worker: Optional[_UprightWorker] = None
        self._retired_workers: List[QThread] = []
        self._diag_seq: int = 0
        self._up_seq: int = 0
        self._updating_controls = False

        # 光心、真实焦距与当前激活的 Lensfun 实测配置
        self._cx_norm: float = 0.5
        self._cy_norm: float = 0.5
        self._focal_scale: float = 1.0
        self._crop_focal_scale: float = 1.0
        self._active_lensfun: Optional[LensfunProfile] = None
        self._lf_search_results: List[LensfunLensEntry] = []
        self._diag_curves_orig: List[np.ndarray] = []
        self._diag_curve_inlier_orig: List[bool] = []
        self._diag_curve_active: List[bool] = []

        self.result_tasks: List[Tuple[str, str, str, object, str]] = []
        self.run_immediately: bool = False

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(45)
        self._debounce.timeout.connect(self._refresh_preview)

        self._build_ui()
        self._refresh_lensfun_list("")
        if initial_files:
            self._load_files(initial_files)

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左侧：顶部操作栏 + 10x 滚轮前后对比画布 + 控制条
        left_col = QVBoxLayout()
        top_bar = QHBoxLayout()
        self.file_label = QLabel("未选择文件（拖入图片或视频开始）")
        self.file_label.setObjectName("HeaderInfo")

        btn_pick = QPushButton("选择文件...")
        btn_pick.setObjectName("SecondaryBtn")
        btn_pick.clicked.connect(self._pick_files)

        self.btn_diag = QPushButton("自动标定")
        self.btn_diag.setObjectName("SuccessBtn")
        self.btn_diag.setToolTip("GeoCalib AI + Lensfun 实测库联合分析焦距、倾角与畸变")
        self.btn_diag.clicked.connect(self._start_auto_diagnosis)

        self.btn_upright = QPushButton("移轴扶正")
        self.btn_upright.setObjectName("SecondaryBtn")
        self.btn_upright.setToolTip("仅调用重力场与建筑竖线扶正俯仰和水平倾角")
        self.btn_upright.clicked.connect(self._start_auto_upright)

        top_bar.addWidget(self.file_label, 1)
        top_bar.addWidget(btn_pick)
        top_bar.addWidget(self.btn_diag)
        top_bar.addWidget(self.btn_upright)
        left_col.addLayout(top_bar)

        self.canvas = CompareCanvas()
        self.canvas.filesDropped.connect(self._load_files)
        self.canvas.opticalCenterChanged.connect(self._on_canvas_optical_center)
        self.canvas.userLinesChanged.connect(self._on_user_lines_changed)
        self.canvas.curveToggled.connect(self._on_detected_curve_toggled)
        left_col.addWidget(self.canvas, 1)

        overlay_bar = QHBoxLayout()
        self.chk_curves = QCheckBox("显示 AI 优选参考线")
        self.chk_curves.setChecked(True)
        self.chk_curves.toggled.connect(self._update_overlays)
        self.chk_grid = QCheckBox("显示直线校验网格")
        self.chk_grid.setChecked(True)
        self.chk_grid.toggled.connect(self._update_overlays)

        self.btn_line_cal = QPushButton("画线标定 (3点)")
        self.btn_line_cal.setObjectName("SecondaryBtn")
        self.btn_line_cal.setCheckable(True)
        self.btn_line_cal.setToolTip("沿画面中实际应笔直的弯曲边依次点 3 点，亚像素级求解拉直")
        self.btn_line_cal.toggled.connect(self._on_line_cal_toggled)

        self.btn_undo_line = QPushButton("撤销")
        self.btn_undo_line.setObjectName("SecondaryBtn")
        self.btn_undo_line.setVisible(False)
        self.btn_undo_line.clicked.connect(self.canvas.undo_user_line)

        self.btn_clear_line = QPushButton("清空标定线")
        self.btn_clear_line.setObjectName("SecondaryBtn")
        self.btn_clear_line.setVisible(False)
        self.btn_clear_line.clicked.connect(self.canvas.clear_user_lines)

        self.btn_zero_k = QPushButton("仅直线扶正 (k1=0)")
        self.btn_zero_k.setObjectName("SecondaryBtn")
        self.btn_zero_k.setToolTip("清零径向弯线畸变 (k1/k2/k3)，仅保留不弯直线的 3D 移轴扶正")
        self.btn_zero_k.clicked.connect(self._force_zero_bend)

        self.btn_reset_curves = QPushButton("恢复共识线")
        self.btn_reset_curves.setObjectName("SecondaryBtn")
        self.btn_reset_curves.setVisible(False)
        self.btn_reset_curves.setToolTip("恢复自动 RANSAC 共识参考线勾选状态并重算")
        self.btn_reset_curves.clicked.connect(self._reset_consensus_curves)

        btn_reset_zoom = QPushButton("复位缩放")
        btn_reset_zoom.setObjectName("SecondaryBtn")
        btn_reset_zoom.clicked.connect(self.canvas.reset_view)

        overlay_bar.addWidget(self.chk_curves)
        overlay_bar.addWidget(self.chk_grid)
        overlay_bar.addWidget(self.btn_line_cal)
        overlay_bar.addWidget(self.btn_undo_line)
        overlay_bar.addWidget(self.btn_clear_line)
        overlay_bar.addWidget(self.btn_zero_k)
        overlay_bar.addWidget(self.btn_reset_curves)
        overlay_bar.addStretch(1)
        overlay_bar.addWidget(btn_reset_zoom)
        left_col.addLayout(overlay_bar)

        self.video_bar = QWidget()
        vb_lay = QHBoxLayout(self.video_bar)
        vb_lay.setContentsMargins(0, 2, 0, 0)
        vb_lay.addWidget(QLabel("视频抽帧位置:"))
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

        # 右侧可滚动专业光学控制栏
        right_outer = QVBoxLayout()
        scroll = QScrollArea()
        scroll.setObjectName("RightScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_body = QWidget()
        scroll_body.setObjectName("RightScrollInner")
        right_col = QVBoxLayout(scroll_body)
        right_col.setContentsMargins(0, 0, 4, 0)
        right_col.setSpacing(9)

        # 1. AI + Lensfun 联合诊断报告卡片
        diag_card = QFrame()
        diag_card.setObjectName("DiagCard")
        dc_lay = QVBoxLayout(diag_card)
        dc_lay.setContentsMargins(12, 9, 12, 9)
        dc_lay.setSpacing(4)

        title = QLabel("光学标定诊断")
        title.setObjectName("DiagTitle")
        dc_lay.addWidget(title)

        self.diag_type_lbl = QLabel("等待加载文件...")
        self.diag_type_lbl.setObjectName("DiagStatus")
        self.diag_type_lbl.setWordWrap(True)
        dc_lay.addWidget(self.diag_type_lbl)

        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信度:"))
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        conf_row.addWidget(self.conf_bar, 1)
        dc_lay.addLayout(conf_row)

        self.diag_fov_lbl = QLabel("实测焦距 / 视角: --")
        self.diag_fov_lbl.setObjectName("MutedText")
        self.diag_fov_lbl.setWordWrap(True)
        dc_lay.addWidget(self.diag_fov_lbl)

        self.diag_exif_lbl = QLabel("相机/镜头: --")
        self.diag_exif_lbl.setObjectName("MutedText")
        self.diag_exif_lbl.setWordWrap(True)
        dc_lay.addWidget(self.diag_exif_lbl)

        self.diag_reason_lbl = QLabel("加载图片/视频后，GeoCalib AI 自动测算真实焦距、3D 倾角与畸变，并同步匹配 Lensfun 1100+ 实测镜头库。")
        self.diag_reason_lbl.setObjectName("DiagBanner")
        self.diag_reason_lbl.setWordWrap(True)
        self.diag_reason_lbl.setMinimumHeight(38)
        dc_lay.addWidget(self.diag_reason_lbl)

        self.chk_auto_full = QCheckBox("AI 诊断后自动叠加 3D 仰俯梯形扶正（纯建筑仰拍专用，带人像建议关闭）")
        self.chk_auto_full.setChecked(False)
        dc_lay.addWidget(self.chk_auto_full)
        right_col.addWidget(diag_card)

        # 2. Lensfun 实测镜头数据库 + 全阶去弯 (k1/k2/k3)
        ctrl_box = QGroupBox("镜头曲线与实测库")
        form = QFormLayout(ctrl_box)
        form.setSpacing(6)

        lf_search_row = QHBoxLayout()
        self.lf_search_edit = QLineEdit()
        self.lf_search_edit.setPlaceholderText("搜索镜头（GoPro / DJI / Sony / Canon）")
        self.lf_search_edit.textChanged.connect(self._refresh_lensfun_list)
        lf_search_row.addWidget(self.lf_search_edit, 1)
        form.addRow("实测镜头库:", lf_search_row)

        lf_pick_row = QHBoxLayout()
        self.lf_combo = QComboBox()
        self.lf_combo.setMinimumWidth(140)
        self.lf_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.lf_combo.setMinimumContentsLength(14)
        btn_lf_apply = QPushButton("套用")
        btn_lf_apply.setObjectName("PrimaryBtn")
        btn_lf_apply.clicked.connect(self._apply_selected_lensfun)
        btn_lf_clear = QPushButton("清除")
        btn_lf_clear.setObjectName("SecondaryBtn")
        btn_lf_clear.clicked.connect(self._clear_lensfun)
        lf_pick_row.addWidget(self.lf_combo, 1)
        lf_pick_row.addWidget(btn_lf_apply)
        lf_pick_row.addWidget(btn_lf_clear)
        form.addRow("匹配型号:", lf_pick_row)

        self.lf_active_lbl = QLabel("当前模式：自由全阶多项式 (k1/k2/k3)")
        self.lf_active_lbl.setObjectName("MutedText")
        self.lf_active_lbl.setWordWrap(True)
        form.addRow("", self.lf_active_lbl)

        self.preset_combo = QComboBox()
        self.preset_combo.addItem("自动推荐参数", "auto")
        for pname in LENS_PRESETS:
            self.preset_combo.addItem(pname, pname)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("快速预设:", self.preset_combo)

        self.k1_slider, self.k1_spin = self._make_slider_spin(-700, 400, -0.70, 0.40, 0.01, 3, 1000.0)
        form.addRow("主畸变 k1:", self._pack_row(self.k1_slider, self.k1_spin))

        self.k2_slider, self.k2_spin = self._make_slider_spin(-200, 400, -0.20, 0.40, 0.01, 3, 1000.0)
        form.addRow("边缘补偿 k2:", self._pack_row(self.k2_slider, self.k2_spin))

        self.k3_slider, self.k3_spin = self._make_slider_spin(-150, 150, -0.15, 0.15, 0.005, 3, 1000.0)
        form.addRow("四角胡须 k3:", self._pack_row(self.k3_slider, self.k3_spin))

        self.chk_autocrop = QCheckBox("自动裁切边缘黑边（默认保留黑边以便观察真实变形程度）")
        self.chk_autocrop.setChecked(False)
        self.chk_autocrop.toggled.connect(lambda _: self._debounce.start())
        form.addRow("", self.chk_autocrop)

        self.chk_batch_auto = QCheckBox("批量处理时，每个文件独立运行 AI 全维检测")
        self.chk_batch_auto.setChecked(False)
        self.chk_batch_auto.setVisible(False)
        form.addRow("", self.chk_batch_auto)
        right_col.addWidget(ctrl_box)

        # 3. 真实 FOV 移轴扶正 + DxO 广角体积修复 / 人像共形护脸
        up_box = QGroupBox("移轴扶正与广角比例")
        uf = QFormLayout(up_box)
        uf.setSpacing(6)

        self.eq35_slider, self.eq35_spin = self._make_slider_spin(100, 1000, 10.0, 100.0, 1.0, 1, 10.0, " mm")
        self.eq35_spin.setToolTip("等效 35mm 焦距（自动标定，如 0.6x 超广角约 15~18mm）")
        self._updating_controls = True
        self._set_pair(self.eq35_slider, self.eq35_spin, 36.0, 10.0)
        self._updating_controls = False
        uf.addRow("等效焦距 FOV:", self._pack_row(self.eq35_slider, self.eq35_spin))

        self.pitch_slider, self.pitch_spin = self._make_slider_spin(-250, 250, -25.0, 25.0, 0.5, 1, 10.0, "°")
        uf.addRow("俯仰梯形 Pitch:", self._pack_row(self.pitch_slider, self.pitch_spin))

        self.yaw_slider, self.yaw_spin = self._make_slider_spin(-250, 250, -25.0, 25.0, 0.5, 1, 10.0, "°")
        uf.addRow("左右斜拍 Yaw:", self._pack_row(self.yaw_slider, self.yaw_spin))

        self.roll_slider, self.roll_spin = self._make_slider_spin(-150, 150, -15.0, 15.0, 0.2, 1, 10.0, "°")
        uf.addRow("地平线 Roll:", self._pack_row(self.roll_slider, self.roll_spin))

        self.vol_mode_combo = QComboBox()
        self.vol_mode_combo.addItem("绝对保直线（纯光学去畸变，不改边缘比例）", "rectilinear")
        self.vol_mode_combo.addItem("球极保角（广角合影/边缘人防拉肥拉歪，推荐）", "stereographic")
        self.vol_mode_combo.addItem("局部共形护脸（背景直线不弯，仅修复边缘人头肩拉伸）", "portrait_mesh")
        self.vol_mode_combo.addItem("Panini 广角体积压缩（保竖线笔直，微弯横线）", "dxo_adaptive")
        self.vol_mode_combo.currentIndexChanged.connect(self._on_vol_mode_changed)
        uf.addRow("边缘防拉肥模式:", self.vol_mode_combo)

        self.vol_slider, self.vol_spin = self._make_slider_spin(0, 90, 0.0, 0.90, 0.05, 2, 100.0)
        self.vol_spin.setToolTip("边缘体积修复强度")
        uf.addRow("防拉肥强度:", self._pack_row(self.vol_slider, self.vol_spin))

        up_btns = QHBoxLayout()
        btn_up_auto = QPushButton("自动扶正")
        btn_up_auto.setObjectName("SecondaryBtn")
        btn_up_auto.clicked.connect(self._start_auto_upright)
        btn_up_rst = QPushButton("重置角度与防拉肥")
        btn_up_rst.setObjectName("SecondaryBtn")
        btn_up_rst.clicked.connect(self._reset_upright_and_volume)
        up_btns.addWidget(btn_up_auto)
        up_btns.addWidget(btn_up_rst)
        uf.addRow("", up_btns)
        right_col.addWidget(up_box)

        # 4. 不完整裁剪画幅可视化定位器（原 1080×720 裁成 720×720）
        crop_box = QGroupBox("已裁剪画幅光心还原")
        cb_lay = QVBoxLayout(crop_box)
        cb_lay.setSpacing(6)

        self.chk_cropped_mode = QCheckBox("该素材已被提前裁剪（例：原 1080×720 被裁成了 720×720）")
        self.chk_cropped_mode.setChecked(False)
        self.chk_cropped_mode.toggled.connect(self._on_cropped_mode_toggled)
        cb_lay.addWidget(self.chk_cropped_mode)

        self.cropped_panel = QWidget()
        cp_lay = QVBoxLayout(self.cropped_panel)
        cp_lay.setContentsMargins(0, 4, 0, 0)
        cp_lay.setSpacing(6)

        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("裁剪前原尺寸:"))
        self.orig_w_spin = QSpinBox()
        self.orig_w_spin.setRange(64, 16384)
        self.orig_w_spin.setValue(1280)
        self.orig_w_spin.valueChanged.connect(self._on_orig_size_changed)
        self.orig_h_spin = QSpinBox()
        self.orig_h_spin.setRange(64, 16384)
        self.orig_h_spin.setValue(720)
        self.orig_h_spin.valueChanged.connect(self._on_orig_size_changed)
        sz_row.addWidget(self.orig_w_spin, 1)
        sz_row.addWidget(QLabel("×"))
        sz_row.addWidget(self.orig_h_spin, 1)
        cp_lay.addLayout(sz_row)

        quick_r = QHBoxLayout()
        for txt, ratio in (("原 16:9 横屏", 16.0 / 9.0), ("原 4:3", 4.0 / 3.0), ("原 9:16 竖屏", 9.0 / 16.0)):
            b = QPushButton(txt)
            b.setObjectName("SecondaryBtn")
            b.setStyleSheet("padding: 3px 6px; font-size: 11px;")
            b.clicked.connect(lambda _=False, r=ratio: self._apply_orig_ratio(r))
            quick_r.addWidget(b)
        cp_lay.addLayout(quick_r)

        self.crop_origin_widget = CropOriginWidget()
        self.crop_origin_widget.placementChanged.connect(self._on_crop_widget_moved)
        cp_lay.addWidget(self.crop_origin_widget)

        self.optical_info_lbl = QLabel("当前还原原镜头中心: cx=0.50, cy=0.50, 等效倍率=1.00x")
        self.optical_info_lbl.setObjectName("MutedText")
        cp_lay.addWidget(self.optical_info_lbl)

        btn_joint = QPushButton("🧠 自动推算该裁剪画幅的畸变与原光心")
        btn_joint.setObjectName("PrimaryBtn")
        btn_joint.clicked.connect(self._start_auto_diagnosis)
        cp_lay.addWidget(btn_joint)

        self.cropped_panel.setVisible(False)
        cb_lay.addWidget(self.cropped_panel)
        right_col.addWidget(crop_box)

        # 5. 输出设置
        out_box = QGroupBox("输出设置")
        out_form = QFormLayout(out_box)
        self.fmt_combo = QComboBox()
        out_form.addRow("输出格式:", self.fmt_combo)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(94)
        self.quality_spin.setSuffix(" %")
        out_form.addRow("画质/编码质量:", self.quality_spin)
        right_col.addWidget(out_box)
        right_col.addStretch(1)

        scroll.setWidget(scroll_body)
        right_outer.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("取消")
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.clicked.connect(self.reject)

        btn_queue = QPushButton("加入任务队列")
        btn_queue.setObjectName("PrimaryBtn")
        btn_queue.clicked.connect(lambda: self._accept_task(run_now=False))

        btn_run = QPushButton("立即执行")
        btn_run.setObjectName("SuccessBtn")
        btn_run.clicked.connect(lambda: self._accept_task(run_now=True))

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_queue)
        btn_row.addWidget(btn_run)
        right_outer.addLayout(btn_row)

        root.addLayout(right_outer, 2)

    # ---------- 滑块与数值框联动工厂 ----------

    def _make_slider_spin(
        self, s_min: int, s_max: int, d_min: float, d_max: float,
        step: float, decimals: int, mult: float, suffix: str = "",
    ) -> Tuple[QSlider, QDoubleSpinBox]:
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(s_min, s_max)
        sl.setValue(0)
        sp = QDoubleSpinBox()
        sp.setRange(d_min, d_max)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        if suffix:
            sp.setSuffix(suffix)

        def _from_sl(v: int) -> None:
            if self._updating_controls:
                return
            self._updating_controls = True
            sp.setValue(v / mult)
            self._updating_controls = False
            self._on_manual_slider_moved(sp)
            self._debounce.start()

        def _from_sp(v: float) -> None:
            if self._updating_controls:
                return
            self._updating_controls = True
            sl.setValue(int(round(v * mult)))
            self._updating_controls = False
            self._on_manual_slider_moved(sp)
            self._debounce.start()

        sl.valueChanged.connect(_from_sl)
        sp.valueChanged.connect(_from_sp)
        return sl, sp

    def _on_vol_mode_changed(self) -> None:
        if self._updating_controls:
            return
        mode = str(self.vol_mode_combo.currentData() or "rectilinear")
        if mode == "rectilinear" and self.vol_spin.value() > 0.0:
            self._updating_controls = True
            self._set_pair(self.vol_slider, self.vol_spin, 0.0, 100.0)
            self._updating_controls = False
        elif mode != "rectilinear" and self.vol_spin.value() < 0.01:
            default_strength = 0.65 if mode == "stereographic" else (0.55 if mode == "portrait_mesh" else 0.45)
            self._updating_controls = True
            self._set_pair(self.vol_slider, self.vol_spin, default_strength, 100.0)
            self._updating_controls = False
        self._debounce.start()

    def _on_manual_slider_moved(self, sp: QDoubleSpinBox) -> None:
        # 若用户手动拖动 k1/k2/k3，自动退出 Lensfun 锁定状态以免冲突
        if sp in (self.k1_spin, self.k2_spin, self.k3_spin) and self._active_lensfun is not None:
            self._active_lensfun = None
            self.lf_active_lbl.setText("当前模式：自由全阶多项式 (k1/k2/k3)")
        if sp is self.eq35_spin:
            self._focal_scale = max(0.28, min(3.5, float(sp.value()) / 36.0))
        if sp is self.vol_spin and sp.value() > 0.01 and str(self.vol_mode_combo.currentData()) == "rectilinear":
            target = "stereographic"
            idx = self.vol_mode_combo.findData(target)
            if idx >= 0:
                self._updating_controls = True
                self.vol_mode_combo.setCurrentIndex(idx)
                self._updating_controls = False

    @staticmethod
    def _pack_row(sl: QSlider, sp: QDoubleSpinBox) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(sl, 1)
        row.addWidget(sp)
        return row

    def _set_pair(self, sl: QSlider, sp: QDoubleSpinBox, val: float, mult: float) -> None:
        sp.setValue(val)
        sl.setValue(int(round(val * mult)))

    # ---------- Lensfun 实测镜头库搜索与套用 ----------

    def _refresh_lensfun_list(self, query: str) -> None:
        db = get_lensfun_db()
        self._lf_search_results = db.search(query, limit=30)
        self.lf_combo.blockSignals(True)
        self.lf_combo.clear()
        for entry in self._lf_search_results:
            fmin, fmax = entry.focal_range
            fstr = f"{fmin:.0f}mm" if abs(fmax - fmin) < 0.5 else f"{fmin:.0f}-{fmax:.0f}mm"
            self.lf_combo.addItem(f"{entry.display_name} ({fstr})")
        self.lf_combo.blockSignals(False)

    def _apply_selected_lensfun(self) -> None:
        idx = self.lf_combo.currentIndex()
        if idx < 0 or idx >= len(self._lf_search_results):
            return
        entry = self._lf_search_results[idx]
        db = get_lensfun_db()
        prof = db.interpolate_profile(entry)
        self._activate_lensfun_profile(prof)
        self._refresh_preview()

    def _activate_lensfun_profile(self, prof: LensfunProfile) -> None:
        self._active_lensfun = prof
        self._focal_scale = prof.estimated_focal_scale
        self._updating_controls = True
        self._set_pair(self.k1_slider, self.k1_spin, 0.0, 1000.0)
        self._set_pair(self.k2_slider, self.k2_spin, 0.0, 1000.0)
        self._set_pair(self.k3_slider, self.k3_spin, 0.0, 1000.0)
        self._set_pair(self.eq35_slider, self.eq35_spin, max(10.0, min(100.0, prof.equiv_35mm)), 10.0)
        self._updating_controls = False
        self.lf_active_lbl.setText(
            f"📷 已激活 Lensfun 实测曲线：{prof.display_name}（{prof.model} @ {prof.focal_mm:.1f}mm）"
        )

    def _clear_lensfun(self) -> None:
        self._active_lensfun = None
        self.lf_active_lbl.setText("当前模式：自由全阶多项式 (k1/k2/k3)")
        self._refresh_preview()

    # ---------- 文件读取与视频抽帧 ----------

    def _pick_files(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择需要去除镜头畸变的图片或视频", "", f"图片与视频 ({img_pat} {vid_pat})"
        )
        if files:
            self._load_files(files)

    def _load_files(self, files: List[str]) -> None:
        first = files[0]
        mtype = classify_media(first)
        if mtype not in ("image", "video"):
            QMessageBox.warning(self, "不支持的格式", f"无法识别文件类型: {first}")
            return

        self._files = [f for f in files if classify_media(f) == mtype]
        self._media_type = mtype
        self.chk_batch_auto.setVisible(len(self._files) > 1)
        self.canvas.clear_user_lines()
        self._active_lensfun = None
        self.lf_active_lbl.setText("当前模式：自由全阶多项式 (k1/k2/k3)")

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
                self.quality_spin.setSuffix(" CRF")
        except Exception as exc:
            QMessageBox.critical(self, "读取失败", f"无法打开文件:\n{exc}")
            return

        h, w = self._frame_bgr.shape[:2]
        self._cached_face_boxes = detect_edge_face_boxes(self._frame_bgr)

        self._updating_controls = True
        def_ow = max(w, int(round(h * 16.0 / 9.0))) if abs(w - h) < min(w, h) * 0.25 else int(round(w * 1.4))
        self.orig_w_spin.setMinimum(w)
        self.orig_h_spin.setMinimum(h)
        self.orig_w_spin.setValue(def_ow)
        self.orig_h_spin.setValue(h)
        self.crop_origin_widget.set_geometry_spec(def_ow, h, w, h)
        self._updating_controls = False

        scale = min(1.0, 1100.0 / max(h, w))
        self._preview_src = (
            cv2.resize(self._frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else self._frame_bgr
        )

        extra = f" 等 {len(self._files)} 个文件" if len(self._files) > 1 else ""
        self.file_label.setText(f"{'🎬' if mtype == 'video' else '🖼️'} {Path(first).name}{extra} ({w}×{h})")
        self.canvas.set_images(self._preview_src, self._preview_src, reset_zoom=True)
        # 切换素材时作废并安全退休上一轮所有后台线程，防止旧结果回写或 QThread 运行中被销毁
        self._up_seq += 1
        self._retire_worker(self._up_worker)
        self._up_worker = None
        self.btn_upright.setEnabled(True)
        self._start_auto_diagnosis()

    def _reload_video_frame(self) -> None:
        if self._media_type != "video" or not self._files:
            return
        try:
            self._frame_bgr, ts = extract_video_frame(self._files[0], self.frame_slider.value() / 100.0)
            self.frame_ts_label.setText(f"{ts:.1f}s")
            self._cached_face_boxes = detect_edge_face_boxes(self._frame_bgr)
            h, w = self._frame_bgr.shape[:2]
            scale = min(1.0, 1100.0 / max(h, w))
            self._preview_src = (
                cv2.resize(self._frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else self._frame_bgr
            )
            self.canvas.set_images(self._preview_src, self._preview_src)
            self._refresh_preview()
        except Exception:
            pass

    def _force_zero_bend(self) -> None:
        self._active_lensfun = None
        self.lf_active_lbl.setText("当前模式：📐 纯直线 3D 移轴扶正（已锁定 k1=0 防拉弯）")
        self._set_k_values(0.0, 0.0, 0.0)
        self.diag_type_lbl.setText("📐 已锁定 k1=0（所有直线严格保持笔直）")
        self.diag_reason_lbl.setText("已清零径向弯线系数 (k1/k2/k3)，仅保留不弯直线的 3D 移轴透视扶正。")
        self._refresh_preview()

    def _reset_consensus_curves(self) -> None:
        if not self._diag_curves_orig or self._frame_bgr is None or self._preview_src is None:
            return
        self._diag_curve_active = list(self._diag_curve_inlier_orig)
        sx = self._preview_src.shape[1] / float(self._frame_bgr.shape[1])
        sy = self._preview_src.shape[0] / float(self._frame_bgr.shape[0])
        scaled_curves = [c * np.array([sx, sy], dtype=np.float32) for c in self._diag_curves_orig]
        self.canvas.set_detected_curves(scaled_curves, list(self._diag_curve_active))
        self._recompute_from_active_curves()

    def _on_detected_curve_toggled(self, idx: int) -> None:
        if 0 <= idx < len(self._diag_curve_active):
            self._diag_curve_active[idx] = not self._diag_curve_active[idx]
            self._recompute_from_active_curves()

    def _recompute_from_active_curves(self) -> None:
        if self._frame_bgr is None or not self._diag_curves_orig:
            return
        cropped = self.chk_cropped_mode.isChecked()
        eff_f = self._crop_focal_scale if cropped else self._focal_scale
        k1, k2, k3, imp, cnt = solve_distortion_from_selected_curves(
            self._frame_bgr.shape[:2],
            self._diag_curves_orig,
            self._diag_curve_active,
            cx_norm=self._cx_norm if cropped else 0.5,
            cy_norm=self._cy_norm if cropped else 0.5,
            focal_scale=eff_f,
        )
        self._active_lensfun = None
        self.lf_active_lbl.setText("当前模式：🖱️ 交互筛选参考线求解 (k1/k2/k3)")
        self._set_k_values(k1, k2, k3)
        self.diag_type_lbl.setText(f"🖱️ 已基于 {cnt} 条选中参考线重算畸变")
        self.diag_reason_lbl.setText(
            f"当前启用 {cnt}/{len(self._diag_curves_orig)} 条参考线（左键点击画布绿色/灰色线可即时切换）："
            f"k1={k1:+.3f}, k2={k2:+.3f}，直线度提升 {imp * 100:.1f}%。"
        )
        self._refresh_preview()

    # ---------- 画线亚像素标定 ----------

    def _on_line_cal_toggled(self, checked: bool) -> None:
        self.btn_undo_line.setVisible(checked)
        self.btn_clear_line.setVisible(checked)
        self.canvas.set_line_calibration_mode(checked)
        if checked:
            self.diag_reason_lbl.setText("✏️ 画线标定已开启：请沿画面中实际应笔直的弯曲边依次点 3 下（起点→弯曲中点→终点），点完自动亚像素拉直！")

    def _on_user_lines_changed(self, lines: List[List[Tuple[float, float]]]) -> None:
        if self._preview_src is None or not lines:
            return
        cropped = self.chk_cropped_mode.isChecked()
        eff_f = self._crop_focal_scale if cropped else self._focal_scale
        k1, k2, k3, rms_px = solve_distortion_from_user_lines(
            self._preview_src.shape[:2],
            lines,
            cx_norm=self._cx_norm if cropped else 0.5,
            cy_norm=self._cy_norm if cropped else 0.5,
            focal_scale=eff_f,
        )
        self._active_lensfun = None
        self.lf_active_lbl.setText("当前模式：✏️ 画线亚像素标定 (k1/k2/k3)")
        self._set_k_values(k1, k2, k3)
        self.diag_type_lbl.setText(f"✏️ 画线精准标定完成（已拟合 {len(lines)} 条参考直线）")
        self.conf_bar.setValue(99 if rms_px < 0.8 else 92)
        self.diag_reason_lbl.setText(
            f"亚像素求解结果：k1={k1:+.3f}, k2={k2:+.3f}, k3={k3:+.3f}，标定线拉直残差仅 {rms_px:.2f} 像素！"
            "关闭「画线标定」按钮即可拖动对比滑杆验收全画面。"
        )
        self._refresh_preview()

    # ---------- 后台线程安全生命周期管理 ----------

    def _retire_worker(self, worker: Optional[QThread]) -> None:
        retire_qthread(worker, wait_ms=30)

    def _cleanup_retired_worker(self, worker: QThread) -> None:
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        worker.deleteLater()

    def _shutdown_all_workers(self) -> None:
        self._diag_seq += 1
        self._up_seq += 1
        workers: List[QThread] = []
        for w in (self._worker, self._up_worker, *self._retired_workers):
            if w is not None and w not in workers:
                workers.append(w)
        self._worker = None
        self._up_worker = None
        self._retired_workers.clear()
        for w in workers:
            retire_qthread(w, wait_ms=50)

    def close(self) -> bool:
        self._shutdown_all_workers()
        return super().close()

    def done(self, result: int) -> None:
        self._shutdown_all_workers()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._shutdown_all_workers()
        super().closeEvent(event)

    # ---------- 自动移轴扶正 ----------

    def _start_auto_upright(self) -> None:
        if self._frame_bgr is None:
            return
        self._up_seq += 1
        seq = self._up_seq
        self._retire_worker(self._up_worker)
        self.btn_upright.setEnabled(False)
        self.diag_reason_lbl.setText("⏳ 正在运行 GeoCalib AI 重力场分析，计算 3D 移轴扶正角度...")
        self._up_worker = _UprightWorker(seq, self._frame_bgr, self._current_params())
        self._up_worker.finishedUp.connect(self._on_upright_done_seq)
        self._up_worker.failedUp.connect(self._on_upright_failed)
        self._up_worker.start()

    def _on_upright_failed(self, seq: int, err: str) -> None:
        if seq != self._up_seq:
            return
        self.btn_upright.setEnabled(True)
        self.diag_reason_lbl.setText(f"移轴扶正分析失败: {err}")

    def _on_upright_done_seq(self, seq: int, up: UprightDiagnosis) -> None:
        if seq != self._up_seq:
            return
        self._on_upright_done(up)

    def _on_upright_done(self, up: UprightDiagnosis) -> None:
        self.btn_upright.setEnabled(True)
        self._updating_controls = True
        self._set_pair(self.pitch_slider, self.pitch_spin, up.pitch_deg, 10.0)
        self._set_pair(self.yaw_slider, self.yaw_spin, up.yaw_deg, 10.0)
        self._set_pair(self.roll_slider, self.roll_spin, up.roll_deg, 10.0)
        if not self.chk_cropped_mode.isChecked() and up.focal_scale > 0.25:
            self._focal_scale = up.focal_scale
            self._set_pair(self.eq35_slider, self.eq35_spin, max(10.0, min(100.0, up.focal_scale * 36.0)), 10.0)
        self._updating_controls = False
        self.diag_reason_lbl.setText(f"🏛️ 移轴扶正结果：{up.reason}")
        self._refresh_preview()

    def _reset_upright_and_volume(self) -> None:
        self._updating_controls = True
        self._set_pair(self.pitch_slider, self.pitch_spin, 0.0, 10.0)
        self._set_pair(self.yaw_slider, self.yaw_spin, 0.0, 10.0)
        self._set_pair(self.roll_slider, self.roll_spin, 0.0, 10.0)
        self._set_pair(self.vol_slider, self.vol_spin, 0.0, 100.0)
        self._updating_controls = False
        self._refresh_preview()

    # ---------- 不完整裁剪画幅定位 ----------

    def _on_cropped_mode_toggled(self, checked: bool) -> None:
        self.cropped_panel.setVisible(checked)
        if checked and self._frame_bgr is not None:
            h, w = self._frame_bgr.shape[:2]
            self.crop_origin_widget.set_geometry_spec(
                int(self.orig_w_spin.value()), int(self.orig_h_spin.value()), w, h, emit=True
            )
        else:
            self._cx_norm, self._cy_norm, self._crop_focal_scale = 0.5, 0.5, 1.0
            self.canvas.set_optical_center(False, 0.5, 0.5)
            self._debounce.start()

    def _apply_orig_ratio(self, ratio_w_over_h: float) -> None:
        if self._frame_bgr is None:
            return
        h, w = self._frame_bgr.shape[:2]
        if w / max(1.0, h) < ratio_w_over_h:
            ow, oh = int(round(h * ratio_w_over_h)), h
        else:
            ow, oh = w, int(round(w / ratio_w_over_h))
        self._updating_controls = True
        self.orig_w_spin.setValue(max(w, ow))
        self.orig_h_spin.setValue(max(h, oh))
        self._updating_controls = False
        self.crop_origin_widget.set_geometry_spec(max(w, ow), max(h, oh), w, h, emit=True)

    def _on_orig_size_changed(self) -> None:
        if self._updating_controls or self._frame_bgr is None:
            return
        h, w = self._frame_bgr.shape[:2]
        self.crop_origin_widget.set_geometry_spec(
            int(self.orig_w_spin.value()), int(self.orig_h_spin.value()), w, h, emit=True
        )

    def _on_crop_widget_moved(self, off_x: float, off_y: float, cx: float, cy: float, fsc: float) -> None:
        self._cx_norm, self._cy_norm, self._crop_focal_scale = cx, cy, fsc
        self.optical_info_lbl.setText(f"已还原原镜头中心: cx={cx:.2f}, cy={cy:.2f} | 原画幅倍率={fsc:.2f}x")
        self.canvas.set_optical_center(self.chk_cropped_mode.isChecked(), cx, cy)
        self._debounce.start()

    def _on_canvas_optical_center(self, cx: float, cy: float) -> None:
        self._cx_norm, self._cy_norm = cx, cy
        self.crop_origin_widget.set_from_optical_center(cx, cy)
        self.optical_info_lbl.setText(f"已还原原镜头中心: cx={cx:.2f}, cy={cy:.2f} | 原画幅倍率={self._crop_focal_scale:.2f}x")
        self._debounce.start()

    # ---------- 三引擎融合 AI 诊断 ----------

    def _start_auto_diagnosis(self) -> None:
        if self._frame_bgr is None:
            return
        self._diag_seq += 1
        seq = self._diag_seq
        self._retire_worker(self._worker)

        self.btn_diag.setEnabled(False)
        cropped = self.chk_cropped_mode.isChecked()
        self.diag_type_lbl.setText("⏳ 正在联合推算裁剪画幅畸变与光心..." if cropped else "⏳ GeoCalib AI + Lensfun 正在联合标定镜头...")
        self.diag_reason_lbl.setText("正在分析语义重力场、真实焦距 FOV 与镜头畸变（视频自动多帧投票），请稍候...")

        fpath = self._files[0] if self._files else None
        self._worker = _DiagnosisWorker(
            seq,
            self._frame_bgr, fpath, cropped,
            self._cx_norm if cropped else 0.5,
            self._cy_norm if cropped else 0.5,
            self._crop_focal_scale if cropped else self._focal_scale,
        )
        self._worker.finishedDiag.connect(self._on_diagnosis_done_seq)
        self._worker.failedDiag.connect(self._on_diagnosis_failed)
        self._worker.start()

    def _on_diagnosis_failed(self, seq: int, err: str) -> None:
        if seq != self._diag_seq:
            return
        self.btn_diag.setEnabled(True)
        self.diag_type_lbl.setText("自动标定遇到异常")
        self.diag_reason_lbl.setText(f"诊断异常: {err}")

    def _on_diagnosis_done_seq(self, seq: int, diag: DistortionDiagnosis) -> None:
        if seq != self._diag_seq:
            return
        self._on_diagnosis_done(diag)

    def _on_diagnosis_done(self, diag: DistortionDiagnosis) -> None:
        self.btn_diag.setEnabled(True)
        self.diag_type_lbl.setText(f"[{diag.engine_used}] {diag.distortion_type}")
        self.conf_bar.setValue(int(round(diag.confidence * 100)))
        self.diag_fov_lbl.setText(
            f"实测视角：等效 {diag.equiv_35mm:.0f}mm（水平视角 {diag.hfov_deg:.0f}°） | "
            f"建议扶正 Pitch {diag.recommended_pitch_deg:+.1f}° / Roll {diag.recommended_roll_deg:+.1f}° | "
            f"防拉肥 {diag.recommended_volume_fix:.2f}"
        )
        self.diag_exif_lbl.setText(f"相机/镜头：{diag.exif_summary}")
        self.diag_reason_lbl.setText(diag.reason)

        self._diag_curves_orig = [np.asarray(c, dtype=np.float32) for c in diag.detected_curves]
        if len(diag.curve_inlier_mask) == len(self._diag_curves_orig):
            self._diag_curve_inlier_orig = [bool(x) for x in diag.curve_inlier_mask]
        else:
            self._diag_curve_inlier_orig = [True] * len(self._diag_curves_orig)
        self._diag_curve_active = list(self._diag_curve_inlier_orig)
        self.btn_reset_curves.setVisible(bool(self._diag_curves_orig))

        if self._frame_bgr is not None and self._preview_src is not None:
            sx = self._preview_src.shape[1] / float(self._frame_bgr.shape[1])
            sy = self._preview_src.shape[0] / float(self._frame_bgr.shape[0])
            scaled_curves = [c * np.array([sx, sy], dtype=np.float32) for c in self._diag_curves_orig]
            self.canvas.set_detected_curves(scaled_curves, list(self._diag_curve_active))

        if self.chk_cropped_mode.isChecked():
            self._cx_norm = diag.recommended_cx
            self._cy_norm = diag.recommended_cy
            self.crop_origin_widget.set_from_optical_center(self._cx_norm, self._cy_norm)
            self.canvas.set_optical_center(True, self._cx_norm, self._cy_norm)
            self.optical_info_lbl.setText(
                f"已还原原镜头中心: cx={self._cx_norm:.2f}, cy={self._cy_norm:.2f} | 原画幅倍率={self._crop_focal_scale:.2f}x"
            )
        else:
            self._focal_scale = diag.recommended_focal_scale
            self._updating_controls = True
            self._set_pair(self.eq35_slider, self.eq35_spin, max(10.0, min(100.0, diag.equiv_35mm)), 10.0)
            self._updating_controls = False

        if diag.lensfun_profile is not None:
            self._activate_lensfun_profile(diag.lensfun_profile)
        else:
            self._active_lensfun = None
            self.lf_active_lbl.setText("当前模式：AI 融合全阶多项式 (k1/k2/k3)")
            self._set_k_values(diag.recommended_k1, diag.recommended_k2, diag.recommended_k3)

        self._updating_controls = True
        if self.chk_auto_full.isChecked():
            self._set_pair(self.pitch_slider, self.pitch_spin, diag.recommended_pitch_deg, 10.0)
            self._set_pair(self.yaw_slider, self.yaw_spin, 0.0, 10.0)
            self._set_pair(self.roll_slider, self.roll_spin, diag.recommended_roll_deg, 10.0)
            self._set_pair(self.vol_slider, self.vol_spin, diag.recommended_volume_fix, 100.0)
            m_idx = self.vol_mode_combo.findData(diag.recommended_volume_mode)
            if m_idx >= 0:
                self.vol_mode_combo.setCurrentIndex(m_idx)
        else:
            self._set_pair(self.pitch_slider, self.pitch_spin, 0.0, 10.0)
            self._set_pair(self.yaw_slider, self.yaw_spin, 0.0, 10.0)
            self._set_pair(self.roll_slider, self.roll_spin, 0.0, 10.0)
            self._set_pair(self.vol_slider, self.vol_spin, 0.0, 100.0)
            m_idx = self.vol_mode_combo.findData("rectilinear")
            if m_idx >= 0:
                self.vol_mode_combo.setCurrentIndex(m_idx)
        self._updating_controls = False

        self._refresh_preview()

    def _set_k_values(self, k1: float, k2: float, k3: float = 0.0) -> None:
        self._updating_controls = True
        self._set_pair(self.k1_slider, self.k1_spin, k1, 1000.0)
        self._set_pair(self.k2_slider, self.k2_spin, k2, 1000.0)
        self._set_pair(self.k3_slider, self.k3_spin, k3, 1000.0)
        self._updating_controls = False

    def _on_preset_changed(self) -> None:
        key = self.preset_combo.currentData()
        if key == "auto":
            self._start_auto_diagnosis()
            return
        if key in LENS_PRESETS:
            self._active_lensfun = None
            self.lf_active_lbl.setText(f"当前模式：预设（{key}）")
            k1, k2, k3, _ = LENS_PRESETS[key]
            self._set_k_values(k1, k2, k3)
            self._refresh_preview()

    def _update_overlays(self) -> None:
        self.canvas.set_overlays(self.chk_curves.isChecked(), self.chk_grid.isChecked())

    def _current_params(self) -> UndistortParams:
        cropped = self.chk_cropped_mode.isChecked()
        lf = self._active_lensfun
        vol_mode = str(self.vol_mode_combo.currentData() or "dxo_adaptive")
        return UndistortParams(
            k1=0.0 if lf is not None else float(self.k1_spin.value()),
            k2=0.0 if lf is not None else float(self.k2_spin.value()),
            k3=0.0 if lf is not None else float(self.k3_spin.value()),
            pitch_deg=float(self.pitch_spin.value()),
            yaw_deg=float(self.yaw_spin.value()),
            roll_deg=float(self.roll_spin.value()),
            volume_fix=float(self.vol_spin.value()),
            volume_mode=vol_mode,
            subject_boxes=self._cached_face_boxes if vol_mode == "portrait_mesh" else (),
            auto_crop=self.chk_autocrop.isChecked(),
            ensure_even_size=(self._media_type == "video"),
            cx_norm=self._cx_norm if cropped else 0.5,
            cy_norm=self._cy_norm if cropped else 0.5,
            focal_scale=self._crop_focal_scale if cropped else self._focal_scale,
            lensfun_model=lf.model if lf is not None else "",
            lf_a=lf.a if lf is not None else 0.0,
            lf_b=lf.b if lf is not None else 0.0,
            lf_c=lf.c if lf is not None else 0.0,
            lf_k1=lf.k1 if lf is not None else 0.0,
            lf_k2=lf.k2 if lf is not None else 0.0,
            lensfun_name=lf.display_name if lf is not None else "",
            lf_crop_ratio=lf.radius_scale if lf is not None else 1.0,
        )

    def _refresh_preview(self) -> None:
        if self._preview_src is None:
            return
        proc = undistort_image(self._preview_src, self._current_params(), use_opencl=False)
        self.canvas.set_processed_image(proc)

    def _accept_task(self, run_now: bool) -> None:
        if not self._files or self._frame_bgr is None:
            QMessageBox.warning(self, "未选择文件", "请先选择图片或视频文件。")
            return

        params = self._current_params()
        fmt = str(self.fmt_combo.currentData())
        batch_auto = self.chk_batch_auto.isChecked() and len(self._files) > 1
        extras = []
        if params.has_lensfun():
            base_desc = f"Lensfun:{params.lensfun_name}"
        else:
            base_desc = f"k1={params.k1:+.3f}, k2={params.k2:+.3f}"
            if abs(params.k3) > 1e-4:
                extras.append(f"k3={params.k3:+.3f}")
        if abs(params.pitch_deg) > 0.1 or abs(params.yaw_deg) > 0.1 or abs(params.roll_deg) > 0.1:
            extras.append(f"移轴({params.pitch_deg:+.1f}°,{params.roll_deg:+.1f}°)")
        if params.volume_fix > 0.01 and params.volume_mode != "rectilinear":
            m_tag = "护脸防拉肥" if params.volume_mode == "portrait_mesh" else "DxO防拉肥"
            extras.append(f"{m_tag}{params.volume_fix:.2f}")
        if self.chk_cropped_mode.isChecked():
            extras.append(f"原幅{self.orig_w_spin.value()}×{self.orig_h_spin.value()}")
        extra_str = (" | " + " | ".join(extras)) if extras else ""
        desc = "逐文件 AI 全维检测" if batch_auto else f"{base_desc}{extra_str}"

        self.result_tasks = []
        for fpath in self._files:
            if self._media_type == "image":
                opt = ImageProcessOptions(
                    output_format=fmt,
                    quality=int(self.quality_spin.value()),
                    enable_undistort=True,
                    auto_detect_undistort=batch_auto,
                    undistort=params,
                )
                label = "🔍 AI 全维图片去畸变"
            else:
                opt = VideoProcessOptions(
                    mode="visual_pipeline",
                    output_format=fmt,
                    video_codec="h264",
                    quality_crf=int(self.quality_spin.value()),
                    enable_undistort=True,
                    auto_detect_undistort=batch_auto,
                    undistort=params,
                )
                label = "🔍 AI 全维视频去畸变"
            summary = f"{fmt.upper()} | {desc}{' | 裁黑边' if params.auto_crop else ''}"
            self.result_tasks.append((fpath, label, summary, opt, "_AI去畸变"))

        self.run_immediately = run_now
        self.accept()
