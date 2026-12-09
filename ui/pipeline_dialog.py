"""⛓️ 可交互智能任务链编排与执行工作台。

完美解决“某些步骤（如框选追踪目标 / 四点黑板拉平）必须等上一步处理完后、基于最新真实画面才能确认”的核心痛点：
- 支持积木式自由编排步骤顺序与常用一键模板
- 每个步骤可自由切换「⚡ 自动执行」或「⏸ 运行前弹窗确认」
- 运行到检查点时自动挂起，把上一步刚产出的真实画面直接打开对应交互工作台，确认后瞬间自动续跑后续所有步骤！
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.enhance_ops import EnhanceParams
from core.hardware import HardwareSettings
from core.image_ops import ImageProcessOptions
from core.media_info import IMAGE_EXTS, VIDEO_EXTS, classify_media
from core.pipeline import (
    STEP_META,
    PipelineStep,
    build_preset_template,
    execute_pipeline,
    make_default_step,
)
from .convert_dialog import BatchImageDialog, BatchVideoDialog
from .drop_helpers import DropListWidget
from .enhance_dialog import EnhanceDialog
from .perspective_dialog import PerspectiveDialog
from .track_crop_dialog import TrackCropDialog
from .thread_guard import retire_qthread
from .undistort_dialog import UndistortDialog


class _PipelineWorker(QThread):
    """后台任务链执行线程，支持通过主线程信号同步触发运行时交互确认检查点。"""

    stepProgress = Signal(int, int, float, str)
    stepStatus = Signal(int, str, str)
    requestConfirm = Signal(int, object, str)  # step_idx, PipelineStep, current_input_path
    fileDone = Signal(str, str)               # src_path, final_out_path
    allFinished = Signal(list)                # list of final_out_paths
    failed = Signal(str)

    def __init__(
        self,
        files: List[str],
        steps: List[PipelineStep],
        output_dir: str,
        final_format: str,
        hw_settings: HardwareSettings,
    ) -> None:
        super().__init__()
        self._files = list(files)
        self._steps = list(steps)
        self._output_dir = output_dir
        self._final_format = final_format
        self._hw = hw_settings
        self.cancel_event = threading.Event()

        # 与主线程交互检查点同步的原语
        self._confirm_event = threading.Event()
        self._confirmed_option: Optional[object] = None

    def supply_confirm_result(self, opt: Optional[object]) -> None:
        self._confirmed_option = opt
        self._confirm_event.set()

    def _confirm_bridge(self, step_idx: int, step: PipelineStep, cur_input: str) -> Optional[object]:
        if self.cancel_event.is_set():
            return None
        self._confirm_event.clear()
        self._confirmed_option = None
        self.requestConfirm.emit(step_idx, step, cur_input)
        # 带超时轮询等待，确保即使确认信号丢失也能立即响应取消或关闭事件
        while not self._confirm_event.wait(timeout=0.1):
            if self.cancel_event.is_set():
                return None
        if self.cancel_event.is_set():
            return None
        return self._confirmed_option

    def run(self) -> None:
        outputs: List[str] = []
        reserved_outputs: set[str] = set()
        try:
            for f_idx, fpath in enumerate(self._files):
                if self.cancel_event.is_set():
                    raise InterruptedError("任务链已中止")
                import copy

                run_steps = copy.deepcopy(self._steps)
                out_path = execute_pipeline(
                    input_path=fpath,
                    steps=run_steps,
                    output_dir=self._output_dir,
                    final_format=self._final_format,
                    hw_settings=self._hw,
                    confirm_cb=self._confirm_bridge,
                    progress_cb=lambda i, t, p, m: self.stepProgress.emit(i, t, p, f"[{f_idx + 1}/{len(self._files)}] {m}"),
                    status_cb=lambda i, st, dt: self.stepStatus.emit(i, st, dt),
                    cancel_event=self.cancel_event,
                    reserved_outputs=reserved_outputs,
                )
                outputs.append(out_path)
                self.fileDone.emit(fpath, out_path)
            self.allFinished.emit(outputs)
        except InterruptedError as exc:
            self.failed.emit(f"已中止：{exc}")
        except Exception as exc:
            self.failed.emit(str(exc))


class PipelineDialog(QDialog):
    """可视化可交互智能任务链编排与执行工作台。"""

    def __init__(
        self,
        output_dir: str,
        hw_settings: HardwareSettings,
        initial_files: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("智能任务链")
        self.resize(1220, 770)

        self._output_dir = output_dir
        self._hw_settings = hw_settings
        self._files: List[str] = []
        self._media_type = "video"
        self._steps: List[PipelineStep] = []
        self._worker: Optional[_PipelineWorker] = None
        self._closing: bool = False
        self._last_outputs: List[str] = []

        self._build_ui()
        if initial_files:
            self._add_files(initial_files)
        else:
            # 默认预置一条最经典的「去畸变 -> 人物跟随剪切 -> 画质增强」示范链路
            self._apply_template("wide_track_video")

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # 左栏：待处理文件拖放区 + 常用一键模板 + 积木添加区
        left = QVBoxLayout()
        left.setSpacing(10)

        file_box = QGroupBox("源文件")
        fl = QVBoxLayout(file_box)
        f_top = QHBoxLayout()
        btn_add = QPushButton("添加文件")
        btn_add.setObjectName("PrimaryBtn")
        btn_add.clicked.connect(self._pick_files)
        btn_clr = QPushButton("清空")
        btn_clr.setObjectName("SecondaryBtn")
        btn_clr.clicked.connect(self._clear_files)
        f_top.addWidget(btn_add)
        f_top.addWidget(btn_clr)
        fl.addLayout(f_top)

        self.file_list = DropListWidget({"image", "video"}, "拖入视频或图片\n支持多文件依次执行")
        self.file_list.setMinimumHeight(115)
        self.file_list.filesDropped.connect(self._add_files)
        fl.addWidget(self.file_list)
        left.addWidget(file_box)

        tpl_box = QGroupBox("常用模板")
        tl = QVBoxLayout(tpl_box)
        tl.setSpacing(5)
        for text, key in (
            ("广角视频跟拍竖屏（去畸变 → 跟随剪切 → 增强）", "wide_track_video"),
            ("先裁剪跟拍 → 后偏心去畸变 → 增强", "crop_then_undistort"),
            ("广角黑板精修（去畸变 → 四点拍平 → 超清）", "wide_blackboard"),
            ("老旧模糊视频翻新（2x 超分 → HEVC 压缩）", "restore_old_video"),
            ("照片精修打包（去畸变 → 超清 → 缩放转换）", "photo_polish"),
        ):
            b = QPushButton(text)
            b.setObjectName("SecondaryBtn")
            b.setStyleSheet("text-align: left; padding: 6px 10px;")
            b.clicked.connect(lambda _=False, k=key: self._apply_template(k))
            tl.addWidget(b)
        left.addWidget(tpl_box)

        add_box = QGroupBox("追加处理步骤")
        al = QVBoxLayout(add_box)
        al.setSpacing(5)
        for kind in ("undistort", "perspective", "track_crop", "enhance", "video_trim", "image_edit"):
            meta = STEP_META[kind]
            tag = " · 交互" if meta["default_confirm"] else ""
            b = QPushButton(f"+ {meta['title']}{tag}")
            b.setObjectName("SecondaryBtn")
            b.setStyleSheet("text-align: left; padding: 6px 10px;")
            b.setToolTip(str(meta["desc"]))
            b.clicked.connect(lambda _=False, k=kind: self._append_step(k))
            al.addWidget(b)
        left.addWidget(add_box)
        left.addStretch(1)
        root.addLayout(left, 2)

        # 右栏：可视化步骤流水线表格 + 步骤操控 + 执行监控
        right = QVBoxLayout()
        right.setSpacing(10)

        banner = QFrame()
        banner.setObjectName("DiagCard")
        bl = QVBoxLayout(banner)
        bl.setContentsMargins(12, 8, 12, 8)
        b_lbl = QLabel(
            "标记为「运行前确认」的步骤会在上一步完成后自动暂停，并基于最新输出画面弹出交互画布供框选确认。"
        )
        b_lbl.setWordWrap(True)
        b_lbl.setObjectName("DiagBanner")
        bl.addWidget(b_lbl)
        right.addWidget(banner)

        step_box = QGroupBox("执行步骤（自上而下依次传递）")
        sl = QVBoxLayout(step_box)

        ctrl_row = QHBoxLayout()
        for txt, cb in (
            ("上移", lambda: self._move_step(-1)),
            ("下移", lambda: self._move_step(1)),
            ("配置参数", self._configure_selected_step),
            ("切换运行前确认", self._toggle_step_confirm),
            ("删除", self._remove_selected_step),
        ):
            btn = QPushButton(txt)
            btn.setObjectName("SecondaryBtn")
            btn.clicked.connect(cb)
            ctrl_row.addWidget(btn)
        ctrl_row.addStretch(1)
        sl.addLayout(ctrl_row)

        self.step_table = QTableWidget(0, 5)
        self.step_table.setObjectName("TaskTable")
        self.step_table.setHorizontalHeaderLabels(["步骤", "处理模块", "执行方式", "参数摘要", "状态"])
        self.step_table.verticalHeader().setVisible(False)
        self.step_table.verticalHeader().setDefaultSectionSize(38)
        self.step_table.setShowGrid(False)
        self.step_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.step_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.step_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.step_table.cellDoubleClicked.connect(lambda _r, _c: self._configure_selected_step())
        hdr = self.step_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(0, 60)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        sl.addWidget(self.step_table, 1)
        right.addWidget(step_box, 3)

        # 输出与执行日志区
        run_box = QGroupBox("执行监控与最终输出")
        rl = QVBoxLayout(run_box)
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("最终输出格式:"))
        self.final_fmt_combo = QComboBox()
        for f in ("mp4", "mkv", "mov"):
            self.final_fmt_combo.addItem(f.upper(), f)
        fmt_row.addWidget(self.final_fmt_combo)
        fmt_row.addSpacing(12)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        fmt_row.addWidget(self.progress_bar, 1)
        rl.addLayout(fmt_row)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        self.log_box.setPlaceholderText("启动任务链后，此处实时显示每步耗时、硬件引擎与输出路径...")
        rl.addWidget(self.log_box)
        right.addWidget(run_box, 1)

        # 底部主控按钮
        bottom = QHBoxLayout()
        self.btn_open_out = QPushButton("打开成品位置")
        self.btn_open_out.setObjectName("SecondaryBtn")
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.clicked.connect(self._open_last_output)

        self.btn_stop = QPushButton("■ 中止任务链")
        self.btn_stop.setObjectName("SecondaryBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_chain)

        self.btn_run = QPushButton("启动任务链")
        self.btn_run.setObjectName("SuccessBtn")
        self.btn_run.setMinimumHeight(38)
        self.btn_run.clicked.connect(self._start_chain)

        btn_close = QPushButton("关闭")
        btn_close.setObjectName("SecondaryBtn")
        btn_close.clicked.connect(self.close)

        bottom.addWidget(self.btn_open_out)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_stop)
        bottom.addWidget(self.btn_run)
        bottom.addWidget(btn_close)
        right.addLayout(bottom)

        root.addLayout(right, 5)

    # ---------- 文件与模板管理 ----------

    def _pick_files(self) -> None:
        img_pat = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        vid_pat = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择任务链源文件", "", f"视频与图片 ({vid_pat} {img_pat})"
        )
        if files:
            self._add_files(files)

    def _add_files(self, files: List[str]) -> None:
        if not files:
            return
        first_type = classify_media(files[0])
        if first_type not in ("image", "video"):
            return
        if not self._files:
            prev_type = self._media_type
            self._media_type = first_type
            self._sync_final_format_choices()
            if prev_type != self._media_type and self._steps:
                self._adapt_steps_to_media_type()
        for f in files:
            if classify_media(f) == self._media_type and f not in self._files:
                self._files.append(f)
                self.file_list.addItem(f"{'🎬' if self._media_type == 'video' else '🖼️'} {Path(f).name}")

    def _adapt_steps_to_media_type(self) -> None:
        """拖入图片/视频切换媒体类型时，自动同步已有默认步骤的内部选项类型与最佳模型。"""
        adapted: List[PipelineStep] = []
        for s in self._steps:
            supports = STEP_META.get(s.kind, {}).get("supports", {"image", "video"})
            if self._media_type not in supports:
                continue
            if s.kind == "undistort" and s.options is not None:
                is_img_opt = isinstance(s.options, ImageProcessOptions)
                if (self._media_type == "image" and not is_img_opt) or (self._media_type == "video" and is_img_opt):
                    fresh = make_default_step("undistort", self._media_type)
                    fresh.require_confirm = s.require_confirm
                    if hasattr(s.options, "undistort") and getattr(s.options, "undistort") is not None:
                        fresh.options.undistort = getattr(s.options, "undistort")
                        fresh.options.auto_detect_undistort = getattr(s.options, "auto_detect_undistort", True)
                    s = fresh
            elif s.kind == "enhance" and isinstance(s.options, EnhanceParams):
                from core.enhance_ops import DEFAULT_PHOTO_MODEL, DEFAULT_VIDEO_MODEL

                if self._media_type == "image" and s.options.model_name in (DEFAULT_VIDEO_MODEL, "span-x2-fast"):
                    s.options.model_name = DEFAULT_PHOTO_MODEL
                    s.options.output_format = "png"
                    s.summary = f"新一代 ONNX AI · {s.options.scale_factor:g}x ({DEFAULT_PHOTO_MODEL})"
                elif self._media_type == "video" and s.options.model_name in (DEFAULT_PHOTO_MODEL, "purephoto-realplksr", "realwebphoto-v4-dat2"):
                    s.options.model_name = DEFAULT_VIDEO_MODEL
                    s.options.output_format = "mp4"
                    s.summary = f"新一代 ONNX AI · {s.options.scale_factor:g}x ({DEFAULT_VIDEO_MODEL})"
            adapted.append(s)
        if adapted:
            self._steps = adapted
        else:
            # 所有旧步骤均不兼容新媒体类型时，明确替换为兼容默认步骤并记录日志，绝不静默保留不兼容步骤
            fallback_kind = "image_edit" if self._media_type == "image" else "video_trim"
            self._steps = [make_default_step(fallback_kind, self._media_type)]
            self._append_log(
                f"ℹ️ 原步骤列表均不兼容{'图片' if self._media_type == 'image' else '视频'}，已自动切换为「{self._steps[0].title}」。"
            )
        self._refresh_table()

    def _clear_files(self) -> None:
        self._files.clear()
        self.file_list.clear()

    def _sync_final_format_choices(self) -> None:
        self.final_fmt_combo.clear()
        fmts = ("jpg", "png", "webp") if self._media_type == "image" else ("mp4", "mkv", "mov")
        for f in fmts:
            self.final_fmt_combo.addItem(f.upper(), f)

    def _apply_template(self, key: str) -> None:
        mtype = self._media_type
        if key in ("wide_track_video", "restore_old_video") and not self._files:
            self._media_type = "video"
            self._sync_final_format_choices()
            mtype = "video"
        elif key == "photo_polish" and not self._files:
            self._media_type = "image"
            self._sync_final_format_choices()
            mtype = "image"
        self._steps = build_preset_template(key, mtype)
        self._refresh_table()

    # ---------- 步骤编排 ----------

    def _append_step(self, kind: str) -> None:
        supports = STEP_META[kind]["supports"]
        if self._files and self._media_type not in supports:
            QMessageBox.information(
                self, "类型提示",
                f"当前已导入的是{'图片' if self._media_type == 'image' else '视频'}，步骤「{STEP_META[kind]['title']}」仅适用于另一类媒体。"
            )
            return
        self._steps.append(make_default_step(kind, self._media_type))
        self._refresh_table()
        self.step_table.selectRow(len(self._steps) - 1)

    def _selected_idx(self) -> int:
        return self.step_table.currentRow()

    def _move_step(self, delta: int) -> None:
        idx = self._selected_idx()
        new_i = idx + delta
        if 0 <= idx < len(self._steps) and 0 <= new_i < len(self._steps):
            self._steps[idx], self._steps[new_i] = self._steps[new_i], self._steps[idx]
            self._refresh_table()
            self.step_table.selectRow(new_i)

    def _remove_selected_step(self) -> None:
        idx = self._selected_idx()
        if 0 <= idx < len(self._steps):
            self._steps.pop(idx)
            self._refresh_table()

    def _toggle_step_confirm(self) -> None:
        idx = self._selected_idx()
        if not (0 <= idx < len(self._steps)):
            return
        step = self._steps[idx]
        if step.require_confirm and step.options is None:
            QMessageBox.information(
                self, "提示",
                f"「{step.title}」尚未预配置坐标/选框，建议保留「⏸ 运行前弹窗确认」（或在配置参数后再关闭）。"
            )
            return
        step.require_confirm = not step.require_confirm
        self._refresh_table()
        self.step_table.selectRow(idx)

    def _open_step_dialog(
        self,
        step: PipelineStep,
        sample_file: Optional[str],
        title_prefix: str = "",
        prev_was_crop: bool = False,
    ) -> Optional[object]:
        """复用各专业交互工作台弹窗来配置或运行时确认该步骤。"""
        init_list = [sample_file] if sample_file else (self._files[:1] if self._files else None)
        if step.kind == "undistort":
            dlg = UndistortDialog(initial_files=init_list, parent=self)
            if prev_was_crop:
                dlg.chk_cropped_mode.setChecked(True)
        elif step.kind == "perspective":
            dlg = PerspectiveDialog(initial_files=init_list, parent=self)
        elif step.kind == "track_crop":
            dlg = TrackCropDialog(initial_files=init_list, parent=self)
        elif step.kind == "enhance":
            dlg = EnhanceDialog(initial_files=init_list, parent=self)
        elif step.kind == "video_trim":
            dlg = BatchVideoDialog(mode="edit", initial_files=init_list, parent=self)
        else:
            dlg = BatchImageDialog(preset_mode="edit", initial_files=init_list, parent=self)

        if title_prefix:
            dlg.setWindowTitle(f"{title_prefix} — {dlg.windowTitle()}")

        if dlg.exec() == dlg.DialogCode.Accepted and getattr(dlg, "result_tasks", None):
            _, _, summary, opt, _ = dlg.result_tasks[0]
            step.summary = summary
            step.options = opt
            return opt
        return None

    def _configure_selected_step(self) -> None:
        idx = self._selected_idx()
        if not (0 <= idx < len(self._steps)):
            return
        step = self._steps[idx]
        if not self._files and step.kind in ("perspective", "track_crop", "undistort"):
            QMessageBox.information(self, "提示", "请先在左侧添加或拖入至少一个源文件，或保持「⏸ 运行前弹窗确认」待执行到本步时自动弹窗。")
            return
        opt = self._open_step_dialog(step, self._files[0] if self._files else None, title_prefix=f"预配置第 {idx + 1} 步")
        if opt is not None:
            self._refresh_table()
            self.step_table.selectRow(idx)

    def _refresh_table(self) -> None:
        self.step_table.setRowCount(len(self._steps))
        for i, s in enumerate(self._steps):
            self.step_table.setItem(i, 0, QTableWidgetItem(f"第 {i + 1} 步"))
            self.step_table.setItem(i, 1, QTableWidgetItem(s.title))

            mode_item = QTableWidgetItem("运行前确认" if s.require_confirm else "自动执行")
            mode_item.setForeground(QColor("#F59E0B" if s.require_confirm else "#22C55E"))
            self.step_table.setItem(i, 2, mode_item)

            self.step_table.setItem(i, 3, QTableWidgetItem(s.summary))
            self.step_table.setItem(i, 4, QTableWidgetItem("就绪"))

    # ---------- 执行与运行时交互检查点 ----------

    def _start_chain(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if not self._files:
            QMessageBox.warning(self, "未添加文件", "请先在左侧拖入或添加需要处理的图片/视频。")
            return
        if not self._steps:
            QMessageBox.warning(self, "空任务链", "请先选择模板或至少添加一个处理步骤。")
            return

        self.log_box.clear()
        self._last_outputs.clear()
        self.progress_bar.setValue(0)
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_open_out.setEnabled(False)
        self._refresh_table()
        self._append_log(f"🚀 启动智能任务链：共 {len(self._files)} 个文件 × {len(self._steps)} 个步骤")

        self._worker = _PipelineWorker(
            files=self._files,
            steps=self._steps,
            output_dir=self._output_dir,
            final_format=str(self.final_fmt_combo.currentData()),
            hw_settings=self._hw_settings,
        )
        self._worker.stepProgress.connect(self._on_step_progress)
        self._worker.stepStatus.connect(self._on_step_status)
        self._worker.requestConfirm.connect(self._on_runtime_confirm)
        self._worker.fileDone.connect(self._on_file_done)
        self._worker.allFinished.connect(self._on_all_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _stop_chain(self) -> None:
        if self._worker is not None:
            self._worker.cancel_event.set()
            self._worker.supply_confirm_result(None)
            self._append_log("⏹ 正在中止任务链并清理临时文件...")

    def _on_runtime_confirm(self, step_idx: int, step: PipelineStep, cur_input_path: str) -> None:
        """主线程响应运行时检查点：无论弹窗确认、取消还是抛异常都用 try/finally 回填结果，彻底杜绝线程永久挂死。"""
        opt: Optional[object] = None
        try:
            if self._closing:
                return
            self._append_log(f"⏸ 第 {step_idx + 1} 步（{step.title}）已到达检查点，正基于上一步真实画面打开确认窗口...")
            prev_was_crop = step_idx > 0 and any(s.kind in ("track_crop", "perspective") for s in self._steps[:step_idx])
            opt = self._open_step_dialog(
                step,
                sample_file=cur_input_path,
                title_prefix=f"⏸ 任务链第 {step_idx + 1} 步实时确认（基于上一步产出）",
                prev_was_crop=prev_was_crop,
            )
            if opt is not None:
                self._append_log(f"✅ 已确认第 {step_idx + 1} 步参数：{step.summary}，继续自动执行！")
        except Exception as exc:
            self._append_log(f"❌ 第 {step_idx + 1} 步确认弹窗异常：{exc}")
            opt = None
        finally:
            if self._worker is not None:
                self._worker.supply_confirm_result(opt)

    def _on_step_progress(self, step_idx: int, total_steps: int, step_pct: float, msg: str) -> None:
        overall = ((step_idx + step_pct / 100.0) / max(1, total_steps)) * 100.0
        self.progress_bar.setValue(int(round(min(99.0, overall))))
        self.progress_bar.setFormat(f"{int(round(overall))}% — {msg}")

    def _on_step_status(self, step_idx: int, status_tag: str, detail: str) -> None:
        if 0 <= step_idx < self.step_table.rowCount():
            item = QTableWidgetItem(f"{status_tag} · {detail}" if detail else status_tag)
            col = {"已完成": "#16A34A", "处理中": "#2563EB", "等待确认": "#D97706"}.get(status_tag, "#334155")
            item.setForeground(QColor(col))
            self.step_table.setItem(step_idx, 4, item)
        if status_tag == "已完成":
            self._append_log(f"✅ 第 {step_idx + 1} 步完成：{detail}")

    def _on_file_done(self, src: str, out_path: str) -> None:
        self._last_outputs.append(out_path)
        self._append_log(f"🎉 成品已输出：{out_path}")

    def _shutdown_worker(self) -> None:
        self._closing = True
        w = self._worker
        self._worker = None
        if w is not None:
            def _cancel() -> None:
                w.cancel_event.set()
                w.supply_confirm_result(None)

            retire_qthread(w, cancel_fn=_cancel, wait_ms=50)

    def done(self, result: int) -> None:
        self._shutdown_worker()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._shutdown_worker()
        super().closeEvent(event)

    def _on_all_finished(self, outputs: List[str]) -> None:
        if self._closing:
            return
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_open_out.setEnabled(bool(outputs))
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"100% — 全部完成（共输出 {len(outputs)} 个成品）")
        QMessageBox.information(self, "任务链完成", f"整条任务链已全部处理完成！\n共输出 {len(outputs)} 个成品，临时中间文件已自动清理。")

    def _on_failed(self, msg: str) -> None:
        if self._closing:
            return
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._append_log(f"❌ {msg}")
        QMessageBox.warning(self, "任务链停止", msg)

    def _open_last_output(self) -> None:
        target = (
            Path(self._last_outputs[0]).parent
            if (self._last_outputs and Path(self._last_outputs[0]).exists())
            else Path(self._output_dir)
        )
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def _append_log(self, text: str) -> None:
        self.log_box.append(text)
