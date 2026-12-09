"""视界工厂 (MediaFactory) 主窗口 — 现代专业桌面创作界面（中性炭黑 / 矢量线性图标 / 极简留白）。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QSize, QStandardPaths, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.hardware import detect_hardware
from core.media_info import classify_media
from core.task_manager import MediaTask, TaskManager
from .convert_dialog import BatchImageDialog, BatchVideoDialog, HardwareSettingsDialog
from .drop_helpers import AsyncMediaScanWorker, extract_dropped_media, has_droppable_urls
from .enhance_dialog import EnhanceDialog
from .i18n import apply_language, is_english, tr_text
from .icons import make_icon, make_pixmap
from .perspective_dialog import PerspectiveDialog
from .pipeline_dialog import PipelineDialog
from .styles import apply_theme, is_dark_theme
from .track_crop_dialog import TrackCropDialog
from .undistort_dialog import UndistortDialog
from .workflow_dialog import CombinedWorkflowDialog


def resolve_default_output_dir() -> Path:
    """按用户可写目录优先解析默认输出目录，避免在只读安装目录下启动即崩溃。"""
    candidates: List[Path] = []
    doc_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    if doc_dir:
        candidates.append(Path(doc_dir) / "MediaFactory_Output")
    candidates.append(Path.home() / "MediaFactory_Output")
    candidates.append(Path(tempfile.gettempdir()) / "MediaFactory_Output")
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".mf_write_probe"
            probe.write_bytes(b"")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def open_path_in_os(target_path: str, reveal_in_folder: bool = False) -> bool:
    """跨平台打开文件或目录（Windows 支持资源管理器选中文件，非 Windows 走 Qt QDesktopServices）。"""
    p = Path(target_path).resolve()
    if reveal_in_folder and sys.platform.startswith("win") and p.is_file():
        subprocess.Popen(["explorer", "/select,", os.path.normpath(str(p))])
        return True
    dest = p.parent if (reveal_in_folder and p.is_file()) else p
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(dest))))


class AccordionSection(QWidget):
    """极简现代侧边栏可折叠分组（无大彩条，矢量线性图标导航条目）。"""

    def __init__(self, title: str, cat_key: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._expanded = True
        self._title = title
        self._icon_labels: List[Tuple[QLabel, str]] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 8)
        lay.setSpacing(3)

        self.header_btn = QPushButton(f"▾  {title}")
        obj_map = {"smart": "CatSmart", "image": "CatImage", "video": "CatVideo"}
        self.header_btn.setObjectName(obj_map.get(cat_key, "CatSmart"))
        self.header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_btn.clicked.connect(self.toggle)
        lay.addWidget(self.header_btn)

        self.content = QWidget()
        self.content_lay = QVBoxLayout(self.content)
        self.content_lay.setContentsMargins(0, 2, 0, 0)
        self.content_lay.setSpacing(2)
        lay.addWidget(self.content)

    def add_tool_button(self, icon_name: str, title: str, subtitle: str, callback) -> None:
        btn = QPushButton()
        btn.setObjectName("ToolCardBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setMinimumHeight(42)

        inner = QHBoxLayout(btn)
        inner.setContentsMargins(8, 4, 8, 4)
        inner.setSpacing(10)

        ico = QLabel()
        ico.setObjectName("CardIcon")
        ico.setFixedSize(30, 30)
        ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_labels.append((ico, icon_name))

        txt_col = QVBoxLayout()
        txt_col.setContentsMargins(0, 0, 0, 0)
        txt_col.setSpacing(1)
        t_lbl = QLabel(title)
        t_lbl.setObjectName("CardTitle")
        s_lbl = QLabel(subtitle)
        s_lbl.setObjectName("CardSub")
        txt_col.addWidget(t_lbl)
        txt_col.addWidget(s_lbl)

        inner.addWidget(ico)
        inner.addLayout(txt_col, 1)
        btn.clicked.connect(callback)
        self.content_lay.addWidget(btn)

    def refresh_icons(self) -> None:
        col = "#D4D4D8" if is_dark_theme() else "#3F3F46"
        for lbl, name in self._icon_labels:
            lbl.setPixmap(make_pixmap(name, size=16, color=col, stroke=1.6))

    def toggle(self) -> None:
        self._expanded = not self._expanded
        self.content.setVisible(self._expanded)
        arrow = "▾" if self._expanded else "▸"
        self.header_btn.setText(f"{arrow}  {self._title}")


class MainWindow(QMainWindow):
    """视界工厂主窗口。"""

    taskUpdatedSignal = Signal(object)
    queueFinishedSignal = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("视界工厂 MediaFactory")
        self.resize(1260, 780)
        self.setAcceptDrops(True)

        self.caps = detect_hardware()
        self.task_manager = TaskManager()
        self.task_manager.on_task_updated = lambda t: self.taskUpdatedSignal.emit(t)
        self.task_manager.on_all_finished = lambda ok, fail: self.queueFinishedSignal.emit(ok, fail)

        self.taskUpdatedSignal.connect(self._on_task_updated_ui)
        self.queueFinishedSignal.connect(self._on_queue_finished_ui)

        default_out = resolve_default_output_dir()
        self._output_dir = str(default_out)
        self._row_map: Dict[str, int] = {}
        self._drop_workers: List[AsyncMediaScanWorker] = []

        self._sections: List[AccordionSection] = []
        self._toolbar_icon_btns: List[Tuple[QToolButton, str]] = []
        self._quick_icon_btns: List[Tuple[QPushButton, str, bool]] = []

        self._build_ui()
        self.refresh_theme_icons()
        self._refresh_hw_badge()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. 顶部极简专业工具栏
        top_bar = QFrame()
        top_bar.setObjectName("TopToolbar")
        top_bar.setFixedHeight(54)
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(16, 8, 16, 8)
        tb.setSpacing(8)

        self.brand_ico = QLabel()
        self.brand_ico.setFixedSize(22, 22)
        self.brand_ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tb.addWidget(self.brand_ico)

        brand = QLabel("视界工厂")
        brand.setObjectName("BrandTitle")
        tb.addWidget(brand)

        brand_tag = QLabel("PRO")
        brand_tag.setObjectName("BrandTag")
        tb.addWidget(brand_tag)

        tb.addSpacing(8)
        sep1 = QFrame()
        sep1.setObjectName("ToolbarSep")
        sep1.setFixedSize(1, 20)
        tb.addWidget(sep1)
        tb.addSpacing(6)

        self.btn_start = QToolButton()
        self.btn_start.setObjectName("StartBtn")
        self.btn_start.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_start.setIconSize(QSize(14, 14))
        self.btn_start.setText("开始队列")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.clicked.connect(self._start_queue)
        tb.addWidget(self.btn_start)

        self.btn_stop = QToolButton()
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_stop.setIconSize(QSize(13, 13))
        self.btn_stop.setText("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.clicked.connect(self._stop_queue)
        tb.addWidget(self.btn_stop)

        tb.addSpacing(6)
        sep2 = QFrame()
        sep2.setObjectName("ToolbarSep")
        sep2.setFixedSize(1, 20)
        tb.addWidget(sep2)
        tb.addSpacing(4)

        for icon_name, label, cb in (
            ("check_clear", "清除已完成", lambda: self._clear_tasks(True)),
            ("trash", "清空列表", lambda: self._clear_tasks(False)),
            ("folder", "输出目录", self._open_output_dir),
            ("cpu", "硬件加速", self._open_hw_dialog),
        ):
            btn = QToolButton()
            btn.setObjectName("TopActionBtn")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            btn.setIconSize(QSize(15, 15))
            btn.setText(label)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(cb)
            self._toolbar_icon_btns.append((btn, icon_name))
            tb.addWidget(btn)

        tb.addStretch(1)

        self.summary_counter = QLabel("队列 0 项")
        self.summary_counter.setObjectName("MutedText")
        tb.addWidget(self.summary_counter)

        tb.addSpacing(6)
        self.btn_lang = QToolButton()
        self.btn_lang.setObjectName("LangBtn")
        self.btn_lang.setText("EN" if not is_english() else "中文")
        self.btn_lang.setToolTip("Switch Language / 切换中英文")
        self.btn_lang.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lang.clicked.connect(self._toggle_language)
        tb.addWidget(self.btn_lang)

        self.btn_theme = QToolButton()
        self.btn_theme.setObjectName("TopActionBtn")
        self.btn_theme.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_theme.setIconSize(QSize(15, 15))
        self.btn_theme.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_theme.clicked.connect(self._toggle_theme)
        tb.addWidget(self.btn_theme)

        root.addWidget(top_bar)

        # 2. 中间主体：左侧极简导航栏 + 右侧任务主区
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        sidebar_frame = QFrame()
        sidebar_frame.setObjectName("LeftSidebar")
        sidebar_frame.setFixedWidth(266)
        sb_outer = QVBoxLayout(sidebar_frame)
        sb_outer.setContentsMargins(10, 10, 10, 10)

        scroll = QScrollArea()
        scroll.setObjectName("SidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_inner = QWidget()
        scroll_inner.setObjectName("SidebarInner")
        sb_lay = QVBoxLayout(scroll_inner)
        sb_lay.setContentsMargins(0, 0, 2, 0)
        sb_lay.setSpacing(4)

        sec_smart = AccordionSection("智能视觉", "smart")
        sec_smart.setContentsMargins(0, 0, 0, 0)
        sec_smart.add_tool_button("chain", "智能任务链", "多步串联 · 运行前交互确认", lambda: self._open_pipeline())
        sec_smart.add_tool_button("perspective", "四点透视拉平", "黑板 / 白板 / 文档平面矫正", lambda: self._open_perspective())
        sec_smart.add_tool_button("lens", "镜头去畸变", "AI 标定 · 实测镜头库 · 移轴", lambda: self._open_undistort())
        sec_smart.add_tool_button("track", "跟随剪切", "目标锁定 · 云台防抖 · 出画重捕", lambda: self._open_track_crop())
        sec_smart.add_tool_button("spark", "画质增强", "DAT-2 照片旗舰 / SPAN 视频超清", lambda: self._open_enhance())
        sec_smart.add_tool_button("merge", "去畸变与拍平融合", "两步合一 · 单次重映射输出", lambda: self._open_combined())
        self._sections.append(sec_smart)
        sb_lay.addWidget(sec_smart)

        sec_img = AccordionSection("图像处理", "image")
        sec_img.add_tool_button("image", "图片格式转换", "JPG / PNG / WebP / BMP / ICO", lambda: self._open_img_batch("convert"))
        sec_img.add_tool_button("sliders", "缩放与调色", "分辨率缩放 · 旋转 · 锐化调色", lambda: self._open_img_batch("edit"))
        self._sections.append(sec_img)
        sb_lay.addWidget(sec_img)

        sec_vid = AccordionSection("视频处理", "video")
        sec_vid.add_tool_button("film", "视频格式转换", "MP4 / MKV / MOV / WebM 硬编", lambda: self._open_vid_batch("convert"))
        sec_vid.add_tool_button("scissors", "剪辑与压缩", "片段裁切 · 倍速 · 码率控制", lambda: self._open_vid_batch("edit"))
        sec_vid.add_tool_button("gif", "视频转 GIF", "自适应调色板高清动图", lambda: self._open_vid_batch("to_gif"))
        sec_vid.add_tool_button("music", "提取音频", "MP3 / AAC / WAV / FLAC", lambda: self._open_vid_batch("extract_audio"))
        self._sections.append(sec_vid)
        sb_lay.addWidget(sec_vid)

        sb_lay.addStretch(1)
        scroll.setWidget(scroll_inner)
        sb_outer.addWidget(scroll)
        body.addWidget(sidebar_frame)

        right_wrap = QWidget()
        rw_lay = QVBoxLayout(right_wrap)
        rw_lay.setContentsMargins(16, 16, 16, 16)

        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self._build_empty_drop_page())
        self.right_stack.addWidget(self._build_task_table())
        rw_lay.addWidget(self.right_stack, 1)

        body.addWidget(right_wrap, 1)
        root.addLayout(body, 1)

        # 3. 底部状态栏
        bottom = QFrame()
        bottom.setObjectName("BottomBar")
        bottom.setFixedHeight(44)
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(16, 6, 16, 6)
        bl.setSpacing(8)

        out_lbl = QLabel("输出路径")
        out_lbl.setObjectName("MutedText")
        bl.addWidget(out_lbl)

        self.out_edit = QLineEdit(self._output_dir)
        self.out_edit.setReadOnly(True)
        self.out_edit.setMinimumWidth(260)
        bl.addWidget(self.out_edit, 1)

        btn_ch_out = QPushButton("更改")
        btn_ch_out.setObjectName("SecondaryBtn")
        btn_ch_out.clicked.connect(self._choose_output_dir)
        bl.addWidget(btn_ch_out)

        bl.addSpacing(10)
        self.hw_badge_btn = QPushButton("检测硬件中...")
        self.hw_badge_btn.setObjectName("HwBadgeBtn")
        self.hw_badge_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hw_badge_btn.setToolTip("点击调整 GPU/CPU 硬件加速与并发线程策略")
        self.hw_badge_btn.clicked.connect(self._open_hw_dialog)
        bl.addWidget(self.hw_badge_btn)

        root.addWidget(bottom)

    def _build_empty_drop_page(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("DropZone")
        lay = QVBoxLayout(frame)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(14)

        self.drop_ico = QLabel()
        self.drop_ico.setFixedSize(54, 54)
        self.drop_ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_ico.setObjectName("CardIcon")
        lay.addWidget(self.drop_ico, 0, Qt.AlignmentFlag.AlignCenter)

        t1 = QLabel("拖入图片或视频开始处理")
        t1.setObjectName("DropTitle")
        t1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t1)

        t2 = QLabel("支持多文件批量队列、多步任务链编排，或从左侧选择专业工具")
        t2.setObjectName("DropSub")
        t2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t2)

        lay.addSpacing(6)
        quick_row = QHBoxLayout()
        quick_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        quick_row.setSpacing(8)
        for icon_name, text, style_name, is_accent, fn in (
            ("chain", "智能任务链", "SuccessBtn", True, lambda: self._open_pipeline()),
            ("perspective", "四点拉平", "SecondaryBtn", False, lambda: self._open_perspective()),
            ("lens", "镜头去畸变", "SecondaryBtn", False, lambda: self._open_undistort()),
            ("track", "跟随剪切", "SecondaryBtn", False, lambda: self._open_track_crop()),
            ("spark", "画质增强", "SecondaryBtn", False, lambda: self._open_enhance()),
        ):
            b = QPushButton(text)
            b.setObjectName(style_name)
            b.setIconSize(QSize(15, 15))
            b.setMinimumHeight(36)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(fn)
            self._quick_icon_btns.append((b, icon_name, is_accent))
            quick_row.addWidget(b)
        lay.addLayout(quick_row)

        return frame

    def _build_task_table(self) -> QTableWidget:
        tbl = QTableWidget(0, 7)
        tbl.setObjectName("TaskTable")
        tbl.setHorizontalHeaderLabels(["文件", "功能", "媒体信息", "参数配置", "进度", "硬件引擎 / 速度", "状态"])
        tbl.verticalHeader().setVisible(False)
        tbl.verticalHeader().setDefaultSectionSize(40)
        tbl.setShowGrid(False)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setAlternatingRowColors(False)
        tbl.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        tbl.customContextMenuRequested.connect(self._show_table_menu)
        tbl.cellDoubleClicked.connect(self._on_table_double_click)

        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(4, 130)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        hdr.resizeSection(6, 76)

        self.task_table = tbl
        return tbl

    def refresh_theme_icons(self) -> None:
        """随当前主题实时重绘全部矢量线性图标，确保暗/亮模式零割裂。"""
        dark = is_dark_theme()
        fg = "#D4D4D8" if dark else "#3F3F46"
        muted = "#A1A1AA" if dark else "#52525B"
        start_fg = "#111113" if dark else "#FFFFFF"

        self.brand_ico.setPixmap(make_pixmap("logo", size=20, color="#F4F4F5" if dark else "#18181B", stroke=1.8))
        self.btn_start.setIcon(make_icon("play", size=14, color=start_fg))
        self.btn_stop.setIcon(make_icon("stop", size=12, color="#F87171" if dark else "#DC2626"))
        for btn, name in self._toolbar_icon_btns:
            btn.setIcon(make_icon(name, size=15, color=muted))

        self.btn_theme.setIcon(make_icon("sun" if dark else "moon", size=15, color=muted))
        theme_zh = "浅色" if dark else "深色"
        self.btn_theme.setProperty("_i18n_txt", theme_zh)
        self.btn_theme.setText(tr_text(theme_zh))

        self.drop_ico.setPixmap(make_pixmap("upload", size=24, color=muted, stroke=1.6))
        for b, name, is_accent in self._quick_icon_btns:
            ic_col = "#FFFFFF" if is_accent else fg
            b.setIcon(make_icon(name, size=15, color=ic_col))

        self.hw_badge_btn.setIcon(make_icon("cpu", size=13, color=muted))
        for sec in self._sections:
            sec.refresh_icons()

    # ---------- 拖拽快速添加文件 ----------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and has_droppable_urls(event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        local_paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not local_paths:
            return
        global_pos = self.mapToGlobal(event.position().toPoint())
        has_dir = any(Path(p).is_dir() for p in local_paths)
        if not has_dir and len(local_paths) <= 64:
            valid = extract_dropped_media(local_paths)
            if valid:
                self._show_drop_action_menu(valid, global_pos)
            return

        # 含目录或大批量文件时后台扫描，避免阻塞 GUI 主线程
        worker = AsyncMediaScanWorker(local_paths)
        self._drop_workers.append(worker)
        worker.filesReady.connect(lambda files, pos=global_pos: self._show_drop_action_menu(files, pos))
        worker.finished.connect(lambda w=worker: self._cleanup_drop_worker(w))
        worker.start()

    def _cleanup_drop_worker(self, worker: AsyncMediaScanWorker) -> None:
        if worker in self._drop_workers:
            self._drop_workers.remove(worker)
        worker.deleteLater()

    def closeEvent(self, event) -> None:
        for w in list(self._drop_workers):
            w.cancel_event.set()
            if w.isRunning():
                w.wait(2000)
        self._drop_workers.clear()
        super().closeEvent(event)

    def _show_drop_action_menu(self, valid: List[str], global_pos) -> None:
        if not valid:
            return
        mtype = classify_media(valid[0])
        menu = QMenu(self)
        a_pipe = menu.addAction(make_icon("chain"), "加入智能任务链")
        menu.addSeparator()
        a1 = menu.addAction(make_icon("perspective"), "四点透视拉平")
        a2 = menu.addAction(make_icon("lens"), "镜头去畸变")
        a_track = menu.addAction(make_icon("track"), "人物 / 物品跟随剪切")
        a_enh = menu.addAction(make_icon("spark"), "画质与分辨率增强")
        a3 = menu.addAction(make_icon("merge"), "去畸变与拍平单步融合")
        menu.addSeparator()
        if mtype == "image":
            a4 = menu.addAction(make_icon("image"), "图片格式转换")
            a5 = menu.addAction(make_icon("sliders"), "图片缩放与调色")
            chosen = menu.exec(global_pos)
            if chosen == a_pipe:
                self._open_pipeline(valid)
            elif chosen == a1:
                self._open_perspective(valid)
            elif chosen == a2:
                self._open_undistort(valid)
            elif chosen == a_track:
                self._open_track_crop(valid)
            elif chosen == a_enh:
                self._open_enhance(valid)
            elif chosen == a3:
                self._open_combined(valid)
            elif chosen == a4:
                self._open_img_batch("convert", valid)
            elif chosen == a5:
                self._open_img_batch("edit", valid)
        else:
            a4 = menu.addAction(make_icon("film"), "视频格式转换")
            a5 = menu.addAction(make_icon("scissors"), "视频剪辑与压缩")
            a6 = menu.addAction(make_icon("gif"), "视频转高清 GIF")
            a7 = menu.addAction(make_icon("music"), "提取音频")
            chosen = menu.exec(global_pos)
            if chosen == a_pipe:
                self._open_pipeline(valid)
            elif chosen == a1:
                self._open_perspective(valid)
            elif chosen == a2:
                self._open_undistort(valid)
            elif chosen == a_track:
                self._open_track_crop(valid)
            elif chosen == a_enh:
                self._open_enhance(valid)
            elif chosen == a3:
                self._open_combined(valid)
            elif chosen == a4:
                self._open_vid_batch("convert", valid)
            elif chosen == a5:
                self._open_vid_batch("edit", valid)
            elif chosen == a6:
                self._open_vid_batch("to_gif", valid)
            elif chosen == a7:
                self._open_vid_batch("extract_audio", valid)

    # ---------- 打开各功能工作台 ----------

    def _enqueue_dialog_results(self, items, run_now: bool) -> None:
        if not items:
            return
        use_lazy = len(items) > 8
        for fpath, label, summary, opt, suffix in items:
            self.task_manager.add_task(
                input_path=fpath,
                output_dir=self._output_dir,
                operation_label=label,
                config_summary=summary,
                options=opt,
                file_suffix=suffix,
                lazy_probe=use_lazy,
            )
        self._rebuild_or_sync_table()
        if run_now:
            self._start_queue()

    def _open_perspective(self, files: Optional[List[str]] = None) -> None:
        dlg = PerspectiveDialog(initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_undistort(self, files: Optional[List[str]] = None) -> None:
        dlg = UndistortDialog(initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_track_crop(self, files: Optional[List[str]] = None) -> None:
        dlg = TrackCropDialog(initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_enhance(self, files: Optional[List[str]] = None) -> None:
        dlg = EnhanceDialog(initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_pipeline(self, files: Optional[List[str]] = None) -> None:
        dlg = PipelineDialog(
            output_dir=self._output_dir,
            hw_settings=self.task_manager.hw_settings,
            initial_files=files,
            parent=self,
        )
        dlg.exec()

    def _open_combined(self, files: Optional[List[str]] = None) -> None:
        dlg = CombinedWorkflowDialog(initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_img_batch(self, preset: str, files: Optional[List[str]] = None) -> None:
        dlg = BatchImageDialog(preset_mode=preset, initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_vid_batch(self, mode: str, files: Optional[List[str]] = None) -> None:
        dlg = BatchVideoDialog(mode=mode, initial_files=files, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._enqueue_dialog_results(dlg.result_tasks, dlg.run_immediately)

    def _open_hw_dialog(self) -> None:
        dlg = HardwareSettingsDialog(self.caps, self.task_manager.hw_settings, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self.task_manager.hw_settings = dlg.settings
            self._refresh_hw_badge()

    def _toggle_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            target = "light" if is_dark_theme() else "dark"
            apply_theme(app, target, persist=True)

    def _toggle_language(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            target = "zh" if is_english() else "en"
            apply_language(app, target, persist=True)

    def refresh_language_ui(self) -> None:
        self.btn_lang.setText("中文" if is_english() else "EN")
        self.summary_counter.setText(tr_text(f"队列 {len(self.task_manager.tasks)} 项"))

    # ---------- 队列控制与表格同步 ----------

    def _refresh_hw_badge(self) -> None:
        hw = self.task_manager.hw_settings
        backend_txt = {
            "auto": self.caps.best_backend.upper(),
            "nvenc": "NVENC",
            "qsv": "QSV",
            "amf": "AMF",
            "cpu": "CPU",
        }.get(hw.preferred_backend, hw.preferred_backend)
        ocl = "OpenCL" if (hw.use_opencl and self.caps.opencl_available) else "CPU"
        gpu = self.caps.gpu_names[0].replace("NVIDIA GeForce ", "") if self.caps.gpu_names else "CPU"
        self.hw_badge_btn.setText(f" {backend_txt} · {gpu} · {ocl} · {hw.image_workers}T/{hw.video_workers}V")

    def _rebuild_or_sync_table(self) -> None:
        tasks = self.task_manager.tasks
        self.summary_counter.setText(f"队列 {len(tasks)} 项")
        if not tasks:
            self.right_stack.setCurrentIndex(0)
            self.task_table.setRowCount(0)
            self._row_map.clear()
            return

        self.right_stack.setCurrentIndex(1)
        self.task_table.setRowCount(len(tasks))
        self._row_map.clear()
        for row, t in enumerate(tasks):
            self._row_map[t.task_id] = row
            self._populate_row(row, t)

    def _populate_row(self, row: int, t: MediaTask) -> None:
        name_item = QTableWidgetItem(Path(t.input_path).name)
        name_item.setToolTip(f"源: {t.input_path}\n出: {t.output_path}")
        self.task_table.setItem(row, 0, name_item)
        self.task_table.setItem(row, 1, QTableWidgetItem(t.operation_label))
        info_txt = t.media_info.detail_text if t.media_info else "--"
        self.task_table.setItem(row, 2, QTableWidgetItem(info_txt))
        self.task_table.setItem(row, 3, QTableWidgetItem(t.config_summary))

        pbar = self.task_table.cellWidget(row, 4)
        if not isinstance(pbar, QProgressBar):
            pbar = QProgressBar()
            pbar.setRange(0, 100)
            self.task_table.setCellWidget(row, 4, pbar)
        pbar.setValue(int(round(t.progress)))

        self.task_table.setItem(row, 5, QTableWidgetItem(t.status_detail))

        st_item = QTableWidgetItem(t.status)
        st_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        colors = {
            "已完成": "#22C55E",
            "处理中": "#3B82F6",
            "失败": "#EF4444",
            "已取消": "#71717A",
            "等待中": "#A1A1AA",
        }
        st_item.setForeground(QColor(colors.get(t.status, "#A1A1AA")))
        self.task_table.setItem(row, 6, st_item)

    def _on_task_updated_ui(self, task: MediaTask) -> None:
        row = self._row_map.get(task.task_id)
        if row is None or row >= self.task_table.rowCount():
            self._rebuild_or_sync_table()
            return
        self._populate_row(row, task)

    def _start_queue(self) -> None:
        started = self.task_manager.start_pending_tasks()
        if started == 0:
            QMessageBox.information(self, "提示", "当前没有处于「等待中」的任务。")
            return
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def _stop_queue(self) -> None:
        self.task_manager.stop_all()
        self.btn_stop.setEnabled(False)

    def _on_queue_finished_ui(self, ok_cnt: int, fail_cnt: int) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._rebuild_or_sync_table()
        if fail_cnt > 0:
            QMessageBox.warning(self, "队列执行完成", f"已完成 {ok_cnt} 个任务，失败 {fail_cnt} 个任务（悬停或右键可查看详情）。")

    def _clear_tasks(self, only_finished: bool) -> None:
        self.task_manager.clear_finished_or_all(only_finished=only_finished)
        self._rebuild_or_sync_table()

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择默认输出文件夹", self._output_dir)
        if folder:
            self._output_dir = folder
            self.out_edit.setText(folder)

    def _open_output_dir(self) -> None:
        try:
            Path(self._output_dir).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        open_path_in_os(self._output_dir)

    def _get_selected_task(self) -> Optional[MediaTask]:
        row = self.task_table.currentRow()
        tasks = self.task_manager.tasks
        if 0 <= row < len(tasks):
            return tasks[row]
        return None

    def _on_table_double_click(self, row: int, _col: int) -> None:
        tasks = self.task_manager.tasks
        if 0 <= row < len(tasks):
            t = tasks[row]
            if t.status == "已完成" and Path(t.output_path).exists():
                open_path_in_os(t.output_path)

    def _show_table_menu(self, pos) -> None:
        task = self._get_selected_task()
        if not task:
            return
        menu = QMenu(self)
        act_open = menu.addAction(make_icon("image"), "打开输出文件")
        act_loc = menu.addAction(make_icon("folder"), "在文件夹中显示")
        act_err = menu.addAction("查看报错详情")
        menu.addSeparator()
        act_rm = menu.addAction(make_icon("trash"), "移除任务")

        act_open.setEnabled(task.status == "已完成" and Path(task.output_path).exists())
        act_loc.setEnabled(task.status == "已完成" and Path(task.output_path).exists())
        act_err.setVisible(bool(task.error_message))
        act_rm.setEnabled(task.status != "处理中")

        chosen = menu.exec(self.task_table.viewport().mapToGlobal(pos))
        if chosen == act_open:
            open_path_in_os(task.output_path)
        elif chosen == act_loc:
            open_path_in_os(task.output_path, reveal_in_folder=True)
        elif chosen == act_err:
            QMessageBox.critical(self, "任务错误信息", task.error_message)
        elif chosen == act_rm:
            self.task_manager.remove_task(task.task_id)
            self._rebuild_or_sync_table()
