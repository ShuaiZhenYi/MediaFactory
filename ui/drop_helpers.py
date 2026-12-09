"""通用文件/文件夹拖放辅助工具与支持框内拖拽的列表控件（大目录后台异步扫描，不卡主线程）。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterable, List, Optional, Set

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDragLeaveEvent, QDropEvent, QFont, QPainter, QPen
from PySide6.QtWidgets import QListWidget, QWidget

from core.media_info import classify_media
from .i18n import tr_text
from .styles import is_dark_theme


def has_droppable_urls(urls: Iterable, allowed_types: Optional[Set[str]] = None) -> bool:
    """O(N_urls) 轻量悬停检测：不递归遍历目录，避免拖放大文件夹悬停时卡死主线程。"""
    allowed = allowed_types or {"image", "video"}
    for u in urls:
        if not u.isLocalFile():
            continue
        p = Path(u.toLocalFile())
        if p.is_dir():
            return True
        if p.is_file() and classify_media(str(p)) in allowed:
            return True
    return False


def extract_dropped_media(
    urls: Iterable,
    allowed_types: Optional[Set[str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[str]:
    """从 Qt 拖放 URLs 或路径字符串中提取符合媒体类型的文件列表（支持目录递归与取消）。"""
    allowed = allowed_types or {"image", "video"}
    found: List[str] = []
    seen: Set[str] = set()

    def _add(p: Path) -> None:
        s = str(p)
        if s not in seen and classify_media(s) in allowed:
            seen.add(s)
            found.append(s)

    for u in urls:
        if cancel_event and cancel_event.is_set():
            break
        if isinstance(u, (str, Path)):
            p = Path(u)
        elif hasattr(u, "isLocalFile") and u.isLocalFile():
            p = Path(u.toLocalFile())
        else:
            continue
        if p.is_file():
            _add(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if cancel_event and cancel_event.is_set():
                    break
                if child.is_file():
                    _add(child)
    return found


class AsyncMediaScanWorker(QThread):
    """后台异步扫描拖入的大批量文件/文件夹，避免阻塞 GUI 主线程。"""

    filesReady = Signal(list)

    def __init__(self, local_paths: List[str], allowed_types: Optional[Set[str]] = None) -> None:
        super().__init__()
        self._paths = list(local_paths)
        self._allowed = allowed_types or {"image", "video"}
        self.cancel_event = threading.Event()

    def run(self) -> None:
        files = extract_dropped_media(self._paths, self._allowed, cancel_event=self.cancel_event)
        if not self.cancel_event.is_set() and files:
            self.filesReady.emit(files)


class DropListWidget(QListWidget):
    """支持直接拖动文件/文件夹进框内的待处理列表控件（带空态提示、悬停高亮与大目录后台扫描）。"""

    filesDropped = Signal(list)

    def __init__(
        self,
        allowed_types: Set[str],
        empty_hint: str = "将文件或文件夹拖入此处添加",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._allowed = allowed_types
        self._empty_hint = empty_hint
        self._drag_hover = False
        self._scan_workers: List[AsyncMediaScanWorker] = []
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and has_droppable_urls(event.mimeData().urls(), self._allowed):
            self._drag_hover = True
            self.viewport().update()
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drag_hover = False
        self.viewport().update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_hover = False
        self.viewport().update()
        local_paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if not local_paths:
            return
        has_dir = any(Path(p).is_dir() for p in local_paths)
        if not has_dir and len(local_paths) <= 64:
            files = extract_dropped_media(local_paths, self._allowed)
            if files:
                self.filesDropped.emit(files)
                event.acceptProposedAction()
            return

        # 包含文件夹或大批量文件时交由后台线程扫描，主界面保持流畅响应
        worker = AsyncMediaScanWorker(local_paths, self._allowed)
        self._scan_workers.append(worker)
        worker.filesReady.connect(self.filesDropped.emit)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()
        event.acceptProposedAction()

    def _cleanup_worker(self, worker: AsyncMediaScanWorker) -> None:
        if worker in self._scan_workers:
            self._scan_workers.remove(worker)
        worker.deleteLater()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        dark = is_dark_theme()
        if self._drag_hover:
            p.fillRect(self.viewport().rect(), QColor(59, 130, 246, 36))
            p.setPen(QPen(QColor("#3B82F6"), 1.6, Qt.PenStyle.DashLine))
            p.drawRoundedRect(self.viewport().rect().adjusted(4, 4, -4, -4), 8, 8)
            p.setPen(QColor("#E4E4E7" if dark else "#18181B"))
            p.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.DemiBold))
            p.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, tr_text("松开以添加到列表"))
        elif self.count() == 0:
            p.setPen(QPen(QColor("#2E2E36" if dark else "#D4D4D8"), 1.0, Qt.PenStyle.DashLine))
            p.drawRoundedRect(self.viewport().rect().adjusted(10, 10, -10, -10), 8, 8)
            p.setPen(QColor("#71717A"))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, tr_text(self._empty_hint))
