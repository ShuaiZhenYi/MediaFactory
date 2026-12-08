"""通用文件/文件夹拖放辅助工具与支持框内拖拽的列表控件。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Set

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDragLeaveEvent, QDropEvent, QFont, QPainter, QPen
from PySide6.QtWidgets import QListWidget, QWidget

from core.media_info import classify_media
from .i18n import tr_text
from .styles import is_dark_theme


def extract_dropped_media(urls: Iterable, allowed_types: Optional[Set[str]] = None) -> List[str]:
    """从 Qt 拖放 URLs 中提取符合媒体类型的文件列表（自动展开拖入的文件夹一层/递归）。"""
    allowed = allowed_types or {"image", "video"}
    found: List[str] = []
    seen: Set[str] = set()

    def _add(p: Path) -> None:
        s = str(p)
        if s not in seen and classify_media(s) in allowed:
            seen.add(s)
            found.append(s)

    for u in urls:
        if not u.isLocalFile():
            continue
        p = Path(u.toLocalFile())
        if p.is_file():
            _add(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file():
                    _add(child)
    return found


class DropListWidget(QListWidget):
    """支持直接拖动文件/文件夹进框内的待处理列表控件（带空态提示与悬停高亮反馈）。"""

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
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            files = extract_dropped_media(event.mimeData().urls(), self._allowed)
            if files:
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
        files = extract_dropped_media(event.mimeData().urls(), self._allowed)
        if files:
            self.filesDropped.emit(files)
            event.acceptProposedAction()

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
