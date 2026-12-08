"""可视化「原画幅 vs 已裁剪不完整画幅」交互定位器。

典型场景：原本是 1080×720 的广角视频，被提前裁切成了 720×720 的不完整画面，但仍需去除原镜头畸变。
用户只需填入原始完整尺寸（如 1080×720），并在框内用鼠标拖动代表当前 720×720 的蓝色矩形到它原本所在的位置，
组件即实时精确换算出真实光学参数：
  cx_norm = (orig_w / 2 - offset_x) / cur_w
  cy_norm = (orig_h / 2 - offset_y) / cur_h
  focal_scale = max(orig_w, orig_h) / max(cur_w, cur_h)
"""

from __future__ import annotations

from typing import Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .styles import is_dark_theme


class CropOriginWidget(QWidget):
    """在代表原始完整画幅的大框内，鼠标拖动代表当前裁剪画幅的蓝框。"""

    # 发射 (offset_x, offset_y, cx_norm, cy_norm, focal_scale)
    placementChanged = Signal(float, float, float, float, float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.setMaximumHeight(160)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._orig_w: float = 1280.0
        self._orig_h: float = 720.0
        self._cur_w: float = 720.0
        self._cur_h: float = 720.0
        self._off_x: float = 280.0
        self._off_y: float = 0.0

        self._dragging = False
        self._drag_start_mouse = QPointF()
        self._drag_start_off = (0.0, 0.0)

    def set_geometry_spec(
        self,
        orig_w: int,
        orig_h: int,
        cur_w: int,
        cur_h: int,
        off_x: Optional[float] = None,
        off_y: Optional[float] = None,
        emit: bool = False,
    ) -> None:
        self._cur_w = max(16.0, float(cur_w))
        self._cur_h = max(16.0, float(cur_h))
        # 原画幅不得小于当前已裁剪画幅
        self._orig_w = max(self._cur_w, float(orig_w))
        self._orig_h = max(self._cur_h, float(orig_h))

        if off_x is None:
            self._off_x = (self._orig_w - self._cur_w) * 0.5
        else:
            self._off_x = max(0.0, min(self._orig_w - self._cur_w, float(off_x)))
        if off_y is None:
            self._off_y = (self._orig_h - self._cur_h) * 0.5
        else:
            self._off_y = max(0.0, min(self._orig_h - self._cur_h, float(off_y)))

        self.update()
        if emit:
            self._emit_params()

    def get_optical_params(self) -> Tuple[float, float, float]:
        """根据当前蓝框在原大画幅里的像素位置，严格计算相机主点偏移与等效焦距倍率。"""
        cx_norm = (self._orig_w * 0.5 - self._off_x) / self._cur_w
        cy_norm = (self._orig_h * 0.5 - self._off_y) / self._cur_h
        focal_scale = max(self._orig_w, self._orig_h) / max(self._cur_w, self._cur_h)
        return cx_norm, cy_norm, focal_scale

    def set_from_optical_center(self, cx_norm: float, cy_norm: float) -> None:
        """从联合自动诊断估出的 (cx_norm, cy_norm) 反向同步蓝框在原画幅里的位置。"""
        ox = self._orig_w * 0.5 - cx_norm * self._cur_w
        oy = self._orig_h * 0.5 - cy_norm * self._cur_h
        self._off_x = max(0.0, min(self._orig_w - self._cur_w, ox))
        self._off_y = max(0.0, min(self._orig_h - self._cur_h, oy))
        self.update()

    def _emit_params(self) -> None:
        cx, cy, fsc = self.get_optical_params()
        self.placementChanged.emit(self._off_x, self._off_y, cx, cy, fsc)

    def _outer_rect(self) -> Tuple[QRectF, float]:
        pad = 14.0
        aw = max(10.0, self.width() - pad * 2)
        ah = max(10.0, self.height() - pad * 2 - 14)
        scale = min(aw / self._orig_w, ah / self._orig_h)
        dw, dh = self._orig_w * scale, self._orig_h * scale
        ox = (self.width() - dw) * 0.5
        oy = (self.height() - 14 - dh) * 0.5
        return QRectF(ox, oy, dw, dh), scale

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_start_mouse = event.position()
            self._drag_start_off = (self._off_x, self._off_y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        _, scale = self._outer_rect()
        if scale <= 1e-6:
            return
        dx = (event.position().x() - self._drag_start_mouse.x()) / scale
        dy = (event.position().y() - self._drag_start_mouse.y()) / scale
        self._off_x = max(0.0, min(self._orig_w - self._cur_w, self._drag_start_off[0] + dx))
        self._off_y = max(0.0, min(self._orig_h - self._cur_h, self._drag_start_off[1] + dy))
        self.update()
        self._emit_params()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def paintEvent(self, event) -> None:
        dark = is_dark_theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#121215" if dark else "#FAFAFB"))
        p.setPen(QPen(QColor("#2B2B33" if dark else "#E4E4E7"), 1.0))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)

        outer, scale = self._outer_rect()

        # 原始完整画幅（虚线大框）
        p.setBrush(QColor("#1C1C21" if dark else "#ECECEF"))
        p.setPen(QPen(QColor("#52525B" if dark else "#A1A1AA"), 1.2, Qt.PenStyle.DashLine))
        p.drawRect(outer)

        # 当前手头的不完整裁剪画幅（蓝色半透明可拖拽块）
        crop_r = QRectF(
            outer.left() + self._off_x * scale,
            outer.top() + self._off_y * scale,
            self._cur_w * scale,
            self._cur_h * scale,
        )
        p.setBrush(QColor(59, 130, 246, 95 if dark else 70))
        p.setPen(QPen(QColor("#3B82F6" if dark else "#2563EB"), 2.2))
        p.drawRect(crop_r)

        p.setPen(QColor("#EFF6FF" if dark else "#1E3A8A"))
        p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
        p.drawText(crop_r, Qt.AlignmentFlag.AlignCenter, f"当前画幅\n{int(self._cur_w)}×{int(self._cur_h)}")

        # 原镜头真实光心（大框正中心红十字圆点）
        center = outer.center()
        p.setPen(QPen(QColor("#F87171" if dark else "#DC2626"), 2.0))
        p.setBrush(QColor("#EF4444"))
        p.drawEllipse(center, 4.5, 4.5)
        p.drawLine(QPointF(center.x() - 8, center.y()), QPointF(center.x() + 8, center.y()))
        p.drawLine(QPointF(center.x(), center.y() - 8), QPointF(center.x(), center.y() + 8))

        # 底部状态文字
        p.setPen(QColor("#94A3B8" if dark else "#475569"))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        info = f"原完整画幅 {int(self._orig_w)}×{int(self._orig_h)}（红点=原镜头中心） · 拖动蓝框定位 · 偏移({int(self._off_x)}, {int(self._off_y)})"
        p.drawText(QRectF(4, self.height() - 18, self.width() - 8, 16), Qt.AlignmentFlag.AlignCenter, info)
