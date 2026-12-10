"""专业交互式视觉画布组件（全画布支持 0.5x~10x 光标中心滚轮缩放、右键平移、双击复位与框内拖放）。

包含三种专业画布：
1. QuadSelectCanvas：四点透视选点画布（4x 像素级放大镜 + 光标缩放平移 + 框内拖放）
2. CompareCanvas：左右滑杆前后对比画布（光标缩放平移 + 弯曲参考线 + 可选可拖拽偏心镜头光心准星 + 框内拖放）
3. SubjectTrackCanvas：人物/物品跟随剪切框选画布（光标缩放平移 + 绿框锁定 + 蓝虚线输出画幅预览 + 框内拖放）
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from .drop_helpers import dispatch_dropped_urls, has_droppable_urls
from .i18n import tr_text


def bgr_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    """将 OpenCV BGR numpy 数组零拷贝安全转换为 QPixmap。"""
    if img_bgr is None or img_bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def _draw_drop_overlay(p: QPainter, rect: QRectF, active: bool, empty_text: str, is_empty: bool) -> None:
    if active:
        p.fillRect(rect, QColor(37, 99, 235, 58))
        p.setPen(QPen(QColor("#38BDF8"), 3.0, Qt.PenStyle.DashLine))
        p.drawRoundedRect(rect.adjusted(8, 8, -8, -8), 10, 10)
        p.setPen(QColor("#FFFFFF"))
        p.setFont(QFont("Microsoft YaHei UI", 13, QFont.Weight.Bold))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "📥 松开鼠标，直接载入此画布")
    elif is_empty:
        p.setPen(QPen(QColor("#475569"), 2.0, Qt.PenStyle.DashLine))
        p.drawRoundedRect(rect.adjusted(20, 20, -20, -20), 10, 10)
        p.setPen(QColor("#CBD5E1"))
        p.setFont(QFont("Microsoft YaHei UI", 12))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, empty_text)


def _apply_cursor_zoom(
    old_zoom: float,
    old_pan: QPointF,
    widget_w: int,
    widget_h: int,
    cursor_pos: QPointF,
    delta_y: int,
    min_z: float = 0.5,
    max_z: float = 10.0,
) -> Tuple[float, QPointF]:
    """以鼠标光标所在位置为锚点平滑缩放，防止放大细节时画面跑偏。"""
    factor = 1.18 if delta_y > 0 else 1.0 / 1.18
    new_zoom = max(min_z, min(max_z, old_zoom * factor))
    actual_ratio = new_zoom / max(1e-6, old_zoom)
    center = QPointF(widget_w * 0.5, widget_h * 0.5)
    rel = cursor_pos - center
    new_pan = rel - (rel - old_pan) * actual_ratio
    return new_zoom, new_pan


class QuadSelectCanvas(QWidget):
    """四点透视矫正交互画布（4x 放大镜 + 光标滚轮缩放平移 + 框内拖放）。"""

    pointsChanged = Signal(object)
    filesDropped = Signal(list)

    POINT_LABELS = ["1 左上", "2 右上", "3 右下", "4 左下"]
    POINT_COLORS = [
        QColor("#EF4444"),
        QColor("#2563EB"),
        QColor("#16A34A"),
        QColor("#EA580C"),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self._img_bgr: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._points: np.ndarray = np.zeros((4, 2), dtype=np.float32)
        self._has_points = False
        self._drag_hover = False

        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._active_idx: int = -1
        self._hover_idx: int = -1
        self._panning = False
        self._pan_start = QPointF()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and has_droppable_urls(event.mimeData().urls()):
            self._drag_hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drag_hover = False
        self.update()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_hover = False
        self.update()
        if dispatch_dropped_urls(self, event.mimeData().urls(), None, self.filesDropped.emit):
            event.acceptProposedAction()

    def set_image(self, img_bgr: np.ndarray, initial_points: Optional[Sequence[Sequence[float]]] = None) -> None:
        self._img_bgr = img_bgr
        self._pixmap = bgr_to_qpixmap(img_bgr)
        h, w = img_bgr.shape[:2]
        if initial_points is not None:
            self._points = np.asarray(initial_points, dtype=np.float32).reshape(4, 2)
        else:
            mx, my = w * 0.12, h * 0.12
            self._points = np.array([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]], dtype=np.float32)
        self._has_points = True
        self.reset_view()
        self.pointsChanged.emit(self._points.copy())

    def set_points(self, pts: Sequence[Sequence[float]], emit: bool = True) -> None:
        self._points = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        self._has_points = True
        self.update()
        if emit:
            self.pointsChanged.emit(self._points.copy())

    def get_points(self) -> np.ndarray:
        return self._points.copy()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def _compute_image_rect(self) -> Tuple[QRectF, float]:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(), 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = max(1, self.width() - 20), max(1, self.height() - 20)
        base_scale = min(ww / pw, wh / ph)
        scale = base_scale * self._zoom
        dw, dh = pw * scale, ph * scale
        ox = (self.width() - dw) * 0.5 + self._pan.x()
        oy = (self.height() - dh) * 0.5 + self._pan.y()
        return QRectF(ox, oy, dw, dh), scale

    def _img_to_widget(self, pt: Tuple[float, float]) -> QPointF:
        rect, scale = self._compute_image_rect()
        return QPointF(rect.left() + pt[0] * scale, rect.top() + pt[1] * scale)

    def _widget_to_img(self, pos: QPointF) -> Tuple[float, float]:
        rect, scale = self._compute_image_rect()
        if self._pixmap is None or scale <= 1e-6:
            return 0.0, 0.0
        x = (pos.x() - rect.left()) / scale
        y = (pos.y() - rect.top()) / scale
        x = max(0.0, min(float(self._pixmap.width() - 1), x))
        y = max(0.0, min(float(self._pixmap.height() - 1), y))
        return x, y

    def _hit_test_handle(self, pos: QPointF) -> int:
        if not self._has_points:
            return -1
        best_i = -1
        best_d = 18.0
        for i in range(4):
            wp = self._img_to_widget((float(self._points[i, 0]), float(self._points[i, 1])))
            d = ((wp.x() - pos.x()) ** 2 + (wp.y() - pos.y()) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_test_handle(pos)
            if idx >= 0:
                self._active_idx = idx
                self.setCursor(Qt.CursorShape.CrossCursor)
                self.update()
                return
            ix, iy = self._widget_to_img(pos)
            dists = np.linalg.norm(self._points - np.array([ix, iy], dtype=np.float32), axis=1)
            nearest = int(np.argmin(dists))
            self._active_idx = nearest
            self._points[nearest] = [ix, iy]
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.pointsChanged.emit(self._points.copy())
            self.update()
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._panning = True
            self._pan_start = pos - self._pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position()
        if self._panning:
            self._pan = pos - self._pan_start
            self.update()
            return
        if self._active_idx >= 0:
            ix, iy = self._widget_to_img(pos)
            self._points[self._active_idx] = [ix, iy]
            self.pointsChanged.emit(self._points.copy())
            self.update()
            return
        h_idx = self._hit_test_handle(pos)
        if h_idx != self._hover_idx:
            self._hover_idx = h_idx
            self.setCursor(Qt.CursorShape.PointingHandCursor if h_idx >= 0 else Qt.CursorShape.CrossCursor)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._active_idx >= 0:
            self._active_idx = -1
            self.setCursor(Qt.CursorShape.CrossCursor)
            self.update()
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        self._zoom, self._pan = _apply_cursor_zoom(
            self._zoom, self._pan, self.width(), self.height(),
            event.position(), event.angleDelta().y(),
        )
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#0D0D0F"))

        if self._pixmap is None or self._pixmap.isNull():
            _draw_drop_overlay(
                p, QRectF(self.rect()), self._drag_hover,
                tr_text("将图片或视频拖入此处，或点击上方「选择文件」"), True
            )
            return

        rect, _ = self._compute_image_rect()
        p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        if self._has_points:
            w_pts = [self._img_to_widget((float(pt[0]), float(pt[1]))) for pt in self._points]
            poly = QPolygonF(w_pts)

            mask_path = QPainterPath()
            mask_path.addRect(rect)
            inner_path = QPainterPath()
            inner_path.addPolygon(poly)
            inner_path.closeSubpath()
            p.fillPath(mask_path.subtracted(inner_path), QColor(0, 0, 0, 115))

            p.setPen(QPen(QColor("#38BDF8"), 2.2))
            p.drawPolygon(poly)

            grid_pen = QPen(QColor(56, 189, 248, 125), 1.0, Qt.PenStyle.DashLine)
            p.setPen(grid_pen)
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                top = w_pts[0] * (1 - frac) + w_pts[1] * frac
                bot = w_pts[3] * (1 - frac) + w_pts[2] * frac
                p.drawLine(top, bot)
                left = w_pts[0] * (1 - frac) + w_pts[3] * frac
                right = w_pts[1] * (1 - frac) + w_pts[2] * frac
                p.drawLine(left, right)

            font = QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold)
            p.setFont(font)
            for i, wp in enumerate(w_pts):
                is_active = i == self._active_idx or i == self._hover_idx
                radius = 10.0 if is_active else 8.0
                col = self.POINT_COLORS[i]
                p.setPen(QPen(QColor("#FFFFFF"), 2.2))
                p.setBrush(QBrush(col))
                p.drawEllipse(wp, radius, radius)

                tag_rect = QRectF(wp.x() + 11, wp.y() - 12, 52, 20)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(15, 23, 42, 195))
                p.drawRoundedRect(tag_rect, 4, 4)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, self.POINT_LABELS[i])

            if self._active_idx >= 0 and self._img_bgr is not None:
                self._draw_loupe(p, self._active_idx)

            hint_rect = QRectF(10, self.height() - 28, min(480, self.width() - 20), 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 23, 42, 185))
            p.drawRoundedRect(hint_rect, 4, 4)
            p.setPen(QColor("#E2E8F0"))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(
                hint_rect, Qt.AlignmentFlag.AlignCenter,
                f"🔍 {int(round(self._zoom * 100))}% · 拖动角点对准边角 · 滚轮缩放 · 右键平移 · 双击复位"
            )

        if self._drag_hover:
            _draw_drop_overlay(p, QRectF(self.rect()), True, "", False)

    def _draw_loupe(self, p: QPainter, idx: int) -> None:
        if self._img_bgr is None:
            return
        ih, iw = self._img_bgr.shape[:2]
        cx = int(round(self._points[idx, 0]))
        cy = int(round(self._points[idx, 1]))
        half = 24
        loupe_size = 156

        wp = self._img_to_widget((cx, cy))
        lx = self.width() - loupe_size - 16 if wp.x() < self.width() * 0.5 else 16
        ly = 16

        x1, y1 = cx - half, cy - half
        x2, y2 = cx + half + 1, cy + half + 1
        patch = np.full((2 * half + 1, 2 * half + 1, 3), 30, dtype=np.uint8)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(iw, x2), min(ih, y2)
        if sx2 > sx1 and sy2 > sy1:
            patch[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = self._img_bgr[sy1:sy2, sx1:sx2]

        pm = bgr_to_qpixmap(patch)
        target = QRectF(lx, ly, loupe_size, loupe_size)

        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(target, 10, 10)
        p.setClipPath(clip)
        p.drawPixmap(target, pm, QRectF(pm.rect()))

        mid_x = lx + loupe_size * 0.5
        mid_y = ly + loupe_size * 0.5
        p.setPen(QPen(QColor("#FACC15"), 1.5))
        p.drawLine(QPointF(lx, mid_y), QPointF(lx + loupe_size, mid_y))
        p.drawLine(QPointF(mid_x, ly), QPointF(mid_x, ly + loupe_size))
        p.setPen(QPen(self.POINT_COLORS[idx], 2.0))
        p.drawEllipse(QPointF(mid_x, mid_y), 5, 5)
        p.restore()

        p.setPen(QPen(QColor("#38BDF8"), 2.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(target, 10, 10)

        coord_rect = QRectF(lx, ly + loupe_size + 4, loupe_size, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 23, 42, 210))
        p.drawRoundedRect(coord_rect, 4, 4)
        p.setPen(QColor("#F8FAFC"))
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.drawText(coord_rect, Qt.AlignmentFlag.AlignCenter, f"{self.POINT_LABELS[idx]} ({cx}, {cy})")


class CompareCanvas(QWidget):
    """左右滑杆前后对比画布（全面支持 0.5x~10x 光标中心滚轮缩放、右键平移、双击复位与偏心光心拖拽）。"""

    filesDropped = Signal(list)
    opticalCenterChanged = Signal(float, float)  # (cx_norm, cy_norm)
    userLinesChanged = Signal(list)  # List[List[Tuple[float, float]]] 原图预览坐标系下的标定折线
    curveToggled = Signal(int)  # 用户点击切换第 i 条检测参考线的启用/剔除状态

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self._orig_pm: Optional[QPixmap] = None
        self._proc_pm: Optional[QPixmap] = None
        self._orig_size: Tuple[int, int] = (1, 1)
        self._split_ratio: float = 0.5
        self._dragging_split = False
        self._dragging_center = False
        self._drag_hover = False
        self._curves: List[np.ndarray] = []
        self._curve_active: List[bool] = []
        self._hover_curve_idx: int = -1
        self._show_curves: bool = True
        self._show_grid: bool = True
        self._left_label: str = "矫正前 · 原图"
        self._right_label: str = "矫正后 · 去畸变"

        self._zoom: float = 1.0
        self._pan: QPointF = QPointF(0.0, 0.0)
        self._panning: bool = False
        self._pan_start: QPointF = QPointF()

        self._show_optical_center: bool = False
        self._cx_norm: float = 0.5
        self._cy_norm: float = 0.5

        # 交互式画线精准标定模式（每 3 点自动成一条待拉直参考弧线）
        self._line_cal_mode: bool = False
        self._user_lines: List[List[Tuple[float, float]]] = []
        self._cur_line_pts: List[Tuple[float, float]] = []

    def set_line_calibration_mode(self, enabled: bool) -> None:
        self._line_cal_mode = bool(enabled)
        if not enabled and len(self._cur_line_pts) < 3:
            self._cur_line_pts.clear()
        if enabled:
            # 开启画线时把对比线推到最右，方便直接在完整原图上沿弯曲边点选！
            self._split_ratio = 0.96
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self._split_ratio = 0.5
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def clear_user_lines(self) -> None:
        self._user_lines.clear()
        self._cur_line_pts.clear()
        self.userLinesChanged.emit([])
        self.update()

    def undo_user_line(self) -> None:
        if self._cur_line_pts:
            self._cur_line_pts.pop()
        elif self._user_lines:
            self._user_lines.pop()
            self.userLinesChanged.emit([list(ln) for ln in self._user_lines])
        self.update()

    def set_labels(self, left_text: str, right_text: str) -> None:
        self._left_label = left_text
        self._right_label = right_text
        self.update()

    def set_optical_center(self, visible: bool, cx_norm: float = 0.5, cy_norm: float = 0.5) -> None:
        self._show_optical_center = visible
        self._cx_norm = cx_norm
        self._cy_norm = cy_norm
        self.update()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and has_droppable_urls(event.mimeData().urls()):
            self._drag_hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drag_hover = False
        self.update()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_hover = False
        self.update()
        if dispatch_dropped_urls(self, event.mimeData().urls(), None, self.filesDropped.emit):
            event.acceptProposedAction()

    def set_images(self, orig_bgr: np.ndarray, proc_bgr: Optional[np.ndarray] = None, reset_zoom: bool = False) -> None:
        self._orig_size = (orig_bgr.shape[1], orig_bgr.shape[0])
        self._orig_pm = bgr_to_qpixmap(orig_bgr)
        self._proc_pm = bgr_to_qpixmap(proc_bgr) if proc_bgr is not None else self._orig_pm
        if reset_zoom:
            self.reset_view()
        else:
            self.update()

    def set_processed_image(self, proc_bgr: np.ndarray) -> None:
        self._proc_pm = bgr_to_qpixmap(proc_bgr)
        self.update()

    def set_detected_curves(
        self,
        curves: List[np.ndarray],
        active_mask: Optional[List[bool]] = None,
    ) -> None:
        self._curves = curves or []
        if active_mask is not None and len(active_mask) == len(self._curves):
            self._curve_active = [bool(x) for x in active_mask]
        else:
            self._curve_active = [True] * len(self._curves)
        self._hover_curve_idx = -1
        self.update()

    @staticmethod
    def _dist_point_to_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        vx, vy = x2 - x1, y2 - y1
        l2 = vx * vx + vy * vy
        if l2 < 1e-6:
            return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
        t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
        proj_x = x1 + t * vx
        proj_y = y1 + t * vy
        return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5

    def _hit_test_curve(self, pos: QPointF, rect: QRectF) -> int:
        if not self._show_curves or not self._curves or rect.width() <= 1 or rect.height() <= 1:
            return -1
        lb, rb = self._visible_split_bounds(rect)
        split_x = lb + (rb - lb) * self._split_ratio
        if abs(pos.x() - split_x) < 14.0 or pos.x() > split_x:
            return -1
        sx = rect.width() / max(1, self._orig_size[0])
        sy = rect.height() / max(1, self._orig_size[1])
        best_idx = -1
        best_dist = 9.0
        px, py = float(pos.x()), float(pos.y())
        for idx, curve in enumerate(self._curves):
            if len(curve) < 2:
                continue
            pts_w = [
                (rect.left() + float(pt[0]) * sx, rect.top() + float(pt[1]) * sy)
                for pt in curve
            ]
            for a, b in zip(pts_w[:-1], pts_w[1:]):
                d = self._dist_point_to_seg(px, py, a[0], a[1], b[0], b[1])
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
        return best_idx

    def set_overlays(self, show_curves: bool, show_grid: bool) -> None:
        self._show_curves = show_curves
        self._show_grid = show_grid
        self.update()

    def _compute_rect(self) -> QRectF:
        if self._orig_pm is None or self._orig_pm.isNull():
            return QRectF()
        pw, ph = self._orig_pm.width(), self._orig_pm.height()
        ww, wh = max(1, self.width() - 20), max(1, self.height() - 20)
        base_scale = min(ww / pw, wh / ph)
        scale = base_scale * self._zoom
        dw, dh = pw * scale, ph * scale
        ox = (self.width() - dw) * 0.5 + self._pan.x()
        oy = (self.height() - dh) * 0.5 + self._pan.y()
        return QRectF(ox, oy, dw, dh)

    def _optical_center_widget_pos(self, rect: QRectF) -> QPointF:
        return QPointF(rect.left() + rect.width() * self._cx_norm, rect.top() + rect.height() * self._cy_norm)

    def _visible_split_bounds(self, rect: QRectF) -> Tuple[float, float]:
        left_b = max(10.0, rect.left())
        right_b = min(float(self.width() - 10), rect.right())
        if right_b <= left_b + 20:
            return 10.0, float(max(30, self.width() - 10))
        return left_b, right_b

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._orig_pm is None:
            return
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self._pan_start = pos - self._pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            rect = self._compute_rect()
            if self._line_cal_mode and rect.width() > 1 and rect.height() > 1:
                ix = max(0.0, min(float(self._orig_size[0] - 1), (pos.x() - rect.left()) * self._orig_size[0] / rect.width()))
                iy = max(0.0, min(float(self._orig_size[1] - 1), (pos.y() - rect.top()) * self._orig_size[1] / rect.height()))
                self._cur_line_pts.append((ix, iy))
                if len(self._cur_line_pts) >= 3:
                    self._user_lines.append(list(self._cur_line_pts))
                    self._cur_line_pts.clear()
                    self.userLinesChanged.emit([list(ln) for ln in self._user_lines])
                self.update()
                return

            if self._show_optical_center:
                oc = self._optical_center_widget_pos(rect)
                if ((oc.x() - pos.x()) ** 2 + (oc.y() - pos.y()) ** 2) ** 0.5 < 18.0:
                    self._dragging_center = True
                    self.setCursor(Qt.CursorShape.CrossCursor)
                    return

            hit_c = self._hit_test_curve(pos, rect)
            if hit_c >= 0:
                if 0 <= hit_c < len(self._curve_active):
                    self._curve_active[hit_c] = not self._curve_active[hit_c]
                self.update()
                self.curveToggled.emit(hit_c)
                return

            self._dragging_split = True
            self._update_split(pos.x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._orig_pm is None:
            return
        pos = event.position()
        if self._panning:
            self._pan = pos - self._pan_start
            self.update()
            return
        if self._dragging_center:
            rect = self._compute_rect()
            if rect.width() > 1 and rect.height() > 1:
                cx = max(-1.0, min(2.0, (pos.x() - rect.left()) / rect.width()))
                cy = max(-1.0, min(2.0, (pos.y() - rect.top()) / rect.height()))
                self._cx_norm, self._cy_norm = cx, cy
                self.opticalCenterChanged.emit(cx, cy)
                self.update()
            return
        if self._dragging_split:
            self._update_split(pos.x())
            return

        rect = self._compute_rect()
        if self._show_optical_center:
            oc = self._optical_center_widget_pos(rect)
            if ((oc.x() - pos.x()) ** 2 + (oc.y() - pos.y()) ** 2) ** 0.5 < 18.0:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return

        lb, rb = self._visible_split_bounds(rect)
        split_x = lb + (rb - lb) * self._split_ratio
        if abs(pos.x() - split_x) < 14:
            if self._hover_curve_idx != -1:
                self._hover_curve_idx = -1
                self.update()
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            hit_c = -1 if self._line_cal_mode else self._hit_test_curve(pos, rect)
            if hit_c != self._hover_curve_idx:
                self._hover_curve_idx = hit_c
                self.update()
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit_c >= 0 else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_split = False
        self._dragging_center = False
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._orig_pm is None:
            return
        self._zoom, self._pan = _apply_cursor_zoom(
            self._zoom, self._pan, self.width(), self.height(),
            event.position(), event.angleDelta().y(),
        )
        self.update()

    def _update_split(self, x: float) -> None:
        rect = self._compute_rect()
        lb, rb = self._visible_split_bounds(rect)
        if rb > lb + 1:
            self._split_ratio = max(0.02, min(0.98, (x - lb) / (rb - lb)))
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # 放大超过 2.5x 时保留清晰像素边界方便检查噪点与细节，低倍率平滑抗锯齿
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.5)
        p.fillRect(self.rect(), QColor("#0D0D0F"))

        if self._orig_pm is None or self._orig_pm.isNull():
            _draw_drop_overlay(
                p, QRectF(self.rect()), self._drag_hover,
                tr_text("将图片或视频拖入此处（滚轮可放大至 1000% 检视细节）"), True
            )
            return

        rect = self._compute_rect()
        lb, rb = self._visible_split_bounds(rect)
        split_x = lb + (rb - lb) * self._split_ratio

        # 右侧：处理后图
        if self._proc_pm is not None and not self._proc_pm.isNull():
            p.drawPixmap(rect, self._proc_pm, QRectF(self._proc_pm.rect()))

        # 左侧：原图（按 split_x 裁剪）
        p.save()
        p.setClipRect(QRectF(0, 0, split_x, self.height()))
        p.drawPixmap(rect, self._orig_pm, QRectF(self._orig_pm.rect()))

        if self._show_curves and self._curves:
            sx = rect.width() / max(1, self._orig_size[0])
            sy = rect.height() / max(1, self._orig_size[1])
            for idx, curve in enumerate(self._curves):
                if len(curve) < 2:
                    continue
                is_act = self._curve_active[idx] if idx < len(self._curve_active) else True
                is_hov = idx == self._hover_curve_idx
                if is_act:
                    color = QColor("#34D399") if is_hov else QColor("#10B981")
                    pen = QPen(color, 3.0 if is_hov else 2.2)
                else:
                    color = QColor("#F59E0B") if is_hov else QColor(180, 180, 190, 120)
                    pen = QPen(color, 2.4 if is_hov else 1.4, Qt.PenStyle.DashLine)
                p.setPen(pen)
                path = QPainterPath()
                path.moveTo(rect.left() + float(curve[0, 0]) * sx, rect.top() + float(curve[0, 1]) * sy)
                for pt in curve[1:]:
                    path.lineTo(rect.left() + float(pt[0]) * sx, rect.top() + float(pt[1]) * sy)
                p.drawPath(path)
        p.restore()

        if self._show_grid:
            p.setPen(QPen(QColor(255, 255, 255, 75), 1.0, Qt.PenStyle.DotLine))
            for k in range(1, 6):
                gx = rect.left() + rect.width() * (k / 6.0)
                gy = rect.top() + rect.height() * (k / 6.0)
                p.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
                p.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))

        # 偏心镜头光心准星（已裁剪素材去畸变时可视化显示与拖拽）
        if self._show_optical_center:
            oc = self._optical_center_widget_pos(rect)
            # 限制绘制位置在视野可见边界内以便提示画外光心方向
            vis_x = max(18.0, min(float(self.width() - 18), oc.x()))
            vis_y = max(18.0, min(float(self.height() - 18), oc.y()))
            is_outside = (abs(vis_x - oc.x()) > 2.0 or abs(vis_y - oc.y()) > 2.0)
            pt_draw = QPointF(vis_x, vis_y)

            p.setPen(QPen(QColor("#F97316"), 2.2))
            p.setBrush(QColor(249, 115, 22, 60))
            p.drawEllipse(pt_draw, 11, 11)
            p.drawLine(QPointF(pt_draw.x() - 16, pt_draw.y()), QPointF(pt_draw.x() + 16, pt_draw.y()))
            p.drawLine(QPointF(pt_draw.x(), pt_draw.y() - 16), QPointF(pt_draw.x(), pt_draw.y() + 16))

            tag_txt = f"⊕ 光心({self._cx_norm:.2f},{self._cy_norm:.2f})" + (" [画外]" if is_outside else "")
            tr = QRectF(min(self.width() - 150, pt_draw.x() + 14), max(8, pt_draw.y() - 12), 144, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(194, 65, 12, 220))
            p.drawRoundedRect(tr, 4, 4)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            p.drawText(tr, Qt.AlignmentFlag.AlignCenter, tag_txt)

        # 绘制用户手动画出的精准标定直线（亮绿实线 + 3 点锚标）
        if self._user_lines or self._cur_line_pts:
            sx = rect.width() / max(1, self._orig_size[0])
            sy = rect.height() / max(1, self._orig_size[1])
            for ln in self._user_lines:
                wpts = [QPointF(rect.left() + x * sx, rect.top() + y * sy) for x, y in ln]
                p.setPen(QPen(QColor("#22C55E"), 2.4))
                for a, b in zip(wpts[:-1], wpts[1:]):
                    p.drawLine(a, b)
                p.setBrush(QColor("#22C55E"))
                p.setPen(QPen(QColor("#FFFFFF"), 1.6))
                for wp in wpts:
                    p.drawEllipse(wp, 5, 5)
            if self._cur_line_pts:
                wpts = [QPointF(rect.left() + x * sx, rect.top() + y * sy) for x, y in self._cur_line_pts]
                p.setPen(QPen(QColor("#FACC15"), 2.0, Qt.PenStyle.DashLine))
                for a, b in zip(wpts[:-1], wpts[1:]):
                    p.drawLine(a, b)
                p.setBrush(QColor("#FACC15"))
                p.setPen(QPen(QColor("#111827"), 1.5))
                for wp in wpts:
                    p.drawEllipse(wp, 5.5, 5.5)

        # 中央分割线与极简专业拖拽手柄
        top_y = max(6.0, rect.top())
        bot_y = min(float(self.height() - 6), rect.bottom())
        p.setPen(QPen(QColor(255, 255, 255, 195), 1.6))
        p.drawLine(QPointF(split_x, top_y), QPointF(split_x, bot_y))

        mid_y = 0.5 * (top_y + bot_y)
        p.setBrush(QColor(24, 24, 27, 230))
        p.setPen(QPen(QColor(255, 255, 255, 220), 1.6))
        p.drawEllipse(QPointF(split_x, mid_y), 13, 13)
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.drawText(QRectF(split_x - 13, mid_y - 13, 26, 26), Qt.AlignmentFlag.AlignCenter, "⇄")

        # 左右状态磨砂胶囊（不干扰画面色彩判断）
        p.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.DemiBold))
        for text, bx, bg_col, fg_col in (
            (tr_text(self._left_label), 12.0, QColor(17, 17, 19, 195), QColor("#D4D4D8")),
            (tr_text(self._right_label), float(self.width() - 136), QColor(17, 17, 19, 215), QColor("#FFFFFF")),
        ):
            r = QRectF(bx, 12.0, 124, 24)
            p.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
            p.setBrush(bg_col)
            p.drawRoundedRect(r, 6, 6)
            p.setPen(fg_col)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

        # 底部缩放提示胶囊
        hint_rect = QRectF(10, self.height() - 28, min(420, self.width() - 20), 22)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(17, 17, 19, 190))
        p.drawRoundedRect(hint_rect, 4, 4)
        p.setPen(QColor("#E2E8F0"))
        p.setFont(QFont("Microsoft YaHei UI", 9))
        p.drawText(
            hint_rect, Qt.AlignmentFlag.AlignCenter,
            f"🔍 {int(round(self._zoom * 100))}% · 滚轮缩放看细节 · 右键平移 · 左键拖对比线 · 双击复位"
        )

        if self._drag_hover:
            _draw_drop_overlay(p, QRectF(self.rect()), True, "", False)


class SubjectTrackCanvas(QWidget):
    """人物 / 物品跟随剪切框选交互画布（支持光标滚轮缩放 0.5x~10x、右键平移、双击复位与框内拖放）。"""

    bboxChanged = Signal(tuple)
    filesDropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        self._pixmap: Optional[QPixmap] = None
        self._img_w = 1
        self._img_h = 1
        self._bbox: Optional[Tuple[float, float, float, float]] = None
        self._crop_preview_box: Optional[Tuple[int, int, int, int]] = None

        self._drawing = False
        self._drag_start_img = (0.0, 0.0)
        self._drag_hover = False

        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._panning = False
        self._pan_start = QPointF()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and has_droppable_urls(event.mimeData().urls()):
            self._drag_hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._drag_hover = False
        self.update()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drag_hover = False
        self.update()
        if dispatch_dropped_urls(self, event.mimeData().urls(), None, self.filesDropped.emit):
            event.acceptProposedAction()

    def set_frame(
        self,
        img_bgr: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._img_h, self._img_w = img_bgr.shape[:2]
        self._pixmap = bgr_to_qpixmap(img_bgr)
        if bbox is not None:
            self._bbox = bbox
        if crop_box is not None:
            self._crop_preview_box = crop_box
        self.update()

    def set_boxes(
        self,
        bbox: Optional[Tuple[float, float, float, float]],
        crop_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        self._bbox = bbox
        self._crop_preview_box = crop_box
        self.update()

    def get_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        return self._bbox

    def _compute_rect(self) -> Tuple[QRectF, float]:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF(), 1.0
        pw, ph = self._pixmap.width(), self._pixmap.height()
        ww, wh = max(1, self.width() - 20), max(1, self.height() - 20)
        base_scale = min(ww / pw, wh / ph)
        scale = base_scale * self._zoom
        dw, dh = pw * scale, ph * scale
        ox = (self.width() - dw) * 0.5 + self._pan.x()
        oy = (self.height() - dh) * 0.5 + self._pan.y()
        return QRectF(ox, oy, dw, dh), scale

    def _widget_to_img(self, pos: QPointF) -> Tuple[float, float]:
        rect, scale = self._compute_rect()
        if scale <= 1e-6:
            return 0.0, 0.0
        x = max(0.0, min(float(self._img_w - 1), (pos.x() - rect.left()) / scale))
        y = max(0.0, min(float(self._img_h - 1), (pos.y() - rect.top()) / scale))
        return x, y

    def _img_box_to_widget_rect(self, box: Tuple[float, float, float, float]) -> QRectF:
        rect, scale = self._compute_rect()
        return QRectF(
            rect.left() + box[0] * scale,
            rect.top() + box[1] * scale,
            box[2] * scale,
            box[3] * scale,
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position()
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self._pan_start = pos - self._pan
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._drawing = True
            self._drag_start_img = self._widget_to_img(pos)
            self.setCursor(Qt.CursorShape.CrossCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        pos = event.position()
        if self._panning:
            self._pan = pos - self._pan_start
            self.update()
            return
        if not self._drawing:
            return
        x0, y0 = self._drag_start_img
        x1, y1 = self._widget_to_img(pos)
        bx, by = min(x0, x1), min(y0, y1)
        bw, bh = max(12.0, abs(x1 - x0)), max(12.0, abs(y1 - y0))
        self._bbox = (bx, by, bw, bh)
        self.bboxChanged.emit(self._bbox)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drawing:
            self._drawing = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            if self._bbox is not None:
                self.bboxChanged.emit(self._bbox)
            self.update()
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.reset_view()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        self._zoom, self._pan = _apply_cursor_zoom(
            self._zoom, self._pan, self.width(), self.height(),
            event.position(), event.angleDelta().y(),
        )
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.5)
        p.fillRect(self.rect(), QColor("#0D0D0F"))

        if self._pixmap is None or self._pixmap.isNull():
            _draw_drop_overlay(
                p, QRectF(self.rect()), self._drag_hover,
                tr_text("将视频或图片拖入此处，拉框锁定要跟随剪切的目标"), True
            )
            return

        rect, _ = self._compute_rect()
        p.drawPixmap(rect, self._pixmap, QRectF(self._pixmap.rect()))

        if self._crop_preview_box is not None:
            crop_r = self._img_box_to_widget_rect(self._crop_preview_box)
            outer = QPainterPath()
            outer.addRect(rect)
            inner = QPainterPath()
            inner.addRect(crop_r)
            p.fillPath(outer.subtracted(inner), QColor(0, 0, 0, 120))
            p.setPen(QPen(QColor("#38BDF8"), 2.2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(crop_r)

            tag = QRectF(crop_r.left() + 6, crop_r.top() + 6, 128, 22)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(2, 132, 199, 200))
            p.drawRoundedRect(tag, 4, 4)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, "实际跟随裁切画幅")

        if self._bbox is not None:
            tr = self._img_box_to_widget_rect(self._bbox)
            p.setPen(QPen(QColor("#22C55E"), 2.6))
            p.setBrush(QColor(34, 197, 94, 30))
            p.drawRect(tr)

            c = tr.center()
            p.setPen(QPen(QColor("#FACC15"), 1.8))
            p.drawLine(QPointF(c.x() - 8, c.y()), QPointF(c.x() + 8, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 8), QPointF(c.x(), c.y() + 8))

            lbl = QRectF(tr.left(), max(rect.top(), tr.top() - 24), 106, 20)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(22, 163, 74, 215))
            p.drawRoundedRect(lbl, 4, 4)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            p.drawText(lbl, Qt.AlignmentFlag.AlignCenter, "🎯 锁定追踪目标")

        hint = QRectF(10, self.height() - 28, min(500, self.width() - 20), 22)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 23, 42, 185))
        p.drawRoundedRect(hint, 4, 4)
        p.setPen(QColor("#E2E8F0"))
        p.setFont(QFont("Microsoft YaHei UI", 9))
        p.drawText(
            hint, Qt.AlignmentFlag.AlignCenter,
            f"🔍 {int(round(self._zoom * 100))}% · 左键拉绿框锁目标 · 滚轮缩放 · 右键平移 · 双击复位"
        )

        if self._drag_hover:
            _draw_drop_overlay(p, QRectF(self.rect()), True, "", False)
