"""视界工厂 (MediaFactory) 高精 HiDPI 矢量线性图标库（纯 QPainter 抗锯齿绘制，零外部资源依赖）。

采用现代桌面创作软件（Linear / Lightroom / 剪映专业版）的 1.5px 单色精密几何线性风格，
彻底取代杂乱的系统彩色 Emoji，并自动随暗黑 / 亮色主题切换前景色。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


_CACHE: Dict[Tuple[str, int, str, float], QPixmap] = {}


def clear_icon_cache() -> None:
    _CACHE.clear()


def _draw_symbol(p: QPainter, name: str, s: float) -> None:
    """在 [0, s] x [0, s] 规范坐标内绘制 24px 网格对齐的极简线性图标。"""
    u = s / 24.0

    def pt(x: float, y: float) -> QPointF:
        return QPointF(x * u, y * u)

    def rc(x: float, y: float, w: float, h: float) -> QRectF:
        return QRectF(x * u, y * u, w * u, h * u)

    if name == "logo":
        # 现代极简光圈/取景框品牌徽标
        p.drawRoundedRect(rc(3.5, 3.5, 17, 17), 4.5 * u, 4.5 * u)
        p.drawEllipse(rc(8.0, 8.0, 8.0, 8.0))
        p.drawLine(pt(12, 3.5), pt(12, 7.5))
        p.drawLine(pt(12, 16.5), pt(12, 20.5))
    elif name == "play":
        path = QPainterPath()
        path.moveTo(pt(7.5, 5.5))
        path.lineTo(pt(18.5, 12.0))
        path.lineTo(pt(7.5, 18.5))
        path.closeSubpath()
        p.fillPath(path, p.pen().color())
    elif name == "stop":
        p.fillRect(rc(6.5, 6.5, 11.0, 11.0), p.pen().color())
    elif name == "chain":
        # 智能任务链：两个互联节点
        p.drawRoundedRect(rc(3.5, 8.5, 8.5, 7.0), 3.2 * u, 3.2 * u)
        p.drawRoundedRect(rc(12.0, 8.5, 8.5, 7.0), 3.2 * u, 3.2 * u)
    elif name == "perspective":
        # 四点透视四边形 + 四个精密角点
        poly = QPainterPath()
        poly.moveTo(pt(5.5, 6.5))
        poly.lineTo(pt(18.5, 4.5))
        poly.lineTo(pt(19.5, 19.0))
        poly.lineTo(pt(4.5, 17.5))
        poly.closeSubpath()
        p.drawPath(poly)
        for cx, cy in ((5.5, 6.5), (18.5, 4.5), (19.5, 19.0), (4.5, 17.5)):
            p.drawEllipse(pt(cx, cy), 1.3 * u, 1.3 * u)
    elif name == "lens":
        # 光学去畸变镜头环 + 网格校正线
        p.drawEllipse(rc(4.0, 4.0, 16.0, 16.0))
        p.drawEllipse(rc(8.5, 8.5, 7.0, 7.0))
        p.drawLine(pt(12, 2.5), pt(12, 5.2))
        p.drawLine(pt(12, 18.8), pt(12, 21.5))
        p.drawLine(pt(2.5, 12), pt(5.2, 12))
        p.drawLine(pt(18.8, 12), pt(21.5, 12))
    elif name == "track":
        # 人物/物品跟随准星取景框
        for x, y, dx, dy in (
            (4.5, 4.5, 4.0, 4.0),
            (19.5, 4.5, -4.0, 4.0),
            (4.5, 19.5, 4.0, -4.0),
            (19.5, 19.5, -4.0, -4.0),
        ):
            p.drawLine(pt(x, y), pt(x + dx, y))
            p.drawLine(pt(x, y), pt(x, y + dy))
        p.drawEllipse(rc(9.2, 9.2, 5.6, 5.6))
    elif name == "spark":
        # AI 超分画质精炼星芒
        path = QPainterPath()
        path.moveTo(pt(12, 3.5))
        path.quadTo(pt(12, 12), pt(20.5, 12))
        path.quadTo(pt(12, 12), pt(12, 20.5))
        path.quadTo(pt(12, 12), pt(3.5, 12))
        path.quadTo(pt(12, 12), pt(12, 3.5))
        p.drawPath(path)
    elif name == "merge":
        # 两步融合单次重映射图层
        p.drawRoundedRect(rc(4.0, 4.5, 11.0, 11.0), 2.2 * u, 2.2 * u)
        p.drawRoundedRect(rc(9.0, 8.5, 11.0, 11.0), 2.2 * u, 2.2 * u)
    elif name == "image":
        p.drawRoundedRect(rc(3.5, 4.5, 17.0, 15.0), 2.5 * u, 2.5 * u)
        p.drawEllipse(rc(7.0, 7.5, 2.8, 2.8))
        path = QPainterPath()
        path.moveTo(pt(4.2, 17.0))
        path.lineTo(pt(9.5, 12.2))
        path.lineTo(pt(13.2, 15.5))
        path.lineTo(pt(16.2, 12.8))
        path.lineTo(pt(19.8, 16.8))
        p.drawPath(path)
    elif name == "sliders":
        for y, kx in ((6.5, 9.0), (12.0, 15.5), (17.5, 11.0)):
            p.drawLine(pt(4.0, y), pt(20.0, y))
            p.drawEllipse(pt(kx, y), 2.0 * u, 2.0 * u)
    elif name == "film":
        p.drawRoundedRect(rc(3.5, 4.5, 17.0, 15.0), 2.2 * u, 2.2 * u)
        p.drawLine(pt(7.5, 4.5), pt(7.5, 19.5))
        p.drawLine(pt(16.5, 4.5), pt(16.5, 19.5))
        p.drawLine(pt(3.5, 9.5), pt(7.5, 9.5))
        p.drawLine(pt(3.5, 14.5), pt(7.5, 14.5))
        p.drawLine(pt(16.5, 9.5), pt(20.5, 9.5))
        p.drawLine(pt(16.5, 14.5), pt(20.5, 14.5))
    elif name == "scissors":
        p.drawEllipse(rc(4.2, 5.2, 4.8, 4.8))
        p.drawEllipse(rc(4.2, 14.0, 4.8, 4.8))
        p.drawLine(pt(8.5, 8.8), pt(19.5, 16.5))
        p.drawLine(pt(8.5, 15.2), pt(19.5, 7.5))
    elif name == "gif":
        p.drawRoundedRect(rc(3.5, 5.5, 17.0, 13.0), 2.5 * u, 2.5 * u)
        p.drawLine(pt(10.0, 9.0), pt(15.5, 12.0))
        p.drawLine(pt(15.5, 12.0), pt(10.0, 15.0))
        p.drawLine(pt(10.0, 9.0), pt(10.0, 15.0))
    elif name == "music":
        p.drawEllipse(rc(5.0, 14.5, 4.5, 4.0))
        p.drawEllipse(rc(14.0, 13.0, 4.5, 4.0))
        p.drawLine(pt(9.5, 16.5), pt(9.5, 6.5))
        p.drawLine(pt(18.5, 15.0), pt(18.5, 5.0))
        p.drawLine(pt(9.5, 6.5), pt(18.5, 5.0))
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(pt(3.5, 6.5))
        path.lineTo(pt(9.2, 6.5))
        path.lineTo(pt(11.2, 8.8))
        path.lineTo(pt(20.5, 8.8))
        path.lineTo(pt(20.5, 18.5))
        path.lineTo(pt(3.5, 18.5))
        path.closeSubpath()
        p.drawPath(path)
    elif name == "check_clear":
        p.drawLine(pt(4.5, 12.5), pt(9.2, 17.2))
        p.drawLine(pt(9.2, 17.2), pt(19.5, 7.0))
    elif name == "trash":
        p.drawLine(pt(4.5, 6.5), pt(19.5, 6.5))
        p.drawLine(pt(9.5, 6.5), pt(9.5, 4.2))
        p.drawLine(pt(14.5, 6.5), pt(14.5, 4.2))
        p.drawLine(pt(9.5, 4.2), pt(14.5, 4.2))
        p.drawRoundedRect(rc(6.2, 6.5, 11.6, 13.0), 1.8 * u, 1.8 * u)
        p.drawLine(pt(10.0, 10.0), pt(10.0, 16.0))
        p.drawLine(pt(14.0, 10.0), pt(14.0, 16.0))
    elif name == "cpu":
        p.drawRoundedRect(rc(6.5, 6.5, 11.0, 11.0), 2.0 * u, 2.0 * u)
        p.drawRect(rc(9.5, 9.5, 5.0, 5.0))
        for k in (9.0, 12.0, 15.0):
            p.drawLine(pt(k, 3.5), pt(k, 6.5))
            p.drawLine(pt(k, 17.5), pt(k, 20.5))
            p.drawLine(pt(3.5, k), pt(6.5, k))
            p.drawLine(pt(17.5, k), pt(20.5, k))
    elif name == "sun":
        p.drawEllipse(rc(8.2, 8.2, 7.6, 7.6))
        for a, b, c, d in (
            (12, 3.0, 12, 5.4), (12, 18.6, 12, 21.0),
            (3.0, 12, 5.4, 12), (18.6, 12, 21.0, 12),
            (5.6, 5.6, 7.3, 7.3), (16.7, 16.7, 18.4, 18.4),
            (18.4, 5.6, 16.7, 7.3), (7.3, 16.7, 5.6, 18.4),
        ):
            p.drawLine(pt(a, b), pt(c, d))
    elif name == "moon":
        path = QPainterPath()
        path.moveTo(pt(15.5, 4.5))
        path.cubicTo(pt(9.2, 5.0), pt(6.0, 11.5), pt(9.5, 16.8))
        path.cubicTo(pt(12.2, 20.2), pt(17.2, 20.2), pt(19.8, 17.2))
        path.cubicTo(pt(14.5, 17.5), pt(11.5, 13.8), pt(12.2, 9.2))
        path.cubicTo(pt(12.6, 7.0), pt(13.8, 5.4), pt(15.5, 4.5))
        p.drawPath(path)
    elif name == "upload":
        p.drawLine(pt(12, 15.5), pt(12, 5.5))
        p.drawLine(pt(8.2, 9.2), pt(12, 5.5))
        p.drawLine(pt(15.8, 9.2), pt(12, 5.5))
        path = QPainterPath()
        path.moveTo(pt(4.5, 14.5))
        path.lineTo(pt(4.5, 18.5))
        path.lineTo(pt(19.5, 18.5))
        path.lineTo(pt(19.5, 14.5))
        p.drawPath(path)
    elif name == "upright":
        # 移轴扶正竖直对齐线
        p.drawLine(pt(6.0, 4.5), pt(6.0, 19.5))
        p.drawLine(pt(18.0, 4.5), pt(18.0, 19.5))
        p.drawLine(pt(9.5, 12.0), pt(14.5, 12.0))
        p.drawLine(pt(12.0, 8.5), pt(12.0, 15.5))
    elif name == "pen":
        path = QPainterPath()
        path.moveTo(pt(5.0, 19.0))
        path.lineTo(pt(9.0, 18.0))
        path.lineTo(pt(18.5, 8.5))
        path.lineTo(pt(15.5, 5.5))
        path.lineTo(pt(6.0, 15.0))
        path.closeSubpath()
        p.drawPath(path)
    elif name == "plus":
        p.drawLine(pt(12, 5.5), pt(12, 18.5))
        p.drawLine(pt(5.5, 12), pt(18.5, 12))
    else:
        p.drawEllipse(rc(6.0, 6.0, 12.0, 12.0))


def make_pixmap(name: str, size: int = 18, color: str = "#D4D4D8", stroke: float = 1.65) -> QPixmap:
    """生成 2x HiDPI 抗锯齿矢量 QPixmap。"""
    key = (name, size, color.lower(), round(stroke, 2))
    if key in _CACHE:
        return _CACHE[key]

    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    _draw_symbol(painter, name, float(size))
    painter.end()

    _CACHE[key] = pm
    return pm


def make_icon(name: str, size: int = 16, color: Optional[str] = None, stroke: float = 1.65) -> QIcon:
    """生成随当前主题自动配色的 QIcon。"""
    if color is None:
        from .styles import is_dark_theme
        color = "#D4D4D8" if is_dark_theme() else "#3F3F46"
    return QIcon(make_pixmap(name, size=size, color=color, stroke=stroke))
