"""视界工厂 (MediaFactory) 现代专业创作级双主题样式体系（Obsidian Graphite 暗黑 / Studio Porcelain 亮色）。

设计原则（去 AI 味、专业桌面工具工业设计感）：
- 暗黑模式采用纯中性石墨炭黑（#111113 / #18181B / #202024），不偏蓝，零干扰照片与视频色彩判断；
- 亮色模式采用纯净中性灰白（#F4F4F6 / #FFFFFF / #E4E4E7），利落通透；
- 克制的单一主强调色 + 极细 1px 发丝边框 + 3px 精密调色级滑块 + 无网格线呼吸表格 + 极细隐形滚动条。
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
_CURRENT_THEME: str = "dark"


def get_current_theme() -> str:
    return _CURRENT_THEME


def is_dark_theme() -> bool:
    return _CURRENT_THEME == "dark"


def load_saved_theme() -> str:
    try:
        if _CONFIG_PATH.is_file():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
            t = str(data.get("theme", "dark")).lower()
            if t in ("dark", "light"):
                return t
    except Exception:
        pass
    return "dark"


def save_theme(theme: str) -> None:
    try:
        data = {}
        if _CONFIG_PATH.is_file():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        data["theme"] = theme
        _CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def build_light_palette() -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#F4F4F6"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#18181B"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#FAFAFB"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#18181B"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#18181B"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#2563EB"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#A1A1AA"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#18181B"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#FAFAFA"))
    return pal


def build_dark_palette() -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#111113"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#F4F4F5"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#161619"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#1B1B1F"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#F4F4F5"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#222226"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#E4E4E7"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#3B82F6"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#71717A"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#09090B"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#F4F4F5"))
    return pal


LIGHT_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #F4F4F6;
    color: #18181B;
    font-family: "Segoe UI Variable Text", "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel, QCheckBox, QRadioButton { color: #27272A; }
QLabel#BrandTitle { font-size: 15px; font-weight: 700; color: #18181B; letter-spacing: 0.4px; }
QLabel#BrandTag {
    font-size: 10px; font-weight: 600; color: #71717A;
    background-color: #ECECEF; border-radius: 4px; padding: 2px 6px;
}
QLabel#CardTitle { font-weight: 600; font-size: 13px; color: #18181B; background: transparent; }
QLabel#CardSub { font-size: 11px; color: #71717A; background: transparent; }
QLabel#CardIcon { background: #F1F1F4; border: 1px solid #E4E4E7; border-radius: 7px; }
QLabel#HeaderInfo { font-weight: 600; font-size: 13px; color: #18181B; }
QLabel#MutedText { font-size: 12px; color: #71717A; }
QLabel#DropTitle { font-size: 16px; font-weight: 600; color: #18181B; }
QLabel#DropSub { font-size: 12px; color: #71717A; }
QLabel#DiagTitle { font-size: 12px; font-weight: 700; color: #52525B; letter-spacing: 0.3px; }
QLabel#DiagStatus { font-size: 13px; font-weight: 600; color: #18181B; }
QLabel#DiagBanner { color: #52525B; font-size: 12px; }

QScrollArea#SidebarScroll, QWidget#SidebarInner, QScrollArea#RightScroll, QWidget#RightScrollInner {
    background-color: transparent;
}

/* 顶部极简专业工具栏 */
QFrame#TopToolbar { background-color: #FFFFFF; border-bottom: 1px solid #E4E4E7; }
QFrame#ToolbarSep { background-color: #E4E4E7; }

QToolButton#StartBtn {
    background-color: #18181B; color: #FFFFFF; border: 1px solid #18181B;
    border-radius: 7px; padding: 6px 16px; font-weight: 600; font-size: 13px;
}
QToolButton#StartBtn:hover { background-color: #27272A; }
QToolButton#StartBtn:disabled { background-color: #D4D4D8; border-color: #D4D4D8; color: #FAFAFA; }

QToolButton#StopBtn {
    background-color: #FFFFFF; color: #DC2626; border: 1px solid #FECACA;
    border-radius: 7px; padding: 6px 12px; font-weight: 600;
}
QToolButton#StopBtn:hover { background-color: #FEF2F2; border-color: #F87171; }
QToolButton#StopBtn:disabled { background-color: #FAFAFA; border-color: #E4E4E7; color: #A1A1AA; }

QToolButton#TopActionBtn, QToolButton#LangBtn {
    background-color: transparent; color: #3F3F46; border: 1px solid transparent;
    border-radius: 6px; padding: 6px 10px; font-weight: 500;
}
QToolButton#TopActionBtn:hover, QToolButton#LangBtn:hover { background-color: #F1F1F4; border-color: #E4E4E7; color: #18181B; }

/* 左侧极简导航栏 */
QFrame#LeftSidebar { background-color: #FAFAFB; border-right: 1px solid #E4E4E7; }
QPushButton#CatSmart, QPushButton#CatImage, QPushButton#CatVideo {
    text-align: left; padding: 6px 8px 4px 8px; font-weight: 700; font-size: 11px;
    color: #71717A; background-color: transparent; border: none; border-radius: 5px;
    letter-spacing: 0.6px;
}
QPushButton#CatSmart:hover, QPushButton#CatImage:hover, QPushButton#CatVideo:hover {
    color: #18181B; background-color: #EFEFF2;
}

QPushButton#ToolCardBtn {
    background-color: transparent; border: 1px solid transparent;
    border-radius: 8px; text-align: left; padding: 6px 8px; color: #18181B;
}
QPushButton#ToolCardBtn:hover { background-color: #FFFFFF; border: 1px solid #E4E4E7; }
QPushButton#ToolCardBtn:pressed { background-color: #F1F1F4; border: 1px solid #D4D4D8; }

/* 无网格线呼吸感表格 */
QTableWidget#TaskTable {
    background-color: #FFFFFF; color: #18181B; border: 1px solid #E4E4E7;
    border-radius: 10px; gridline-color: transparent;
    selection-background-color: #EFF6FF; selection-color: #18181B; outline: 0;
}
QTableWidget#TaskTable::item { border-bottom: 1px solid #F1F1F4; padding: 4px 6px; }
QHeaderView::section {
    background-color: #FAFAFB; color: #71717A; padding: 9px 10px; font-size: 12px;
    border: none; border-bottom: 1px solid #E4E4E7; font-weight: 600;
}
QFrame#DropZone { background-color: #FFFFFF; border: 1px dashed #D4D4D8; border-radius: 12px; }
QFrame#BottomBar { background-color: #FFFFFF; border-top: 1px solid #E4E4E7; }

QPushButton#HwBadgeBtn {
    background-color: #F4F4F6; color: #3F3F46; border: 1px solid #E4E4E7;
    border-radius: 12px; padding: 4px 12px; font-weight: 600; font-size: 11px;
}
QPushButton#HwBadgeBtn:hover { background-color: #ECECEF; border-color: #D4D4D8; color: #18181B; }

/* 克制统一的按钮层级 */
QPushButton#PrimaryBtn {
    background-color: #2563EB; color: #FFFFFF; border: 1px solid #2563EB;
    border-radius: 7px; padding: 7px 14px; font-weight: 600;
}
QPushButton#PrimaryBtn:hover { background-color: #1D4ED8; border-color: #1D4ED8; }
QPushButton#PrimaryBtn:disabled { background-color: #93C5FD; border-color: #93C5FD; }

QPushButton#SuccessBtn {
    background-color: #18181B; color: #FFFFFF; border: 1px solid #18181B;
    border-radius: 7px; padding: 7px 16px; font-weight: 600;
}
QPushButton#SuccessBtn:hover { background-color: #27272A; }
QPushButton#SuccessBtn:disabled { background-color: #D4D4D8; border-color: #D4D4D8; }

QPushButton#SecondaryBtn {
    background-color: #FFFFFF; color: #27272A; border: 1px solid #E4E4E7;
    border-radius: 7px; padding: 6px 12px; font-weight: 500;
}
QPushButton#SecondaryBtn:hover { background-color: #F4F4F6; border-color: #D4D4D8; }
QPushButton#SecondaryBtn:checked { background-color: #EFF6FF; border-color: #3B82F6; color: #1D4ED8; }
QPushButton#SecondaryBtn:disabled { color: #A1A1AA; background-color: #FAFAFA; }

/* 现代卡片式分区（告别老式压线框） */
QGroupBox {
    background-color: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 10px;
    margin-top: 22px; padding: 12px 12px 10px 12px; font-weight: 600; font-size: 12px; color: #52525B;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 4px; top: 4px; padding: 0 2px; background-color: transparent;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTextEdit {
    background-color: #FFFFFF; color: #18181B; border: 1px solid #E4E4E7;
    border-radius: 6px; padding: 5px 8px; min-height: 20px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #3B82F6; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background-color: #FFFFFF; color: #18181B; border: 1px solid #E4E4E7;
    border-radius: 6px; padding: 3px;
    selection-background-color: #F1F1F4; selection-color: #18181B;
}
QMenu {
    background-color: #FFFFFF; color: #18181B; border: 1px solid #E4E4E7;
    border-radius: 8px; padding: 4px;
}
QMenu::item { padding: 6px 14px; border-radius: 5px; }
QMenu::item:selected { background-color: #F1F1F4; color: #18181B; }

/* 3px 精密调色级滑块 */
QSlider::groove:horizontal { height: 2px; background: #E4E4E7; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #3B82F6; border-radius: 1px; }
QSlider::handle:horizontal {
    background: #FFFFFF; border: 1.5px solid #3B82F6;
    width: 10px; height: 10px; margin: -5px 0; border-radius: 6px;
}
QSlider::handle:horizontal:hover { background: #EFF6FF; }

QProgressBar {
    border: none; border-radius: 4px; background-color: #E4E4E7;
    text-align: center; font-weight: 700; font-size: 11px; color: #18181B; height: 16px;
}
QProgressBar::chunk { background-color: #60A5FA; border-radius: 4px; }
QFrame#DiagCard { background-color: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 10px; }

QScrollBar:vertical { background: transparent; width: 7px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #D4D4D8; min-height: 28px; border-radius: 3px; }
QScrollBar::handle:vertical:hover { background: #A1A1AA; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 0 2px; }
QScrollBar::handle:horizontal { background: #D4D4D8; min-width: 28px; border-radius: 3px; }
QScrollBar::handle:horizontal:hover { background: #A1A1AA; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #111113;
    color: #E4E4E7;
    font-family: "Segoe UI Variable Text", "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel, QCheckBox, QRadioButton { color: #D4D4D8; }
QLabel#BrandTitle { font-size: 15px; font-weight: 700; color: #F4F4F5; letter-spacing: 0.4px; }
QLabel#BrandTag {
    font-size: 10px; font-weight: 600; color: #A1A1AA;
    background-color: #222226; border: 1px solid #2E2E34; border-radius: 4px; padding: 2px 6px;
}
QLabel#CardTitle { font-weight: 600; font-size: 13px; color: #F4F4F5; background: transparent; }
QLabel#CardSub { font-size: 11px; color: #8B8B94; background: transparent; }
QLabel#CardIcon { background: #1E1E22; border: 1px solid #2A2A30; border-radius: 7px; }
QLabel#HeaderInfo { font-weight: 600; font-size: 13px; color: #F4F4F5; }
QLabel#MutedText { font-size: 12px; color: #8B8B94; }
QLabel#DropTitle { font-size: 16px; font-weight: 600; color: #F4F4F5; }
QLabel#DropSub { font-size: 12px; color: #8B8B94; }
QLabel#DiagTitle { font-size: 11px; font-weight: 700; color: #8B8B94; letter-spacing: 0.5px; }
QLabel#DiagStatus { font-size: 13px; font-weight: 600; color: #FAFAFA; }
QLabel#DiagBanner { color: #A1A1AA; font-size: 12px; }

QScrollArea#SidebarScroll, QWidget#SidebarInner, QScrollArea#RightScroll, QWidget#RightScrollInner {
    background-color: transparent;
}

/* 顶部极简专业工具栏（纯中性石墨暗色，告别 Tailwind 蓝黑） */
QFrame#TopToolbar { background-color: #161619; border-bottom: 1px solid #242429; }
QFrame#ToolbarSep { background-color: #27272D; }

QToolButton#StartBtn {
    background-color: #F4F4F5; color: #111113; border: 1px solid #F4F4F5;
    border-radius: 7px; padding: 6px 16px; font-weight: 700; font-size: 13px;
}
QToolButton#StartBtn:hover { background-color: #FFFFFF; }
QToolButton#StartBtn:disabled { background-color: #27272C; border-color: #2E2E34; color: #63636B; }

QToolButton#StopBtn {
    background-color: #23181A; color: #F87171; border: 1px solid #4A2428;
    border-radius: 7px; padding: 6px 12px; font-weight: 600;
}
QToolButton#StopBtn:hover { background-color: #341D20; border-color: #EF4444; color: #FCA5A5; }
QToolButton#StopBtn:disabled { background-color: #1A1A1E; border-color: #27272C; color: #52525B; }

QToolButton#TopActionBtn, QToolButton#LangBtn {
    background-color: transparent; color: #B4B4BC; border: 1px solid transparent;
    border-radius: 6px; padding: 6px 10px; font-weight: 500;
}
QToolButton#TopActionBtn:hover, QToolButton#LangBtn:hover { background-color: #222226; border-color: #2F2F36; color: #F4F4F5; }

/* 左侧极简导航栏：去掉花哨大彩条，改用极简眉标 + 细腻悬浮项 */
QFrame#LeftSidebar { background-color: #141417; border-right: 1px solid #242429; }
QPushButton#CatSmart, QPushButton#CatImage, QPushButton#CatVideo {
    text-align: left; padding: 6px 8px 4px 8px; font-weight: 700; font-size: 11px;
    color: #71717A; background-color: transparent; border: none; border-radius: 5px;
    letter-spacing: 0.6px;
}
QPushButton#CatSmart:hover, QPushButton#CatImage:hover, QPushButton#CatVideo:hover {
    color: #D4D4D8; background-color: #1D1D21;
}

QPushButton#ToolCardBtn {
    background-color: transparent; border: 1px solid transparent;
    border-radius: 8px; text-align: left; padding: 6px 8px; color: #E4E4E7;
}
QPushButton#ToolCardBtn:hover { background-color: #1E1E22; border: 1px solid #2C2C33; }
QPushButton#ToolCardBtn:pressed { background-color: #25252B; border: 1px solid #3A3A44; }

/* 无网格线呼吸感任务表 */
QTableWidget#TaskTable {
    background-color: #161619; color: #E4E4E7; border: 1px solid #25252B;
    border-radius: 10px; gridline-color: transparent;
    selection-background-color: #24242B; selection-color: #FFFFFF; outline: 0;
}
QTableWidget#TaskTable::item { border-bottom: 1px solid #1F1F24; padding: 4px 6px; }
QHeaderView::section {
    background-color: #1A1A1E; color: #8B8B94; padding: 9px 10px; font-size: 12px;
    border: none; border-bottom: 1px solid #26262C; font-weight: 600;
}
QFrame#DropZone { background-color: #151518; border: 1px dashed #32323A; border-radius: 12px; }
QFrame#BottomBar { background-color: #161619; border-top: 1px solid #242429; }

QPushButton#HwBadgeBtn {
    background-color: #1C1C20; color: #A1A1AA; border: 1px solid #2C2C33;
    border-radius: 12px; padding: 4px 12px; font-weight: 600; font-size: 11px;
}
QPushButton#HwBadgeBtn:hover { background-color: #24242A; border-color: #3E3E48; color: #F4F4F5; }

/* 克制高端的按钮体系：高对比纯白执行按钮 + 低调精致中性操作钮 */
QPushButton#PrimaryBtn {
    background-color: #2A2A31; color: #F4F4F5; border: 1px solid #3A3A44;
    border-radius: 7px; padding: 7px 14px; font-weight: 600;
}
QPushButton#PrimaryBtn:hover { background-color: #35353E; border-color: #52525E; color: #FFFFFF; }
QPushButton#PrimaryBtn:disabled { background-color: #1D1D21; border-color: #25252B; color: #52525B; }

QPushButton#SuccessBtn {
    background-color: #3B82F6; color: #FFFFFF; border: 1px solid #3B82F6;
    border-radius: 7px; padding: 7px 16px; font-weight: 600;
}
QPushButton#SuccessBtn:hover { background-color: #2563EB; border-color: #2563EB; }
QPushButton#SuccessBtn:disabled { background-color: #1E293B; border-color: #1E293B; color: #64748B; }

QPushButton#SecondaryBtn {
    background-color: #1B1B1F; color: #D4D4D8; border: 1px solid #2B2B32;
    border-radius: 7px; padding: 6px 12px; font-weight: 500;
}
QPushButton#SecondaryBtn:hover { background-color: #24242A; border-color: #3B3B45; color: #F4F4F5; }
QPushButton#SecondaryBtn:checked { background-color: #1E293B; border-color: #3B82F6; color: #93C5FD; }
QPushButton#SecondaryBtn:disabled { color: #52525B; background-color: #161619; border-color: #222227; }

/* 现代卡片式分区：柔润石墨面 + 顶部简洁眉标 */
QGroupBox {
    background-color: #18181C; border: 1px solid #26262D; border-radius: 10px;
    margin-top: 22px; padding: 12px 12px 10px 12px; font-weight: 600; font-size: 12px; color: #A1A1AA;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 4px; top: 4px; padding: 0 2px; background-color: transparent; color: #A1A1AA;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QTextEdit {
    background-color: #121215; color: #F4F4F5; border: 1px solid #2B2B33;
    border-radius: 6px; padding: 5px 8px; min-height: 20px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #3B82F6; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background-color: #1C1C21; color: #F4F4F5; border: 1px solid #303038;
    border-radius: 6px; padding: 3px;
    selection-background-color: #2B2B35; selection-color: #FFFFFF;
}
QMenu {
    background-color: #1C1C21; color: #F4F4F5; border: 1px solid #303038;
    border-radius: 8px; padding: 4px;
}
QMenu::item { padding: 6px 14px; border-radius: 5px; }
QMenu::item:selected { background-color: #2A2A33; color: #FFFFFF; }

/* 3px 精密调色级滑块（Lightroom / 剪映手感） */
QSlider::groove:horizontal { height: 2px; background: #2F2F37; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #3B82F6; border-radius: 1px; }
QSlider::handle:horizontal {
    background: #F4F4F5; border: 1.5px solid #3B82F6;
    width: 10px; height: 10px; margin: -5px 0; border-radius: 6px;
}
QSlider::handle:horizontal:hover { background: #FFFFFF; }

QProgressBar {
    border: none; border-radius: 4px; background-color: #27272D;
    text-align: center; font-weight: 700; font-size: 11px; color: #FFFFFF; height: 16px;
}
QProgressBar::chunk { background-color: #2563EB; border-radius: 4px; }
QFrame#DiagCard { background-color: #18181C; border: 1px solid #282830; border-radius: 10px; }

/* 极细隐形滚动条 */
QScrollBar:vertical { background: transparent; width: 7px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #2E2E36; min-height: 28px; border-radius: 3px; }
QScrollBar::handle:vertical:hover { background: #44444F; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 0 2px; }
QScrollBar::handle:horizontal { background: #2E2E36; min-width: 28px; border-radius: 3px; }
QScrollBar::handle:horizontal:hover { background: #44444F; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""

# 兼容旧导入名
APP_STYLESHEET = LIGHT_STYLESHEET


def apply_theme(app: QApplication, theme: str = "dark", persist: bool = True) -> str:
    """一键全局切换亮色/暗黑模式，立即同步所有窗口、矢量图标与自定义控件。"""
    global _CURRENT_THEME
    t = "dark" if theme == "dark" else "light"
    _CURRENT_THEME = t
    app.setStyle("Fusion")
    if t == "dark":
        app.setPalette(build_dark_palette())
        app.setStyleSheet(DARK_STYLESHEET)
    else:
        app.setPalette(build_light_palette())
        app.setStyleSheet(LIGHT_STYLESHEET)
    if persist:
        save_theme(t)
    for w in app.topLevelWidgets():
        if hasattr(w, "refresh_theme_icons"):
            try:
                w.refresh_theme_icons()
            except Exception:
                pass
        w.update()
    return t
