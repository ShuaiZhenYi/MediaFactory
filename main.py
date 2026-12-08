"""视界工厂 (MediaFactory) 启动入口。"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中（兼容任意目录直接运行）
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from ui.i18n import apply_language, load_saved_language
from ui.main_window import MainWindow
from ui.styles import apply_theme, load_saved_theme


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("MediaFactory")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    apply_theme(app, load_saved_theme(), persist=False)
    apply_language(app, load_saved_language(), persist=False)

    window = MainWindow()
    window.show()
    apply_language(app, load_saved_language(), persist=False)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
