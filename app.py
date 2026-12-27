"""
app.py

Application entry point for FrameTag Suite.
Supports running from source and as a PyInstaller frozen Windows executable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import traceback

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from utils.logging_utils import setup_logging


def get_resource_root() -> Path:
    """Returns bundle root when frozen with PyInstaller, otherwise repo root."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def _install_exception_hook(logger: logging.Logger) -> None:
    def _handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled exception:\n%s", details)
        app = QApplication.instance()
        if app is not None:
            QMessageBox.critical(
                None,
                "FrameTag Suite - Unexpected Error",
                f"An unexpected error occurred:\n\n{exc_value}\n\n"
                f"Details have been logged to ~/.frametag_suite/logs/frametag_suite.log",
            )

    sys.excepthook = _handle_exception


def main() -> None:
    logger = setup_logging()
    _install_exception_hook(logger)

    # Set Windows AppUserModelID so taskbar displays our custom icon cleanly
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FrameTag.Suite.2.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("FrameTag Suite")
    app.setOrganizationName("FrameTag")
    app.setApplicationVersion("2.1.0")
    app.setStyle("Fusion")

    root = get_resource_root()

    icon_path = root / "assets" / "icon.ico"
    if not icon_path.exists():
        icon_path = root / "assets" / "icon.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    style_path = root / "assets" / "style.qss"
    stylesheet = ""
    if style_path.exists():
        stylesheet = style_path.read_text(encoding="utf-8")
        app.setStyleSheet(stylesheet)
    else:
        logger.warning("Stylesheet not found at %s", style_path)

    from gui.main_window import FrameTagMainWindow

    window = FrameTagMainWindow(resource_root=root)
    if stylesheet:
        window.setStyleSheet(stylesheet)
    if icon_path.exists():
        window.setWindowIcon(QIcon(str(icon_path)))

    window.show()

    # Optional CLI argument: open a video file, folder, or .fts project directly
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.exists(target):
            if target.lower().endswith(".fts"):
                window.open_project_path(target)
            else:
                window.open_media_path(target)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
