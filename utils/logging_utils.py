"""
utils/logging_utils.py

Centralized rotating file & console logging configuration for FrameTag Suite.
Safe for both source execution and PyInstaller frozen Windows executables.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
from typing import Optional

DEFAULT_LOG_DIR = Path.home() / ".frametag_suite" / "logs"


def setup_logging(
    log_dir: Optional[Path | str] = None,
    level: int = logging.INFO,
    log_filename: str = "frametag_suite.log",
) -> logging.Logger:
    """Configures root logging with a rotating file handler and optional console output."""
    target_dir = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicate handlers if called multiple times
    if getattr(root_logger, "_frametag_configured", False):
        return root_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        os.makedirs(target_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / log_filename,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        root_logger.addHandler(file_handler)
    except OSError:
        pass

    # Only attach console handler when stdout/stderr exists (not None in --windowed EXE)
    if sys.stderr is not None:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(level)
        root_logger.addHandler(console_handler)

    root_logger._frametag_configured = True  # type: ignore[attr-defined]
    return root_logger
