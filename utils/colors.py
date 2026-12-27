"""
utils/colors.py

Deterministic, high-contrast color palette helpers shared across
rendering utilities and GUI components without coupling utils/ to Qt.
"""

from __future__ import annotations

import colorsys
from typing import Optional, Tuple

TRACK_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
    (255, 250, 200),
    (128, 0, 0),
    (170, 255, 195),
    (128, 128, 0),
    (255, 215, 180),
    (59, 130, 246),
    (148, 163, 184),
)


def get_track_rgb(track_id: Optional[int]) -> Tuple[int, int, int]:
    """Returns a deterministic (R, G, B) tuple in [0, 255] for a track ID."""
    if track_id is None or track_id < 0:
        return (0, 229, 160)
    if track_id < len(TRACK_PALETTE_RGB):
        return TRACK_PALETTE_RGB[track_id]

    hue = ((track_id * 137.508) % 360.0) / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.82, 0.94)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def get_track_bgr(track_id: Optional[int]) -> Tuple[int, int, int]:
    """Returns a deterministic (B, G, R) tuple for OpenCV drawing."""
    r, g, b = get_track_rgb(track_id)
    return (b, g, r)


def get_track_hex(track_id: Optional[int]) -> str:
    """Returns a deterministic '#RRGGBB' hex color string."""
    r, g, b = get_track_rgb(track_id)
    return f"#{r:02x}{g:02x}{b:02x}"


def get_contrast_text_rgb(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Returns black or white RGB depending on background luminance."""
    r, g, b = rgb
    luminance = r * 0.299 + g * 0.587 + b * 0.114
    return (15, 23, 42) if luminance > 150 else (255, 255, 255)
