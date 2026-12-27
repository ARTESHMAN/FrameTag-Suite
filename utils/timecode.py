"""
utils/timecode.py

Timecode and duration formatting helpers supporting arbitrary frame rates.
"""

from __future__ import annotations

import re


def format_timecode(frame_index: int, fps: float) -> str:
    """Formats a 0-based frame index as HH:MM:SS:FF."""
    safe_fps = max(1.0, float(fps))
    safe_frame = max(0, int(frame_index))
    total_seconds = safe_frame / safe_fps
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    fps_int = max(1, int(round(safe_fps)))
    frame_in_sec = safe_frame % fps_int
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frame_in_sec:02d}"


def format_duration(seconds: float) -> str:
    """Formats seconds cleanly as HH:MM:SS or MM:SS."""
    s = max(0, int(round(seconds)))
    hours, rem = divmod(s, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timecode(tc: str, fps: float) -> int:
    """Parses HH:MM:SS:FF (or HH:MM:SS) into a 0-based frame index."""
    safe_fps = max(1.0, float(fps))
    match = re.fullmatch(r"\s*(\d+):(\d{1,2}):(\d{1,2})(?::(\d{1,3}))?\s*", str(tc))
    if not match:
        raise ValueError(f"Invalid timecode format: {tc!r}")
    hours, minutes, seconds = int(match.group(1)), int(match.group(2)), int(match.group(3))
    frames = int(match.group(4) or 0)
    return int(round((hours * 3600 + minutes * 60 + seconds) * safe_fps)) + frames
