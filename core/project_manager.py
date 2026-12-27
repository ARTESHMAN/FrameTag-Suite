"""
core/project_manager.py

Project serialization, session persistence (.dlm format), recent projects list,
and non-destructive crash recovery for FrameTag Suite.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
import glob
import json
import logging
import os
import shutil
import threading
from typing import Any, Dict, List, Optional

from core.annotation_manager import AnnotationManager
from core.history_manager import HistoryManager

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    source_path: str = ""
    total_frames: int = 0
    fps: float = 30.0
    width: int = 0
    height: int = 0
    codec: str = "RAW"


@dataclass
class ClassCatalogEntry:
    class_id: int
    name: str
    color: str
    attributes_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecoveryEntry:
    filepath: str
    timestamp: float
    track_count: int
    frame_count: int

    @property
    def formatted_time(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S")


# Backward-compatibility alias
RecoveryInfo = RecoveryEntry


class ProjectManager:
    """Manages project save, load, recent files, and automated crash recovery daemon."""

    APP_DATA_DIR = os.path.expanduser("~/.frametag_suite")
    RECOVERY_DIR = os.path.join(APP_DATA_DIR, "recoveries")
    LEGACY_RECOVERY_DIR = os.path.expanduser("~/.darklabel_modern/recoveries")
    RECENT_PROJECTS_FILE = os.path.join(APP_DATA_DIR, "recent_projects.json")
    MAX_RECENT = 10

    def __init__(self, annotation_manager: AnnotationManager, history_manager: HistoryManager):
        self.annotation_manager = annotation_manager
        self.history_manager = history_manager

        self.project_path: Optional[str] = None
        self.video_metadata = VideoMetadata()
        self.classes: Dict[int, ClassCatalogEntry] = {}

        self._lock = threading.RLock()
        self._autosave_thread: Optional[threading.Thread] = None
        self._autosave_stop_event = threading.Event()
        self._autosave_interval: int = 60

        os.makedirs(self.RECOVERY_DIR, exist_ok=True)

    def save_project(self, out_path: Optional[str] = None, update_project_path: bool = True) -> str:
        """
        Atomically serializes the current project to disk.
        When update_project_path=False (used for recovery snapshots), the active
        project_path is preserved so subsequent Ctrl+S saves go to the user's file.
        """
        save_file = out_path or self.project_path
        if not save_file:
            raise ValueError("No destination filepath specified for project save.")

        os.makedirs(os.path.dirname(os.path.abspath(save_file)), exist_ok=True)

        with self._lock:
            video_meta_dict = asdict(self.video_metadata)
            classes_dict = {str(cid): asdict(entry) for cid, entry in self.classes.items()}

        payload = {
            "format": "FrameTag Suite Project",
            "version": "2.0",
            "saved_at": datetime.now().isoformat(),
            "video_metadata": video_meta_dict,
            "classes": classes_dict,
            "database": self.annotation_manager.to_dict(),
        }

        temp_file = f"{save_file}.tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        shutil.move(temp_file, save_file)

        if update_project_path:
            self.project_path = save_file
            self.history_manager.mark_saved()
            self.add_recent_project(save_file)
        return save_file

    def load_project(self, filepath: str) -> None:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Project file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict) or "database" not in payload:
            raise ValueError(f"Invalid FrameTag Suite project file: {filepath}")

        # Forward/backward-compatible VideoMetadata loading
        valid_fields = {fld.name for fld in fields(VideoMetadata)}
        raw_meta = payload.get("video_metadata", {}) or {}
        filtered_meta = {k: v for k, v in raw_meta.items() if k in valid_fields}

        with self._lock:
            self.video_metadata = VideoMetadata(**filtered_meta)
            self.classes.clear()
            for _, c_data in (payload.get("classes", {}) or {}).items():
                entry = ClassCatalogEntry(
                    class_id=int(c_data["class_id"]),
                    name=str(c_data["name"]),
                    color=str(c_data.get("color", "#3b82f6")),
                    attributes_schema=dict(c_data.get("attributes_schema", {})),
                )
                self.classes[entry.class_id] = entry

        db_payload = payload.get("database", {})
        self.annotation_manager.load_dict(db_payload, clear_existing=True)
        self.history_manager.clear()
        self.project_path = filepath
        self.add_recent_project(filepath)

    # ------------------------------------------------------------------
    # Recent Projects
    # ------------------------------------------------------------------
    def get_recent_projects(self) -> List[str]:
        if not os.path.exists(self.RECENT_PROJECTS_FILE):
            return []
        try:
            with open(self.RECENT_PROJECTS_FILE, "r", encoding="utf-8") as f:
                items = json.load(f)
            if isinstance(items, list):
                return [p for p in items if isinstance(p, str) and os.path.exists(p)]
        except Exception:
            pass
        return []

    def add_recent_project(self, filepath: str) -> None:
        abs_path = os.path.abspath(filepath)
        existing = self.get_recent_projects()
        updated = [abs_path] + [p for p in existing if os.path.abspath(p) != abs_path]
        updated = updated[: self.MAX_RECENT]
        try:
            os.makedirs(self.APP_DATA_DIR, exist_ok=True)
            with open(self.RECENT_PROJECTS_FILE, "w", encoding="utf-8") as f:
                json.dump(updated, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.debug("Could not persist recent projects list: %s", e)

    # ------------------------------------------------------------------
    # Autosave & Crash Recovery
    # ------------------------------------------------------------------
    def start_autosave_daemon(self, interval_seconds: int = 60) -> None:
        self.stop_autosave_daemon()
        self._autosave_interval = max(10, int(interval_seconds))
        self._autosave_stop_event.clear()

        def daemon_loop():
            while not self._autosave_stop_event.wait(self._autosave_interval):
                has_data = bool(self.annotation_manager.track_manager.tracks)
                if has_data and self.history_manager.is_dirty:
                    self._create_recovery_snapshot()

        self._autosave_thread = threading.Thread(target=daemon_loop, name="AutosaveDaemon", daemon=True)
        self._autosave_thread.start()

    def stop_autosave_daemon(self) -> None:
        self._autosave_stop_event.set()
        if self._autosave_thread and self._autosave_thread.is_alive():
            self._autosave_thread.join(timeout=1.5)
            self._autosave_thread = None

    def _create_recovery_snapshot(self) -> None:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        rec_path = os.path.join(self.RECOVERY_DIR, f"recovery_{timestamp_str}.dlm")
        try:
            # Never overwrite self.project_path or clear dirty flag!
            self.save_project(rec_path, update_project_path=False)
            files = sorted(glob.glob(os.path.join(self.RECOVERY_DIR, "recovery_*.dlm")))
            while len(files) > 5:
                oldest = files.pop(0)
                try:
                    os.remove(oldest)
                except OSError:
                    pass
        except Exception as e:
            logger.warning("Autosave snapshot failed: %s", e)

    def clear_recoveries(self) -> None:
        """Removes recovery snapshots after a clean save/close."""
        for folder in (self.RECOVERY_DIR, self.LEGACY_RECOVERY_DIR):
            if not os.path.isdir(folder):
                continue
            for path in glob.glob(os.path.join(folder, "recovery_*.dlm")):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def detect_available_recoveries(self) -> List[RecoveryEntry]:
        files: List[str] = []
        for folder in (self.RECOVERY_DIR, self.LEGACY_RECOVERY_DIR):
            if os.path.isdir(folder):
                files.extend(glob.glob(os.path.join(folder, "recovery_*.dlm")))
        files = sorted(set(files), key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0, reverse=True)

        recoveries: List[RecoveryEntry] = []
        for path in files:
            try:
                mtime = os.path.getmtime(path)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                tm_data = data.get("database", {}).get("track_manager", {})
                t_count = len(tm_data.get("tracks", {}))
                f_count = sum(len(t.get("annotations", {})) for t in tm_data.get("tracks", {}).values())
                if f_count > 0:
                    recoveries.append(
                        RecoveryEntry(
                            filepath=path,
                            timestamp=mtime,
                            track_count=t_count,
                            frame_count=f_count,
                        )
                    )
            except Exception:
                continue
        return recoveries

    def restore_recovery(self, recovery: RecoveryEntry) -> None:
        self.load_project(recovery.filepath)
        self.project_path = None
