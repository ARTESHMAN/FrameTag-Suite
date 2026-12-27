"""
gui/main_window.py

Master Studio Shell for FrameTag Suite v2.0:
- Houses CanvasView, TimelineWidget, collapsible TrackLanesWidget, and sidebar studio tabs.
- Top Workstation Toolbar with mode switching, Onion Skinning, Undo/Redo, QA, and Export.
- Drag & Drop media/project loading, Recent Projects, and Annotation Importers (YOLO/COCO/MOT).
- Full undoable Command Pattern integration across editing, tracking, purge, split, and merge.
- Persistent user preferences backed by config/default_config.json and ~/.frametag_suite/settings.json.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.annotation_manager import AnnotationManager
from core.annotation_models import Annotation, AnnotationSource
from core.byte_track import BatchAutoTrackWorker
from core.cadence import CadenceEngine
from core.detector import YOLODetector
from core.history_manager import (
    AddAnnotationCommand,
    ChangeTrackClassCommand,
    DeleteIntervalCommand,
    DeleteTrackCommand,
    HistoryManager,
    MergeTrackCommand,
    RemoveAnnotationCommand,
    SplitTrackCommand,
    UpdateAnnotationCommand,
)
from core.interpolation import InterpolationEngine
from core.project_manager import ClassCatalogEntry, ProjectManager
from core.track_manager import MergeStrategy, TrackManager
from core.tracker import TrackerType, VisualTracker
from core.video_thread import VideoProvider
from gui.canvas import CanvasMode, CanvasView, OnionSkinMode
from gui.canvas_items import AnnotationBBoxItem, get_track_color
from gui.class_panel import ClassPanel
from gui.dialogs import IntervalPurgeDialog, MergeConflictDialog, SettingsDialog
from gui.export_dialog import ExportDialog
from gui.model_panel import ModelPanel
from gui.object_panel import ObjectPanel
from gui.properties_panel import PropertiesPanel
from gui.timeline import TimelineWidget
from gui.track_lanes import TrackLanesWidget
from gui.validation_dialog import ValidationDialog
from utils.coco_io import import_coco_json
from utils.colors import get_track_hex
from utils.mot_io import import_mot_challenge
from utils.yolo_io import import_yolo_txt

logger = logging.getLogger(__name__)

APP_TITLE = "FrameTag Suite v2.1"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


class FrameTagMainWindow(QMainWindow):
    """Master Application Window orchestrating all modules and interactions."""

    USER_SETTINGS_PATH = Path.home() / ".frametag_suite" / "settings.json"

    def __init__(self, resource_root: Optional[Path] = None):
        super().__init__()
        self.resource_root = resource_root or Path(__file__).resolve().parent.parent
        self.setAcceptDrops(True)
        self._was_maximized_before_fs: bool = False
        self._normal_geometry = None
        self._apply_initial_window_geometry()

        self.settings: Dict[str, Any] = self._load_settings()

        # 1. Core Engines
        self.track_manager = TrackManager()
        self.annotation_manager = AnnotationManager(self.track_manager)
        self.history_manager = HistoryManager(self.annotation_manager, max_depth=200)
        self.project_manager = ProjectManager(self.annotation_manager, self.history_manager)
        self.video_provider = VideoProvider(cache_size_mb=int(self.settings.get("cache_size_mb", 512)))
        self.detector = YOLODetector()
        self.manual_tracker = VisualTracker(tracker_type=TrackerType.CSRT)

        # 2. State Variables
        self.current_frame: int = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.active_track_id: int = 1
        self.active_class_id: int = 0
        self.active_class_name: str = "person"

        self._init_default_classes()

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.step_forward)
        self._last_playback_ui_refresh: int = -1

        self.batch_worker: Optional[BatchAutoTrackWorker] = None

        self._init_ui()
        self._setup_menus()
        self._setup_toolbar()
        self._setup_shortcuts()
        self._bind_signals()
        self._apply_settings_to_ui()

        self.history_manager.register_change_callback(self._on_history_changed)
        self._update_window_title()
        self._on_history_changed(False, False)

        autosave_sec = int(self.settings.get("autosave_interval_sec", 60))
        self.project_manager.start_autosave_daemon(autosave_sec)
        self._check_for_crash_recovery()

    # ------------------------------------------------------------------
    # Settings Persistence
    # ------------------------------------------------------------------
    def _load_settings(self) -> Dict[str, Any]:
        defaults: Dict[str, Any] = {
            "cadence_fps": 5.0,
            "auto_interpolate": True,
            "forward_hold": True,
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "track_thresh": 0.45,
            "track_buffer": 30,
            "match_thresh": 0.75,
            "frame_stride": 1,
            "preferred_device": "Auto Detect",
            "cache_size_mb": 512,
            "autosave_interval_sec": 60,
            "onion_opacity": 0.35,
            "show_crosshair": True,
            "show_labels": True,
            "show_track_ids": True,
            "show_confidence": True,
            "default_classes": ["person", "vehicle", "fire", "smoke", "target"],
        }
        default_cfg = self.resource_root / "config" / "default_config.json"
        if default_cfg.exists():
            try:
                loaded = json.loads(default_cfg.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    defaults.update(loaded)
            except Exception as e:
                logger.warning("Could not load default_config.json: %s", e)

        if self.USER_SETTINGS_PATH.exists():
            try:
                user_cfg = json.loads(self.USER_SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(user_cfg, dict):
                    defaults.update(user_cfg)
            except Exception as e:
                logger.warning("Could not load user settings.json: %s", e)

        return defaults

    def _save_settings(self) -> None:
        try:
            os.makedirs(self.USER_SETTINGS_PATH.parent, exist_ok=True)
            self.USER_SETTINGS_PATH.write_text(json.dumps(self.settings, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning("Could not save user settings.json: %s", e)

    def _apply_settings_to_ui(self) -> None:
        self.canvas.onion_opacity = float(self.settings.get("onion_opacity", 0.35))
        self.canvas.set_crosshair_visible(bool(self.settings.get("show_crosshair", True)))
        self.panel_models.apply_settings(self.settings)

    def _init_default_classes(self) -> None:
        defaults = self.settings.get("default_classes") or ["person", "vehicle", "fire", "smoke", "target"]
        for idx, name in enumerate(defaults):
            clean = str(name).strip().lower()
            if not clean:
                continue
            entry = ClassCatalogEntry(class_id=idx, name=clean, color=get_track_hex(idx + 1))
            self.project_manager.classes[idx] = entry
        if 0 in self.project_manager.classes:
            self.active_class_id = 0
            self.active_class_name = self.project_manager.classes[0].name

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _init_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        root_layout.addWidget(self.main_splitter)

        # Left Column: Canvas, Track Lanes, and Timeline
        left_box = QWidget()
        left_box.setMinimumWidth(420)
        left_layout = QVBoxLayout(left_box)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)

        self.canvas = CanvasView()
        self.canvas.set_active_class(
            self.active_class_id,
            self.active_class_name,
            get_track_color(self.active_class_id + 1),
        )

        self.track_lanes = TrackLanesWidget()
        self.track_lanes.set_manager(self.annotation_manager)
        self.track_lanes.setVisible(False)

        self.timeline = TimelineWidget()
        self.timeline.set_manager(self.annotation_manager)

        left_layout.addWidget(self.canvas, stretch=1)
        left_layout.addWidget(self.track_lanes, stretch=0)
        left_layout.addWidget(self.timeline, stretch=0)
        self.main_splitter.addWidget(left_box)

        # Right Column: Sidebar Studio Panels
        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setMinimumWidth(320)
        self.sidebar_tabs.setMaximumWidth(520)

        self.panel_objects = ObjectPanel()
        self.panel_objects.set_manager(self.annotation_manager)

        self.panel_properties = PropertiesPanel()
        self.panel_properties.set_manager(self.annotation_manager)
        self._sync_class_combos()

        self.panel_classes = ClassPanel()
        self.panel_classes.set_manager(self.annotation_manager)
        self.panel_classes.set_classes(self.project_manager.classes)

        self.panel_models = ModelPanel(self.detector)

        self.sidebar_tabs.addTab(self.panel_objects, "Objects")
        self.sidebar_tabs.addTab(self.panel_properties, "Properties")
        self.sidebar_tabs.addTab(self.panel_classes, "Classes")
        self.sidebar_tabs.addTab(self.panel_models, "AI & Tracker")

        self.main_splitter.addWidget(self.sidebar_tabs)
        # Always give extra space from maximize/fullscreen to the video canvas, not the sidebar
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([max(640, self.width() - 390), 380])

        # Status Bar Badges
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        pill_style = (
            "background-color: #18181f; color: #cbd5e1; padding: 2px 8px; "
            "border: 1px solid #2a2a36; border-radius: 4px; font-size: 11px; margin-right: 4px;"
        )
        self.lbl_status_class = QLabel(f"Class: {self.active_class_name}")
        self.lbl_status_class.setStyleSheet(pill_style)

        self.lbl_status_cursor = QLabel("XY: —")
        self.lbl_status_cursor.setStyleSheet(pill_style)

        self.lbl_status_zoom = QLabel("100%")
        self.lbl_status_zoom.setStyleSheet(pill_style)

        self.lbl_status_counts = QLabel("0 tracks | 0 boxes")
        self.lbl_status_counts.setStyleSheet(pill_style)

        self.lbl_status_device = QLabel(f"AI: {self.detector.device_name}")
        self.lbl_status_device.setStyleSheet(
            "background-color: #132033; color: #38bdf8; padding: 2px 8px; "
            "border: 1px solid #1e3a5f; border-radius: 4px; font-weight: 600; font-size: 11px;"
        )

        self.status_bar.addPermanentWidget(self.lbl_status_class)
        self.status_bar.addPermanentWidget(self.lbl_status_cursor)
        self.status_bar.addPermanentWidget(self.lbl_status_zoom)
        self.status_bar.addPermanentWidget(self.lbl_status_counts)
        self.status_bar.addPermanentWidget(self.lbl_status_device)
        self.status_bar.showMessage("Ready. Drop a video/folder here or press Ctrl+O to begin.")

    def _setup_menus(self) -> None:
        mb = self.menuBar()

        # File Menu
        m_file = mb.addMenu("File")
        self._act(m_file, "Open Media File...", "Ctrl+O", self.open_media)
        self._act(m_file, "Open Image Sequence Folder...", "Ctrl+Shift+O", self.open_image_folder)
        m_file.addSeparator()
        self._act(m_file, "Open Project (.dlm)...", "Ctrl+L", self.open_project)
        self.menu_recent = m_file.addMenu("Recent Projects")
        self._refresh_recent_menu()
        self._act(m_file, "Save Project", "Ctrl+S", self.save_project)
        self._act(m_file, "Save Project As...", "Ctrl+Shift+S", self.save_project_as)
        m_file.addSeparator()

        m_import = m_file.addMenu("Import Annotations")
        self._act(m_import, "YOLO Detection (.txt folder)...", None, lambda: self.import_yolo(False))
        self._act(m_import, "YOLO Track (.txt folder w/ IDs)...", None, lambda: self.import_yolo(True))
        self._act(m_import, "COCO JSON (.json)...", None, self.import_coco)
        self._act(m_import, "MOT Challenge (gt.txt)...", None, self.import_mot)

        self._act(m_file, "Export & Media Studio...", "Ctrl+E", self.open_export_dialog)
        m_file.addSeparator()
        self._act(m_file, "Exit", "Ctrl+Q", self.close)

        # Edit Menu
        m_edit = mb.addMenu("Edit")
        self.act_undo = self._act(m_edit, "Undo", "Ctrl+Z", self.undo)
        self.act_redo = self._act(m_edit, "Redo", "Ctrl+Y", self.redo)
        m_edit.addSeparator()
        self._act(m_edit, "Delete Active Box", "Delete", self.delete_active_box)
        self._act(m_edit, "Delete Entire Track", "Shift+Delete", self.delete_entire_track)
        self._act(m_edit, "Purge Frame Interval...", None, self.purge_interval)

        # View Menu
        m_view = mb.addMenu("View")
        self._act(m_view, "Fit Canvas to Window", "Shift+F", self.canvas.fit_to_window)
        self._act(m_view, "1:1 Pixel Scale", "1", self.canvas.zoom_100)
        self._act(m_view, "Zoom In", "Ctrl+=", self.canvas.zoom_in)
        self._act(m_view, "Zoom Out", "Ctrl+-", self.canvas.zoom_out)
        m_view.addSeparator()
        self.act_crosshair = m_view.addAction("Show Crosshair")
        self.act_crosshair.setCheckable(True)
        self.act_crosshair.setChecked(bool(self.settings.get("show_crosshair", True)))
        self.act_crosshair.toggled.connect(self._on_toggle_crosshair)

        self.act_lanes = m_view.addAction("Show Track Activity Lanes")
        self.act_lanes.setCheckable(True)
        self.act_lanes.toggled.connect(self._on_toggle_lanes)
        m_view.addSeparator()
        self.act_fullscreen = m_view.addAction("Toggle Fullscreen")
        self.act_fullscreen.setCheckable(True)
        self.act_fullscreen.setShortcut(QKeySequence("F11"))
        self.act_fullscreen.setShortcutContext(Qt.WindowShortcut)
        self.act_fullscreen.triggered.connect(self.toggle_fullscreen)

        # Annotation Menu
        m_ann = mb.addMenu("Annotation")
        self._act(m_ann, "Propagate Forward (+1 Frame)", "D", lambda: self.propagate_boxes_forward(1))
        self._act(m_ann, "Propagate Forward (+20 Frames)", "F", lambda: self.propagate_boxes_forward(20))
        self._act(m_ann, "Terminate Track at Frame", "E", self.terminate_active_track)
        m_ann.addSeparator()
        self._act(m_ann, "Interpolate Between Keyframes", "I", self.interpolate_active_track)
        self._act(m_ann, "Step-Track with CSRT (+1)", "Return", self.step_visual_tracker)
        self._act(m_ann, "Toggle Occluded State", "X", self.toggle_occluded)
        self._act(m_ann, "Toggle Outside State", "O", self.toggle_outside)

        # AI Menu
        m_ai = mb.addMenu("AI")
        self._act(m_ai, "Load YOLO Model...", "Ctrl+M", self.panel_models._on_load_weights_clicked)
        self._act(m_ai, "Auto-Tag Current Frame", "Ctrl+F", self.auto_tag_current_frame)
        self._act(m_ai, "Batch ByteTrack Video...", "Ctrl+B", self.open_batch_tracking)

        # QA Menu
        m_qa = mb.addMenu("QA & Analytics")
        self._act(m_qa, "Run Quality Assurance Audit...", "Ctrl+T", self.open_qa_dialog)

        # Settings Menu
        m_set = mb.addMenu("Settings")
        self._act(m_set, "Preferences...", "Ctrl+,", self.open_settings_dialog)

        # Help Menu
        m_help = mb.addMenu("Help")
        self._act(m_help, "Keyboard Shortcuts", "F1", self.show_shortcuts_dialog)
        self._act(m_help, "About FrameTag Suite", None, self.show_about_dialog)

    def _setup_toolbar(self) -> None:
        tb = QToolBar("Main Studio Toolbar", self)
        tb.setMovable(False)
        tb.setContextMenuPolicy(Qt.PreventContextMenu)
        self.addToolBar(Qt.TopToolBarArea, tb)

        tb.addAction("Open", self.open_media).setToolTip("Open Video File (Ctrl+O)")
        tb.addAction("Folder", self.open_image_folder).setToolTip("Open Image Sequence Folder (Ctrl+Shift+O)")
        tb.addAction("Save", self.save_project).setToolTip("Save Project (Ctrl+S)")
        tb.addSeparator()
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addSeparator()

        # Canvas Interaction Mode Group
        mode_group = QActionGroup(self)
        mode_group.setExclusive(True)

        self.act_mode_draw = QAction("Draw", self)
        self.act_mode_draw.setCheckable(True)
        self.act_mode_draw.setChecked(True)
        self.act_mode_draw.setToolTip("Draw new bounding boxes (Left/Right click drag)")
        self.act_mode_draw.triggered.connect(lambda: self.canvas.set_mode(CanvasMode.DRAW))

        self.act_mode_select = QAction("Select", self)
        self.act_mode_select.setCheckable(True)
        self.act_mode_select.setToolTip("Select, move, and resize existing boxes")
        self.act_mode_select.triggered.connect(lambda: self.canvas.set_mode(CanvasMode.SELECT))

        self.act_mode_pan = QAction("Pan", self)
        self.act_mode_pan.setCheckable(True)
        self.act_mode_pan.setToolTip("Pan viewport (or use Middle-Click drag anytime)")
        self.act_mode_pan.triggered.connect(lambda: self.canvas.set_mode(CanvasMode.PAN))

        for act in (self.act_mode_draw, self.act_mode_select, self.act_mode_pan):
            mode_group.addAction(act)
            tb.addAction(act)

        tb.addSeparator()

        # Onion Skin selector
        lbl_onion = QLabel(" Onion: ")
        lbl_onion.setStyleSheet("color: #9ca3af;")
        tb.addWidget(lbl_onion)
        self.combo_onion = QComboBox()
        self.combo_onion.addItems(["Off", "Previous", "Next", "Both"])
        self.combo_onion.setFixedWidth(92)
        self.combo_onion.setToolTip("Adjacent frame ghost overlay for smooth manual tracking")
        self.combo_onion.currentIndexChanged.connect(self._on_onion_mode_changed)
        tb.addWidget(self.combo_onion)

        tb.addSeparator()
        tb.addAction("Fit", self.canvas.fit_to_window).setToolTip("Fit Canvas to Window (Shift+F)")
        tb.addAction("1:1", self.canvas.zoom_100).setToolTip("Native 100% Scale (1)")
        tb.addAction("Lanes", lambda: self.act_lanes.toggle()).setToolTip("Toggle Track Activity Lanes")
        self.act_fullscreen.setToolTip("Toggle Fullscreen (F11)")
        tb.addAction(self.act_fullscreen)
        tb.addSeparator()
        tb.addAction("Auto-Tag", self.auto_tag_current_frame).setToolTip("Run YOLO on current frame (Ctrl+F)")
        tb.addAction("QA Audit", self.open_qa_dialog).setToolTip("Run Dataset Quality Audit (Ctrl+T)")
        tb.addAction("Export", self.open_export_dialog).setToolTip("Export Dataset / Render Video (Ctrl+E)")

    def _act(self, menu: QMenu, title: str, shortcut: Optional[str], slot) -> QAction:
        act = QAction(title, self)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
            act.setShortcutContext(Qt.WindowShortcut)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    def _setup_shortcuts(self) -> None:
        shortcuts = [
            ("Space", self.toggle_play_pause),
            ("Right", self.step_forward),
            ("Left", self.step_backward),
            ("Shift+Right", lambda: self.seek_frame(self.current_frame + 10)),
            ("Shift+Left", lambda: self.seek_frame(self.current_frame - 10)),
            ("Alt+Right", self.jump_next_keyframe),
            ("Alt+Left", self.jump_prev_keyframe),
            ("Home", lambda: self.seek_frame(0)),
            ("End", lambda: self.seek_frame(max(0, self.video_provider.total_frames - 1))),
            ("Escape", self._on_escape_pressed),
        ]
        for key, slot in shortcuts:
            act = QAction(self)
            act.setShortcut(QKeySequence(key))
            act.setShortcutContext(Qt.WindowShortcut)
            act.triggered.connect(slot)
            self.addAction(act)

    def _bind_signals(self) -> None:
        self.video_provider.frame_ready.connect(self._on_frame_ready)
        self.video_provider.video_loaded.connect(self._on_video_loaded)
        self.video_provider.error.connect(lambda e: QMessageBox.critical(self, "Media Error", e))

        self.canvas.box_created.connect(self._on_canvas_box_created)
        self.canvas.box_modified.connect(self._on_canvas_box_modified)
        self.canvas.box_selected.connect(self._on_canvas_box_selected)
        self.canvas.box_deleted.connect(lambda *args: self.delete_active_box())
        self.canvas.mouse_pos_changed.connect(lambda x, y: self.lbl_status_cursor.setText(f"XY: {x}, {y}"))
        self.canvas.zoom_changed.connect(lambda z: self.lbl_status_zoom.setText(f"{z * 100:.0f}%"))

        self.timeline.frame_changed.connect(self.seek_frame)
        self.timeline.play_pause_toggled.connect(self.toggle_play_pause)
        self.timeline.step_forward_requested.connect(self.step_forward)
        self.timeline.step_backward_requested.connect(self.step_backward)
        self.timeline.jump_delta_requested.connect(lambda d: self.seek_frame(self.current_frame + d))
        self.timeline.prev_keyframe_requested.connect(self.jump_prev_keyframe)
        self.timeline.next_keyframe_requested.connect(self.jump_next_keyframe)
        self.timeline.zoom_state_changed.connect(self.track_lanes.sync_timeline_zoom)

        self.track_lanes.track_selected.connect(self._select_track)
        self.track_lanes.frame_seek_requested.connect(self.seek_frame)

        self.panel_objects.track_selected.connect(self._select_track)
        self.panel_objects.track_visibility_toggled.connect(lambda *args: self.redraw_annotations())
        self.panel_objects.track_lock_toggled.connect(lambda *args: self.redraw_annotations())
        self.panel_objects.track_delete_requested.connect(self._delete_track_by_id)
        self.panel_objects.tracks_merge_requested.connect(self._merge_tracks_dialog)
        self.panel_objects.track_split_requested.connect(self._split_track_dialog)

        self.panel_properties.class_changed.connect(self._on_property_class_changed)
        self.panel_properties.lock_toggled.connect(self._on_property_lock_changed)
        self.panel_properties.occlusion_toggled.connect(self._on_property_occlusion_changed)
        self.panel_properties.outside_toggled.connect(self._on_property_outside_changed)
        self.panel_properties.jump_frame_requested.connect(self.seek_frame)
        self.panel_properties.split_track_requested.connect(self._split_track_dialog)
        self.panel_properties.terminate_tail_requested.connect(self.terminate_active_track)
        self.panel_properties.delete_track_requested.connect(self._delete_track_by_id)

        self.panel_classes.class_created.connect(self._on_class_catalog_changed)
        self.panel_classes.class_renamed.connect(self._on_class_catalog_changed)
        self.panel_classes.class_color_changed.connect(self._on_class_catalog_changed)
        self.panel_classes.class_deleted.connect(self._on_class_catalog_changed)
        self.panel_classes.class_selected.connect(self._on_class_selected)

        self.panel_models.auto_tag_single_requested.connect(self._on_model_auto_tag)
        self.panel_models.batch_track_requested.connect(self._on_model_batch_track)
        self.panel_models.batch_cancel_requested.connect(self._cancel_batch_tracking)
        self.panel_models.model_loaded.connect(self._on_model_loaded)

    # ------------------------------------------------------------------
    # Drag & Drop Support
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = urls[0].toLocalFile()
        if not local_path or not os.path.exists(local_path):
            return
        if local_path.lower().endswith(".dlm"):
            self.open_project_path(local_path)
        elif os.path.isdir(local_path) or local_path.lower().endswith(VIDEO_EXTENSIONS + IMAGE_EXTENSIONS):
            self.open_media_path(local_path)
        else:
            QMessageBox.warning(self, "Unsupported File", f"Cannot open dropped item:\n{local_path}")

    # ------------------------------------------------------------------
    # State & Helpers
    # ------------------------------------------------------------------
    def _update_window_title(self) -> None:
        proj = os.path.basename(self.project_manager.project_path) if self.project_manager.project_path else "Untitled"
        dirty = " *" if self.history_manager.is_dirty else ""
        media = os.path.basename(self.video_provider.source_path) if self.video_provider.source_path else ""
        if media:
            self.setWindowTitle(f"{proj}{dirty} — {media} | {APP_TITLE}")
        else:
            self.setWindowTitle(f"{proj}{dirty} | {APP_TITLE}")

    def _on_history_changed(self, can_undo: bool, can_redo: bool) -> None:
        self.act_undo.setEnabled(can_undo)
        self.act_redo.setEnabled(can_redo)
        u_desc = self.history_manager.last_undo_description
        r_desc = self.history_manager.last_redo_description
        self.act_undo.setText(f"Undo: {u_desc}" if u_desc else "Undo")
        self.act_redo.setText(f"Redo: {r_desc}" if r_desc else "Redo")
        self._update_window_title()

    def _on_toggle_crosshair(self, enabled: bool) -> None:
        self.settings["show_crosshair"] = enabled
        self.canvas.set_crosshair_visible(enabled)
        self._save_settings()

    def _on_onion_mode_changed(self, index: int) -> None:
        modes = [OnionSkinMode.DISABLED, OnionSkinMode.PREVIOUS, OnionSkinMode.NEXT, OnionSkinMode.BOTH]
        mode = modes[index] if 0 <= index < len(modes) else OnionSkinMode.DISABLED
        self.canvas.set_onion_skin_mode(mode)
        if self.current_frame_bgr is not None:
            prev_bgr = self.video_provider.get_frame_at(self.current_frame - 1) if mode != OnionSkinMode.DISABLED else None
            next_bgr = self.video_provider.get_frame_at(self.current_frame + 1) if mode != OnionSkinMode.DISABLED else None
            self.canvas.set_onion_skin(prev_bgr, next_bgr, mode=mode, opacity=self.canvas.onion_opacity)

    def _on_model_loaded(self, path: str, device_name: str) -> None:
        self.lbl_status_device.setText(f"AI: {os.path.basename(path)} ({device_name})")
        self.status_bar.showMessage(f"Loaded YOLO model '{os.path.basename(path)}' on {device_name}.")

    def _on_class_selected(self, class_id: int, class_name: str) -> None:
        self.active_class_id = class_id
        self.active_class_name = class_name
        self.canvas.set_active_class(class_id, class_name, get_track_color(class_id + 1))
        self.lbl_status_class.setText(f"Class: {class_name}")
        self.status_bar.showMessage(f"Active drawing class: {class_name} (ID #{class_id})")

    def _refresh_recent_menu(self) -> None:
        self.menu_recent.clear()
        recents = self.project_manager.get_recent_projects()
        if not recents:
            empty_act = self.menu_recent.addAction("(No recent projects)")
            empty_act.setEnabled(False)
            return
        for path in recents:
            act = self.menu_recent.addAction(os.path.basename(path))
            act.setToolTip(path)
            act.triggered.connect(lambda _=False, p=path: self.open_project_path(p))

    # ------------------------------------------------------------------
    # Media & Project I/O
    # ------------------------------------------------------------------
    def open_media(self) -> None:
        exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS + IMAGE_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video or Image File",
            "",
            f"Media Files ({exts});;All Files (*)",
        )
        if path:
            self.open_media_path(path)

    def open_image_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Image Sequence Folder")
        if folder:
            self.open_media_path(folder)

    def open_media_path(self, path: str) -> None:
        self.play_timer.stop()
        self.timeline.set_playback_active(False)
        if self.video_provider.open_source(path):
            self.project_manager.video_metadata.source_path = path
            self._update_window_title()

    def _on_video_loaded(self, total: int, fps: float, w: int, h: int, fmt: str) -> None:
        self.timeline.set_video_metadata(total, fps)
        self.track_lanes.set_video_meta(total)

        ms = max(10, int(1000.0 / max(1.0, fps or 30.0)))
        self.play_timer.setInterval(ms)
        self.canvas.fit_to_window()

        self.project_manager.video_metadata.total_frames = total
        self.project_manager.video_metadata.fps = fps
        self.project_manager.video_metadata.width = w
        self.project_manager.video_metadata.height = h
        self.project_manager.video_metadata.codec = fmt

        self.status_bar.showMessage(
            f"Loaded: {os.path.basename(self.video_provider.source_path)} [{w}×{h} @ {fps:.2f} FPS, {total:,} frames]"
        )

    def _on_frame_ready(self, frame_idx: int, frame_bgr: np.ndarray) -> None:
        self.current_frame = frame_idx
        self.current_frame_bgr = frame_bgr

        onion_active = self.canvas.onion_mode != OnionSkinMode.DISABLED
        prev_bgr = self.video_provider.get_frame_at(frame_idx - 1) if onion_active and frame_idx > 0 else None
        next_bgr = (
            self.video_provider.get_frame_at(frame_idx + 1)
            if onion_active and frame_idx < self.video_provider.total_frames - 1
            else None
        )

        self.canvas.set_frames(frame_bgr, prev_bgr, next_bgr)
        self.canvas.set_frame_index(frame_idx)
        self.timeline.set_frame(frame_idx)
        self.track_lanes.set_current_frame(frame_idx)

        is_playing = self.play_timer.isActive()
        self.redraw_annotations(lightweight=is_playing)

    def seek_frame(self, frame_idx: int) -> None:
        if self.video_provider.is_opened:
            self.video_provider.seek(frame_idx)

    def step_forward(self) -> None:
        if self.current_frame < self.video_provider.total_frames - 1:
            self.seek_frame(self.current_frame + 1)
        else:
            self.play_timer.stop()
            self.timeline.set_playback_active(False)
            self.redraw_annotations(lightweight=False)

    def step_backward(self) -> None:
        if self.current_frame > 0:
            self.seek_frame(self.current_frame - 1)

    def toggle_play_pause(self) -> None:
        if not self.video_provider.is_opened:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.timeline.set_playback_active(False)
            self.redraw_annotations(lightweight=False)
        else:
            self.play_timer.start()
            self.timeline.set_playback_active(True)

    def jump_prev_keyframe(self) -> None:
        with self.annotation_manager.lock:
            kfs = [f for f in self.annotation_manager.get_all_keyframes() if f < self.current_frame]
        if kfs:
            self.seek_frame(max(kfs))

    def jump_next_keyframe(self) -> None:
        with self.annotation_manager.lock:
            kfs = [f for f in self.annotation_manager.get_all_keyframes() if f > self.current_frame]
        if kfs:
            self.seek_frame(min(kfs))

    # ------------------------------------------------------------------
    # Annotation Rendering & Editing
    # ------------------------------------------------------------------
    def redraw_annotations(self, lightweight: bool = False) -> None:
        """Clears and re-renders bounding boxes for the current frame."""
        for item in list(self.canvas.scene.items()):
            if isinstance(item, AnnotationBBoxItem):
                self.canvas.scene.removeItem(item)

        with self.annotation_manager.lock:
            boxes = self.annotation_manager.get_annotations(
                self.current_frame, visible_only=True, include_outside=False
            )
            track_count = len(self.track_manager.tracks)

        w = float(self.video_provider.width if self.video_provider.width > 0 else self.canvas.image_width)
        h = float(self.video_provider.height if self.video_provider.height > 0 else self.canvas.image_height)
        scene_bounds = QRectF(0.0, 0.0, max(1.0, w), max(1.0, h)) if (w > 0 and h > 0) else None

        for b in boxes:
            track = self.track_manager.get_track(b.track_id)
            is_locked = track.locked if track else False

            item = AnnotationBBoxItem(
                rect=QRectF(float(b.x), float(b.y), float(b.width), float(b.height)),
                class_id=b.class_id,
                label=b.class_name,
                track_id=b.track_id,
                confidence=b.confidence,
                occluded=b.occluded,
                keyframe=b.is_keyframe,
                annotation=b,
                frame_index=self.current_frame,
                is_locked=is_locked,
            )
            item.setZValue(20.0)
            if scene_bounds:
                item.set_bounds_limit(scene_bounds)
            self.canvas.scene.addItem(item)
            if b.track_id == self.active_track_id:
                item.setSelected(True)

        self.lbl_status_counts.setText(f"{track_count} tracks | {len(boxes)} boxes")

        if not lightweight:
            self.timeline.set_keyframes(self.annotation_manager.get_all_keyframes())
            if self.track_lanes.isVisible():
                self.track_lanes.refresh()
            self.panel_objects.refresh()
            self.panel_properties.set_target(self.active_track_id, self.current_frame)
            self.panel_classes.refresh()

    def _on_canvas_box_created(self, x: float, y: float, w: float, h: float) -> None:
        if w <= 3.0 or h <= 3.0:
            return

        new_track_id = self.track_manager.get_next_track_id()
        self.active_track_id = new_track_id

        new_ann = Annotation(
            track_id=new_track_id,
            class_id=self.active_class_id,
            class_name=self.active_class_name,
            frame_index=self.current_frame,
            x=float(x),
            y=float(y),
            width=float(w),
            height=float(h),
            is_keyframe=True,
            source=AnnotationSource.MANUAL,
        )

        self.history_manager.execute(AddAnnotationCommand(new_ann))
        self._select_track(new_track_id)
        self.redraw_annotations()
        self.status_bar.showMessage(
            f"Created Track #{new_track_id} ({self.active_class_name}) on frame {self.current_frame}."
        )

    def _on_canvas_box_modified(self, item: Any) -> None:
        """Commits drag/resize/nudge changes with exact pre-edit snapshot for Undo."""
        if item is None:
            return

        if isinstance(item, AnnotationBBoxItem):
            x, y, w, h = item.get_coordinates()
            prev_ann = getattr(item, "last_previous_annotation", None)
            base_ann = prev_ann if isinstance(prev_ann, Annotation) else (
                item._annotation if isinstance(item._annotation, Annotation) else None
            )
            if base_ann is None:
                return
            updated = base_ann.copy()
            updated.x, updated.y, updated.width, updated.height = float(x), float(y), float(w), float(h)
            updated.frame_index = self.current_frame
            updated.is_keyframe = True
            updated.interpolated = False
            self.history_manager.execute(
                UpdateAnnotationCommand(
                    new_annotation=updated,
                    previous_annotation=prev_ann if isinstance(prev_ann, Annotation) else None,
                    description=f"Move/Resize #{updated.track_id} on frame {self.current_frame}",
                )
            )
            item._annotation = updated
            item.last_previous_annotation = None
            self.panel_properties.set_target(updated.track_id, self.current_frame)
            self.timeline.set_keyframes(self.annotation_manager.get_all_keyframes())
        elif isinstance(item, Annotation):
            self.history_manager.execute(UpdateAnnotationCommand(item))

    def _on_canvas_box_selected(self, target: Any) -> None:
        self._select_track(target)

    def propagate_boxes_forward(self, num_frames: int) -> None:
        total_f = self.video_provider.total_frames
        if total_f <= 0:
            return

        cur_f = self.current_frame
        target_f = min(cur_f + num_frames, total_f - 1)
        if target_f == cur_f:
            self.status_bar.showMessage("Already at the final frame of the video.")
            return

        with self.annotation_manager.lock:
            current_boxes = self.annotation_manager.get_annotations(cur_f, visible_only=True, include_outside=False)

        if not current_boxes:
            self.seek_frame(target_f)
            self.status_bar.showMessage(f"Advanced {num_frames} frame(s) to frame {target_f}.")
            return

        self.history_manager.begin_transaction(f"Propagate {len(current_boxes)} box(es) +{num_frames} frames")
        try:
            with self.annotation_manager.lock:
                for f in range(cur_f + 1, target_f + 1):
                    is_dest = f == target_f
                    for box in current_boxes:
                        track = self.track_manager.get_track(box.track_id)
                        if track and track.locked:
                            continue
                        carried = box.copy()
                        carried.frame_index = f
                        carried.is_keyframe = is_dest
                        carried.interpolated = not is_dest
                        carried.source = AnnotationSource.MANUAL if is_dest else AnnotationSource.INTERPOLATED
                        self.history_manager.execute(AddAnnotationCommand(carried))
            self.history_manager.commit_transaction()
        except Exception:
            self.history_manager.rollback_transaction()
            raise

        self.seek_frame(target_f)
        self.status_bar.showMessage(
            f"Propagated {len(current_boxes)} box(es) +{num_frames} frame(s) → Frame {target_f}."
        )

    def _select_track(self, track_id: Any) -> None:
        if hasattr(track_id, "track_id"):
            track_id = track_id.track_id
        elif hasattr(track_id, "annotation") and hasattr(track_id.annotation, "track_id"):
            track_id = track_id.annotation.track_id

        if track_id is None:
            return

        tid = int(track_id)
        self.active_track_id = tid
        track = self.track_manager.get_track(tid)
        if track:
            self.active_class_id = track.class_id
            self.active_class_name = track.class_name
            self.lbl_status_class.setText(f"Class: {track.class_name}")

        self.panel_objects.set_active_track(tid)
        self.panel_properties.set_target(tid, self.current_frame)
        self.track_lanes.set_active_track(tid)

        for it in self.canvas.scene.items():
            if isinstance(it, AnnotationBBoxItem):
                it.setSelected(it.track_id == tid)

    def terminate_active_track(self) -> None:
        purged = CadenceEngine.terminate_track(
            manager=self.annotation_manager,
            history=self.history_manager,
            track_id=self.active_track_id,
            current_frame=self.current_frame,
        )
        self.redraw_annotations()
        self.status_bar.showMessage(
            f"Terminated #{self.active_track_id} at frame {self.current_frame} (purged {len(purged)} future frames)."
        )

    def toggle_occluded(self) -> None:
        occ = CadenceEngine.toggle_occlusion(
            self.annotation_manager, self.history_manager, self.active_track_id, self.current_frame
        )
        self.redraw_annotations()
        self.status_bar.showMessage(f"Track #{self.active_track_id} Occluded: {occ}")

    def toggle_outside(self) -> None:
        out = CadenceEngine.toggle_outside(
            self.annotation_manager, self.history_manager, self.active_track_id, self.current_frame
        )
        self.redraw_annotations()
        self.status_bar.showMessage(f"Track #{self.active_track_id} Outside: {out}")

    def interpolate_active_track(self) -> None:
        with self.annotation_manager.lock:
            track = self.track_manager.get_track(self.active_track_id)
            if not track:
                return
            prev_kf = track.find_prev_keyframe(self.current_frame)
            if prev_kf is None:
                QMessageBox.warning(
                    self, "Interpolation", f"No preceding keyframe for Track #{self.active_track_id}."
                )
                return
            generated = InterpolationEngine.interpolate_range(
                self.annotation_manager, self.active_track_id, prev_kf, self.current_frame
            )

        self.redraw_annotations()
        self.status_bar.showMessage(
            f"Interpolated {len(generated)} frames between {prev_kf} and {self.current_frame}."
        )

    def step_visual_tracker(self) -> None:
        next_idx = self.current_frame + 1
        if next_idx >= self.video_provider.total_frames or self.current_frame_bgr is None:
            return

        next_img = self.video_provider.get_frame_at(next_idx)
        if next_img is None:
            return

        success, ann, msg = VisualTracker.step_forward_track(
            manager=self.annotation_manager,
            track_id=self.active_track_id,
            source_frame=self.current_frame,
            target_frame=next_idx,
            source_img=self.current_frame_bgr,
            target_img=next_img,
            tracker_type=TrackerType.CSRT,
        )
        if success and ann is not None:
            # Record in undo stack so Ctrl+Z rolls back the tracked step cleanly
            self.history_manager.execute(
                AddAnnotationCommand(ann, description=f"CSRT track #{ann.track_id} → frame {next_idx}")
            )
            self.seek_frame(next_idx)
            self.status_bar.showMessage(msg)
        else:
            QMessageBox.warning(self, "Tracker Lost Lock", msg)

    # ------------------------------------------------------------------
    # AI Detection & Batch ByteTrack
    # ------------------------------------------------------------------
    def auto_tag_current_frame(self) -> None:
        if not self.detector.is_available or not self.detector.is_loaded:
            self.sidebar_tabs.setCurrentWidget(self.panel_models)
            self.panel_models._on_auto_tag_clicked()
            return
        if self.current_frame_bgr is None:
            QMessageBox.warning(self, "Auto-Tag", "Open a video or image first.")
            return
        conf = self.panel_models.sld_conf.value() / 100.0
        iou = self.panel_models.sld_iou.value() / 100.0
        self._on_model_auto_tag(conf, iou, [])

    def _on_model_auto_tag(self, conf: float, iou: float, allowed: Optional[list]) -> None:
        if self.current_frame_bgr is None:
            QMessageBox.warning(self, "Auto-Tag", "Open a video or image first.")
            return
        if not self.detector.is_loaded:
            QMessageBox.warning(self, "Auto-Tag", "Load YOLO model weights (.pt) first.")
            return

        allowed_ids = allowed if allowed else None
        boxes = self.detector.detect_frame(self.current_frame_bgr, self.current_frame, conf, iou, allowed_ids)
        if not boxes:
            self.status_bar.showMessage(f"No objects detected on frame {self.current_frame} (conf >= {conf:.2f}).")
            return

        self.history_manager.begin_transaction(f"AI Auto-Tag ({len(boxes)} boxes)")
        try:
            for b in boxes:
                b.track_id = self.track_manager.get_next_track_id()
                self.history_manager.execute(AddAnnotationCommand(b))
                self._ensure_class_in_catalog(b.class_id, b.class_name)
            self.history_manager.commit_transaction()
        except Exception:
            self.history_manager.rollback_transaction()
            raise

        self._sync_class_combos()
        self.redraw_annotations()
        self.status_bar.showMessage(f"AI Auto-Tagged {len(boxes)} targets on frame {self.current_frame}.")

    def _ensure_class_in_catalog(self, class_id: int, class_name: str) -> None:
        if class_id not in self.project_manager.classes:
            self.project_manager.classes[class_id] = ClassCatalogEntry(
                class_id=class_id,
                name=class_name.lower(),
                color=get_track_hex(class_id + 1),
            )
            self.panel_classes.set_classes(self.project_manager.classes)

    def open_batch_tracking(self) -> None:
        self.sidebar_tabs.setCurrentWidget(self.panel_models)
        self.panel_models._on_batch_track_clicked()

    def _on_model_batch_track(self, conf: float, iou: float, allowed: Optional[list]) -> None:
        if not self.video_provider.source_path or self.video_provider.is_sequence:
            QMessageBox.warning(self, "Batch Track", "Batch tracking requires an open video container file.")
            return

        s, ok1 = QInputDialog.getInt(
            self, "Batch ByteTrack Range", "Start Frame:", self.current_frame, 0, self.video_provider.total_frames - 1
        )
        if not ok1:
            return
        e, ok2 = QInputDialog.getInt(
            self, "Batch ByteTrack Range", "End Frame:", self.video_provider.total_frames - 1, s, self.video_provider.total_frames - 1
        )
        if not ok2:
            return

        bt_params = self.panel_models.get_tracker_params()
        self.panel_models.start_batch_hud()
        self.batch_worker = BatchAutoTrackWorker(
            weights_path=self.detector.weights_path,
            video_path=self.video_provider.source_path,
            annotation_manager=self.annotation_manager,
            start_frame=s,
            end_frame=e,
            conf_thresh=conf,
            iou_thresh=iou,
            allowed_classes=allowed if allowed else None,
            preferred_device=self.panel_models.cmb_device.currentText(),
            track_thresh=float(bt_params["track_thresh"]),
            track_buffer=int(bt_params["track_buffer"]),
            match_thresh=float(bt_params["match_thresh"]),
            frame_stride=int(bt_params["frame_stride"]),
        )
        self.batch_worker.progress.connect(self.panel_models.update_batch_hud)
        self.batch_worker.finished.connect(self._on_batch_finished)
        self.batch_worker.error.connect(self._on_batch_error)
        self.batch_worker.start()

    def _cancel_batch_tracking(self) -> None:
        if self.batch_worker and self.batch_worker.isRunning():
            self.batch_worker.cancel()

    def _on_batch_finished(self, frames_done: int, tracks_done: int) -> None:
        self.panel_models.finish_batch_hud(f"Done: {frames_done} frames, {tracks_done} tracks.")
        self.redraw_annotations()
        QMessageBox.information(
            self,
            "Batch ByteTrack Complete",
            f"Processed {frames_done:,} frame(s).\nCreated/updated {tracks_done:,} unique track(s).",
        )

    def _on_batch_error(self, err: str) -> None:
        self.panel_models.finish_batch_hud("Batch tracking failed.", is_error=True)
        QMessageBox.critical(self, "Batch Tracking Error", err)

    # ------------------------------------------------------------------
    # Dialogs & Importers
    # ------------------------------------------------------------------
    def import_yolo(self, is_track_format: bool = False) -> None:
        if not self.video_provider.is_opened:
            QMessageBox.warning(self, "Import YOLO", "Open the corresponding video or image sequence first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select YOLO Labels Directory")
        if not folder:
            return
        id_to_class = {cid: entry.name for cid, entry in self.project_manager.classes.items()}
        count = import_yolo_txt(
            self.annotation_manager,
            folder,
            self.video_provider.width,
            self.video_provider.height,
            id_to_class,
            is_track_format=is_track_format,
        )
        self.redraw_annotations()
        QMessageBox.information(self, "Import Complete", f"Imported {count:,} YOLO annotation(s).")

    def import_coco(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import COCO JSON", "", "JSON Files (*.json)")
        if not path:
            return
        count = import_coco_json(self.annotation_manager, path)
        self.redraw_annotations()
        QMessageBox.information(self, "Import Complete", f"Imported {count:,} COCO annotation(s).")

    def import_mot(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import MOT Challenge File", "", "Text Files (*.txt)")
        if not path:
            return
        count = import_mot_challenge(
            self.annotation_manager,
            path,
            default_class_id=self.active_class_id,
            default_class_name=self.active_class_name,
        )
        self.redraw_annotations()
        QMessageBox.information(self, "Import Complete", f"Imported {count:,} MOT annotation(s).")

    def open_qa_dialog(self) -> None:
        dlg = ValidationDialog(
            manager=self.annotation_manager,
            img_width=self.video_provider.width,
            img_height=self.video_provider.height,
            total_frames=self.video_provider.total_frames,
            fps=self.video_provider.fps,
            parent=self,
        )
        dlg.jump_to_frame_requested.connect(lambda f, tid: (self.seek_frame(f), self._select_track(tid)))
        dlg.exec()

    def open_export_dialog(self) -> None:
        class_catalog = {entry.name: cid for cid, entry in self.project_manager.classes.items()}
        dlg = ExportDialog(self.annotation_manager, self.video_provider, class_catalog, self)
        dlg.exec()

    def open_settings_dialog(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            self.settings = dlg.get_settings()
            self._save_settings()
            self.video_provider.set_cache_limit_mb(int(self.settings["cache_size_mb"]))
            self.project_manager.start_autosave_daemon(int(self.settings["autosave_interval_sec"]))
            self._apply_settings_to_ui()
            self.status_bar.showMessage("Preferences saved.")

    def show_shortcuts_dialog(self) -> None:
        QMessageBox.information(
            self,
            "FrameTag Suite — Keyboard Shortcuts",
            "<b>Annotation & Workflow</b><br>"
            "• <b>Left / Right Drag</b>: Draw new bounding box<br>"
            "• <b>Arrow Keys</b> (in Select): Nudge box (Shift = 5px)<br>"
            "• <b>D</b> / <b>F</b>: Propagate boxes +1 / +20 frames<br>"
            "• <b>E</b>: Terminate active track at current frame<br>"
            "• <b>I</b>: Interpolate from previous keyframe<br>"
            "• <b>Enter</b>: Step-track forward with CSRT (+1)<br>"
            "• <b>X</b> / <b>O</b>: Toggle Occluded / Outside<br>"
            "• <b>Delete</b> / <b>Shift+Delete</b>: Delete box / entire track<br><br>"
            "<b>Navigation & View</b><br>"
            "• <b>Space</b>: Play / Pause<br>"
            "• <b>Left / Right</b>: Step 1 frame (Shift = 10, Alt = Keyframe)<br>"
            "• <b>Home / End</b>: First / Last frame<br>"
            "• <b>Mouse Wheel</b>: Zoom canvas | <b>Middle Drag</b>: Pan<br>"
            "• <b>Shift+F</b> / <b>1</b>: Fit window / 100% scale<br>"
            "• <b>Ctrl+Z / Ctrl+Y</b>: Undo / Redo",
        )

    def show_about_dialog(self) -> None:
        QMessageBox.about(
            self,
            "About FrameTag Suite",
            "<h3>FrameTag Suite v2.0</h3>"
            "<p>High-performance desktop workstation for video annotation, "
            "multi-object tracking (ByteTrack &amp; CSRT), and automated "
            "computer vision dataset curation.</p>"
            "<p><a href='https://github.com/ARTESHMAN/FrameTag-Suite'>github.com/ARTESHMAN/FrameTag-Suite</a></p>",
        )

    # ------------------------------------------------------------------
    # Track Editing Operations (All Undoable)
    # ------------------------------------------------------------------
    def purge_interval(self) -> None:
        dlg = IntervalPurgeDialog(
            self.current_frame,
            max(1, self.video_provider.total_frames),
            self.active_track_id if self.track_manager.get_track(self.active_track_id) else None,
            self.active_class_name,
            self,
        )
        if dlg.exec():
            s, e, scope = dlg.get_results()
            tid = self.active_track_id if scope == "track" else None
            cid = self.active_class_id if scope == "class" else None
            cmd = DeleteIntervalCommand(start_frame=s, end_frame=e, track_id=tid, class_id=cid)
            self.history_manager.execute(cmd)
            self.redraw_annotations()
            self.status_bar.showMessage(
                f"Purged {len(cmd.purged_annotations)} annotation(s) across [{s}, {e}] (scope: {scope})."
            )

    def delete_active_box(self) -> None:
        if self.annotation_manager.get_annotation(self.current_frame, self.active_track_id) is None:
            return
        self.history_manager.execute(RemoveAnnotationCommand(self.current_frame, self.active_track_id))
        self.redraw_annotations()

    def delete_entire_track(self) -> None:
        if self.track_manager.get_track(self.active_track_id) is None:
            return
        self._delete_track_by_id(self.active_track_id)

    def _delete_track_by_id(self, track_id: int) -> None:
        if self.track_manager.get_track(track_id) is None:
            return
        reply = QMessageBox.question(
            self,
            "Delete Track",
            f"Permanently delete Track #{track_id} across all frames?\n(You can Undo with Ctrl+Z.)",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.history_manager.execute(DeleteTrackCommand(track_id))
            remaining = self.track_manager.get_all_tracks()
            self.active_track_id = remaining[0].track_id if remaining else 1
            self.redraw_annotations()

    def _split_track_dialog(self, track_id: int) -> None:
        try:
            cmd = SplitTrackCommand(track_id, self.current_frame)
            if self.history_manager.execute(cmd):
                self.redraw_annotations()
                QMessageBox.information(
                    self,
                    "Track Split",
                    f"Split Track #{track_id} into #{cmd.actual_new_id} at frame {self.current_frame}.",
                )
        except Exception as e:
            QMessageBox.critical(self, "Split Error", str(e))

    def _merge_tracks_dialog(self, s_id: int, t_id: int) -> None:
        overlap = self.track_manager.detect_temporal_overlap(s_id, t_id)
        strategy = MergeStrategy.FAIL_ON_CONFLICT
        if overlap:
            dlg = MergeConflictDialog(s_id, t_id, overlap, self)
            if not dlg.exec():
                return
            res_strat = dlg.get_resolution_strategy()
            if res_strat is None:
                return
            strategy = res_strat

        try:
            cmd = MergeTrackCommand(s_id, t_id, strategy=strategy)
            if self.history_manager.execute(cmd):
                self._select_track(t_id)
                self.redraw_annotations()
                QMessageBox.information(
                    self,
                    "Track Merge",
                    f"Merged Track #{s_id} into #{t_id} ({len(overlap)} overlapping frame(s)).",
                )
        except Exception as e:
            QMessageBox.critical(self, "Merge Error", str(e))

    def undo(self) -> None:
        cmd = self.history_manager.undo()
        if cmd:
            self.redraw_annotations()
            self.status_bar.showMessage(f"Undo: {cmd.description}")

    def redo(self) -> None:
        cmd = self.history_manager.redo()
        if cmd:
            self.redraw_annotations()
            self.status_bar.showMessage(f"Redo: {cmd.description}")

    # ------------------------------------------------------------------
    # Project Persistence & Recovery
    # ------------------------------------------------------------------
    def save_project(self) -> bool:
        if not self.project_manager.project_path:
            return self.save_project_as()
        try:
            p = self.project_manager.save_project()
            self.project_manager.clear_recoveries()
            self._refresh_recent_menu()
            self._update_window_title()
            self.status_bar.showMessage(f"Project saved: {p}")
            return True
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save project:\n{e}")
            return False

    def save_project_as(self) -> bool:
        f, _ = QFileDialog.getSaveFileName(
            self, "Save FrameTag Project", "project.dlm", "FrameTag Project (*.dlm)"
        )
        if not f:
            return False
        if not f.lower().endswith(".dlm"):
            f += ".dlm"
        try:
            p = self.project_manager.save_project(f)
            self.project_manager.clear_recoveries()
            self._refresh_recent_menu()
            self._update_window_title()
            self.status_bar.showMessage(f"Project saved: {p}")
            return True
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save project:\n{e}")
            return False

    def open_project(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self, "Open FrameTag Project", "", "FrameTag Project (*.dlm)"
        )
        if f:
            self.open_project_path(f)

    def open_project_path(self, filepath: str) -> None:
        try:
            self.project_manager.load_project(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Open Project Error", f"Failed to open project:\n{e}")
            return

        src = self.project_manager.video_metadata.source_path
        if src and os.path.exists(src):
            self.video_provider.open_source(src)
        elif src:
            QMessageBox.warning(
                self,
                "Media Missing",
                f"Project loaded, but source media was not found:\n{src}\n\n"
                "Use File → Open Media File to relink it.",
            )
        self.panel_classes.set_classes(self.project_manager.classes)
        self._sync_class_combos()
        self._refresh_recent_menu()
        self._update_window_title()
        self.redraw_annotations()
        self.status_bar.showMessage(f"Loaded project: {filepath}")

    def _check_for_crash_recovery(self) -> None:
        recoveries = self.project_manager.detect_available_recoveries()
        if not recoveries:
            return
        rec = recoveries[0]
        reply = QMessageBox.question(
            self,
            "Crash Recovery Available",
            f"An autosaved session from {rec.formatted_time} was found "
            f"({rec.track_count} track(s), {rec.frame_count} annotation(s)).\n\n"
            "Restore this session?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            try:
                self.project_manager.restore_recovery(rec)
                src = self.project_manager.video_metadata.source_path
                if src and os.path.exists(src):
                    self.video_provider.open_source(src)
                self.panel_classes.set_classes(self.project_manager.classes)
                self._sync_class_combos()
                self.redraw_annotations()
                self.status_bar.showMessage("Restored session from autosave recovery.")
            except Exception as e:
                QMessageBox.warning(self, "Recovery Failed", f"Could not restore recovery:\n{e}")

    def _sync_class_combos(self) -> None:
        classes_map = {cid: entry.name for cid, entry in self.project_manager.classes.items()}
        self.panel_properties.update_classes(classes_map)

    def _on_class_catalog_changed(self, *args) -> None:
        self._sync_class_combos()
        self.redraw_annotations()

    def _on_property_class_changed(self, track_id: int, cid: int, cname: str) -> None:
        track = self.track_manager.get_track(track_id)
        if not track or (track.class_id == cid and track.class_name == cname):
            return
        self.active_class_id = cid
        self.active_class_name = cname
        self.history_manager.execute(ChangeTrackClassCommand(track_id, cid, cname))
        self.redraw_annotations()

    def _on_property_lock_changed(self, track_id: int, locked: bool) -> None:
        with self.annotation_manager.lock:
            track = self.track_manager.get_track(track_id)
            if track:
                track.locked = locked
        self.redraw_annotations()

    def _on_property_occlusion_changed(self, track_id: int, occluded: bool) -> None:
        ann = self.annotation_manager.get_annotation(self.current_frame, track_id)
        if ann and ann.occluded != occluded:
            updated = ann.copy()
            updated.occluded = occluded
            self.history_manager.execute(UpdateAnnotationCommand(updated, description=f"Set occluded={occluded} #{track_id}"))
            self.redraw_annotations()

    def _on_property_outside_changed(self, track_id: int, outside: bool) -> None:
        ann = self.annotation_manager.get_annotation(self.current_frame, track_id)
        if ann and ann.outside != outside:
            updated = ann.copy()
            updated.outside = outside
            self.history_manager.execute(UpdateAnnotationCommand(updated, description=f"Set outside={outside} #{track_id}"))
            self.redraw_annotations()

    def _apply_initial_window_geometry(self) -> None:
        """Fits initial window cleanly inside the active monitor's available area."""
        self.setMinimumSize(820, 560)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1440, max(820, int(avail.width() * 0.90)))
            h = min(880, max(560, int(avail.height() * 0.88)))
            self.resize(w, h)
            x = avail.x() + (avail.width() - w) // 2
            y = avail.y() + (avail.height() - h) // 2
            self.move(x, y)
            self._normal_geometry = self.geometry()
        else:
            self.resize(1280, 760)

    def _on_window_geometry_settled(self) -> None:
        """Re-fits canvas and refreshes timeline/lanes once Qt finishes a state transition."""
        if self.canvas._auto_fit and self.canvas.image_width > 0:
            self.canvas.fit_to_view()
        else:
            self.canvas.viewport().update()
        self.timeline.canvas.update()
        if self.track_lanes.isVisible():
            self.track_lanes.canvas.update()

    def _on_toggle_lanes(self, visible: bool) -> None:
        self.track_lanes.setVisible(visible)
        QTimer.singleShot(30, self._on_window_geometry_settled)

    def toggle_fullscreen(self) -> None:
        """Toggles fullscreen while preserving exact pre-fullscreen maximized/normal geometry."""
        if self.isFullScreen():
            if self._was_maximized_before_fs:
                self.showMaximized()
            else:
                self.showNormal()
                if self._normal_geometry is not None:
                    self.setGeometry(self._normal_geometry)
        else:
            self._was_maximized_before_fs = self.isMaximized()
            if not self._was_maximized_before_fs:
                self._normal_geometry = self.geometry()
            self.showFullScreen()
        QTimer.singleShot(60, self._on_window_geometry_settled)

    def _on_escape_pressed(self) -> None:
        if self.isFullScreen():
            self.toggle_fullscreen()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            if hasattr(self, "act_fullscreen"):
                self.act_fullscreen.blockSignals(True)
                self.act_fullscreen.setChecked(self.isFullScreen())
                self.act_fullscreen.blockSignals(False)
            QTimer.singleShot(60, self._on_window_geometry_settled)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(40, self._on_window_geometry_settled)

    def closeEvent(self, event) -> None:
        if self.history_manager.is_dirty and self.track_manager.tracks:
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved annotation changes.\n\nSave project before exiting?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )
            if reply == QMessageBox.Cancel:
                event.ignore()
                return
            if reply == QMessageBox.Save:
                if not self.save_project():
                    event.ignore()
                    return

        self.play_timer.stop()
        self.project_manager.stop_autosave_daemon()
        if self.batch_worker and self.batch_worker.isRunning():
            self.batch_worker.cancel()
            self.batch_worker.wait(3000)
        self.video_provider.release()
        event.accept()


# Backward-compatibility alias
DarkLabelMainWindow = FrameTagMainWindow
