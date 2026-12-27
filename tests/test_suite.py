"""
tests/test_suite.py

Comprehensive regression & unit test suite for FrameTag Suite v2.0.
Covers all critical bug fixes, ByteTrack association, Undo/Redo,
exporters/importers, video utilities, and offscreen Qt GUI smoke tests.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.annotation_manager import AnnotationManager
from core.annotation_models import Annotation, AnnotationSource, ShapeType, Track
from core.byte_track import ByteTracker, compute_iou_matrix
from core.cadence import CadenceEngine
from core.history_manager import (
    AddAnnotationCommand,
    ChangeTrackClassCommand,
    DeleteIntervalCommand,
    DeleteTrackCommand,
    HistoryManager,
    MergeTrackCommand,
    SplitTrackCommand,
    UpdateAnnotationCommand,
)
from core.interpolation import InterpolationEngine
from core.project_manager import ClassCatalogEntry, ProjectManager
from core.track_manager import MergeStrategy, TrackManager
from utils.coco_io import export_coco_json, import_coco_json
from utils.colors import get_contrast_text_rgb, get_track_bgr, get_track_hex, get_track_rgb
from utils.dataset_splitter import export_partitioned_yolo_dataset
from utils.dataset_validator import DatasetValidator
from utils.io_handlers import export_csv
from utils.logging_utils import setup_logging
from utils.mot_io import export_mot_challenge, import_mot_challenge
from utils.privacy import PrivacyMode, render_privacy_video
from utils.statistics import StatisticsCalculator
from utils.timecode import format_duration, format_timecode, parse_timecode
from utils.video_utils import extract_subclip, render_annotated_video
from utils.voc_io import export_pascal_voc
from utils.yolo_io import export_yolo_txt, import_yolo_txt


class _FakeVideoProvider:
    """In-memory mock VideoProvider returning fixed solid frames to detect accidental cache mutation."""

    def __init__(self, width=320, height=240, total_frames=10, fps=30.0):
        self.width = width
        self.height = height
        self.total_frames = total_frames
        self.fps = fps
        self._frames = [
            np.full((height, width, 3), fill_value=(20, 40, 200), dtype=np.uint8)
            for _ in range(total_frames)
        ]

    def get_frame(self, idx: int):
        if 0 <= idx < self.total_frames:
            return self._frames[idx]
        return None

    def get_frame_at(self, idx: int):
        return self.get_frame(idx)


def _make_manager():
    tm = TrackManager()
    am = AnnotationManager(tm)
    hm = HistoryManager(am)
    return am, hm


# ------------------------------------------------------------------
# Core Utils
# ------------------------------------------------------------------

def test_colors_and_contrast():
    rgb = get_track_rgb(3)
    bgr = get_track_bgr(3)
    assert bgr == (rgb[2], rgb[1], rgb[0])
    assert get_track_hex(3).startswith("#") and len(get_track_hex(3)) == 7
    assert get_contrast_text_rgb((0, 0, 0)) == (255, 255, 255)
    assert get_contrast_text_rgb((255, 255, 255)) == (15, 23, 42)
    # High IDs use golden-ratio HSV distribution deterministically
    assert get_track_rgb(150) == get_track_rgb(150)


def test_timecode_roundtrip():
    tc = format_timecode(95, 30.0)
    assert tc == "00:00:03:05"
    assert parse_timecode(tc, 30.0) == 95
    assert format_duration(3661) == "01:01:01"
    assert format_duration(125) == "02:05"


def test_logging_setup(tmp_path):
    logger = setup_logging(log_dir=tmp_path, log_filename="test.log")
    logger.info("hello frametag")
    assert (tmp_path / "test.log").exists()


# ------------------------------------------------------------------
# Undo / Redo & History Regressions
# ------------------------------------------------------------------

def test_undo_delete_and_merge_track():
    am, hm = _make_manager()
    a1 = Annotation(1, 0, "person", 0, 10, 10, 40, 40)
    a2 = Annotation(2, 0, "person", 5, 50, 50, 40, 40)
    hm.execute(AddAnnotationCommand(a1))
    hm.execute(AddAnnotationCommand(a2))

    # DeleteTrackCommand undo (used to crash with missing register_track)
    hm.execute(DeleteTrackCommand(1))
    assert am.track_manager.get_track(1) is None
    hm.undo()
    assert am.track_manager.get_track(1) is not None
    assert am.get_annotation(0, 1) is not None

    # MergeTrackCommand undo (used to crash with missing register_track)
    hm.execute(MergeTrackCommand(2, 1, strategy=MergeStrategy.FAIL_ON_CONFLICT))
    assert am.track_manager.get_track(2) is None
    assert am.get_annotation(5, 1) is not None
    hm.undo()
    assert am.track_manager.get_track(2) is not None
    assert am.get_annotation(5, 2) is not None
    assert am.get_annotation(5, 1) is None


def test_undo_update_with_previous_snapshot():
    am, hm = _make_manager()
    orig = Annotation(1, 0, "car", 0, 10, 20, 50, 60)
    hm.execute(AddAnnotationCommand(orig))

    moved = orig.copy()
    moved.x = 120.0
    moved.y = 140.0
    # Simulate in-place mutation before command creation (as canvas drag does)
    hm.execute(UpdateAnnotationCommand(moved, previous_annotation=orig))
    assert am.get_annotation(0, 1).x == 120.0

    hm.undo()
    restored = am.get_annotation(0, 1)
    assert restored.x == 10.0 and restored.y == 20.0


def test_split_and_class_change_undo():
    am, hm = _make_manager()
    for f in range(6):
        hm.execute(AddAnnotationCommand(Annotation(1, 0, "fire", f, f * 5, 10, 30, 30)))

    cmd = SplitTrackCommand(1, split_frame=3)
    hm.execute(cmd)
    assert cmd.actual_new_id is not None
    assert am.get_annotation(4, cmd.actual_new_id) is not None
    hm.undo()
    assert am.get_annotation(4, 1) is not None
    assert am.track_manager.get_track(cmd.actual_new_id) is None

    hm.execute(ChangeTrackClassCommand(1, 2, "smoke"))
    assert am.track_manager.get_track(1).class_name == "smoke"
    assert am.get_annotation(0, 1).class_id == 2
    hm.undo()
    assert am.track_manager.get_track(1).class_name == "fire"


def test_delete_interval_class_scope_and_locked():
    am, hm = _make_manager()
    for f in range(5):
        hm.execute(AddAnnotationCommand(Annotation(1, 0, "fire", f, 10, 10, 20, 20)))
        hm.execute(AddAnnotationCommand(Annotation(2, 1, "smoke", f, 40, 40, 20, 20)))
        hm.execute(AddAnnotationCommand(Annotation(3, 0, "fire", f, 80, 80, 20, 20)))

    am.track_manager.get_track(3).locked = True

    # Delete ONLY class 0 in frames 1..3 (locked track 3 must survive!)
    cmd = DeleteIntervalCommand(1, 3, class_id=0)
    hm.execute(cmd)
    assert len(cmd.purged_annotations) == 3
    assert am.get_annotation(2, 1) is None
    assert am.get_annotation(2, 2) is not None  # smoke untouched!
    assert am.get_annotation(2, 3) is not None  # locked track untouched!

    hm.undo()
    assert am.get_annotation(2, 1) is not None


# ------------------------------------------------------------------
# ProjectManager Autosave Bug Regression
# ------------------------------------------------------------------

def test_autosave_does_not_overwrite_project_path(tmp_path):
    am, hm = _make_manager()
    pm = ProjectManager(am, hm)
    pm.RECOVERY_DIR = str(tmp_path / "recoveries")
    os.makedirs(pm.RECOVERY_DIR, exist_ok=True)

    user_file = str(tmp_path / "my_project.dlm")
    hm.execute(AddAnnotationCommand(Annotation(1, 0, "person", 0, 10, 10, 50, 50)))
    pm.classes[0] = ClassCatalogEntry(0, "person", "#3b82f6")
    pm.save_project(user_file)

    assert pm.project_path == user_file
    assert not hm.is_dirty

    # Make dirty and run recovery snapshot
    hm.execute(AddAnnotationCommand(Annotation(1, 0, "person", 1, 15, 10, 50, 50)))
    assert hm.is_dirty
    pm._create_recovery_snapshot()

    # Critical regression check: project_path MUST stay user_file!
    assert pm.project_path == user_file
    assert hm.is_dirty
    assert len(pm.detect_available_recoveries()) == 1

    # Load project with extra unknown metadata fields
    raw = json.loads(Path(user_file).read_text(encoding="utf-8"))
    raw["video_metadata"]["future_field"] = 123
    Path(user_file).write_text(json.dumps(raw), encoding="utf-8")
    pm.load_project(user_file)
    assert am.get_annotation(0, 1) is not None


# ------------------------------------------------------------------
# Real ByteTrack Multi-Object Tracker
# ------------------------------------------------------------------

def test_bytetrack_association_and_recovery():
    iou = compute_iou_matrix([(0, 0, 10, 10)], [(5, 0, 10, 10)])
    assert pytest.approx(iou[0, 0], rel=1e-3) == 50.0 / 150.0

    tracker = ByteTracker(track_thresh=0.5, match_thresh=0.75, low_match_thresh=0.6, track_buffer=5)

    # Frame 0: two distinct close objects of same class
    dets0 = [
        Annotation(0, 0, "person", 0, 10, 10, 40, 80, confidence=0.9),
        Annotation(0, 0, "person", 0, 45, 10, 40, 80, confidence=0.85),
    ]
    out0 = tracker.update(dets0, 0)
    assert len(out0) == 2
    assert len({a.track_id for a in out0}) == 2  # Strictly unique IDs!
    id_a, id_b = out0[0].track_id, out0[1].track_id

    # Frame 1: one detection drops to LOW confidence (0.25) -> BYTE Stage 2 must recover same ID!
    dets1 = [
        Annotation(0, 0, "person", 1, 14, 10, 40, 80, confidence=0.88),
        Annotation(0, 0, "person", 1, 49, 10, 40, 80, confidence=0.25),
    ]
    out1 = tracker.update(dets1, 1)
    assert len(out1) == 2
    assert {a.track_id for a in out1} == {id_a, id_b}

    # Frame 2..3: both briefly occluded, then return on frame 4 within buffer=5
    tracker.update([], 2)
    tracker.update([], 3)
    dets4 = [
        Annotation(0, 0, "person", 4, 18, 10, 40, 80, confidence=0.9),
    ]
    out4 = tracker.update(dets4, 4)
    assert out4[0].track_id == id_a


# ------------------------------------------------------------------
# Exporters, Importers, Cache Non-Mutation & QA
# ------------------------------------------------------------------

def test_all_exporters_importers_and_video_utils(tmp_path):
    am, _ = _make_manager()
    for f in range(5):
        am.add_or_update_annotation(Annotation(1, 0, "person", f, 20 + f * 4, 30, 60, 80, confidence=0.92))
        am.add_or_update_annotation(Annotation(2, 1, "vehicle", f, 120, 60, 80, 50, confidence=0.81))

    class_to_id = {"person": 0, "vehicle": 1}
    id_to_class = {0: "person", 1: "vehicle"}
    vp = _FakeVideoProvider(width=320, height=240, total_frames=5, fps=30.0)

    # YOLO export + import
    yolo_dir = str(tmp_path / "yolo")
    assert export_yolo_txt(am, 320, 240, yolo_dir, class_to_id, include_track_id=True) == 5
    am_y, _ = _make_manager()
    assert import_yolo_txt(am_y, yolo_dir, 320, 240, id_to_class, is_track_format=True) == 10

    # COCO export + import
    coco_path = str(tmp_path / "coco.json")
    assert export_coco_json(am, 320, 240, coco_path, class_to_id) == 10
    am_c, _ = _make_manager()
    assert import_coco_json(am_c, coco_path) == 10

    # MOT export + import
    mot_path = str(tmp_path / "gt.txt")
    assert export_mot_challenge(am, mot_path) == 10
    am_m, _ = _make_manager()
    assert import_mot_challenge(am_m, mot_path) == 10

    # Pascal VOC
    voc_dir = str(tmp_path / "voc")
    assert export_pascal_voc(am, 320, 240, voc_dir) == 5

    # CSV (previously crashed with AttributeError!)
    csv_path = str(tmp_path / "annotations.csv")
    assert export_csv(am, csv_path) == 10
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 11  # header + 10 rows

    # Sampled partitioned YOLO dataset
    ds_dir = str(tmp_path / "dataset")
    counts = export_partitioned_yolo_dataset(vp, am, ds_dir, class_to_id, 0.6, 0.2, 0.2)
    assert sum(counts.values()) == 5
    assert (Path(ds_dir) / "data.yaml").exists()

    # Privacy video + Overlay video + Subclip (MUST NOT mutate cached frame!)
    original_pixel = tuple(int(v) for v in vp.get_frame(0)[50, 50])
    priv_path = str(tmp_path / "privacy.mp4")
    ok, n = render_privacy_video(vp, am, priv_path, mode=PrivacyMode.SOLID_BLACKOUT)
    assert ok and n == 5
    assert tuple(int(v) for v in vp.get_frame(0)[50, 50]) == original_pixel

    ov_path = str(tmp_path / "overlay.mp4")
    ok, n = render_annotated_video(vp, am, ov_path)
    assert ok and n == 5
    assert tuple(int(v) for v in vp.get_frame(0)[50, 50]) == original_pixel

    clip_path = str(tmp_path / "clip.mp4")
    ok, n = extract_subclip(vp, 1, 3, clip_path)
    assert ok and n == 3

    # Validator & Stats
    report = DatasetValidator().validate(am, 320, 240, 5, valid_class_ids={0, 1})
    assert report.error_count == 0
    stats = StatisticsCalculator.compute(am, 5, 30.0)
    assert stats.total_annotations == 10
    assert stats.total_tracks == 2


# ------------------------------------------------------------------
# Offscreen GUI Smoke Test
# ------------------------------------------------------------------

def test_gui_canvas_bgr_and_mainwindow_smoke(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from gui.canvas import CanvasView, OnionSkinMode

    # Isolate tests from user's real recovery snapshots
    monkeypatch.setattr(ProjectManager, "RECOVERY_DIR", str(tmp_path / "rec"))
    monkeypatch.setattr(ProjectManager, "LEGACY_RECOVERY_DIR", str(tmp_path / "legacy_rec"))

    app = QApplication.instance() or QApplication([])

    # Verify BGR -> RGB fix on CanvasView (pure RED in BGR is (0, 0, 255))
    canvas = CanvasView()
    bgr_red = np.zeros((100, 120, 3), dtype=np.uint8)
    bgr_red[:, :] = (0, 0, 255)
    canvas.set_frame(bgr_red)
    color = canvas.frame.pixelColor(10, 10)
    assert (color.red(), color.green(), color.blue()) == (255, 0, 0)

    # Verify onion skin accepts raw numpy BGR arrays without crashing
    canvas.set_onion_skin(bgr_red, bgr_red, mode=OnionSkinMode.BOTH, opacity=0.4)
    assert canvas.scene.onion_prev_item.isVisible()
    assert canvas.scene.onion_next_item.isVisible()

    # Verify MainWindow instantiates cleanly with all panels/signals wired
    from gui.main_window import FrameTagMainWindow
    win = FrameTagMainWindow()
    assert "FrameTag Suite" in win.windowTitle()
    assert hasattr(win.panel_classes, "class_selected")
    assert hasattr(win, "act_fullscreen")

    # Verify canvas auto-fit smoothly tracks maximize/fullscreen/unmaximize resizes
    canvas.show()
    canvas.resize(640, 480)
    app.processEvents()
    canvas.set_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    canvas.fit_to_view()
    zoom_small = canvas.current_zoom
    canvas.resize(1280, 720)
    app.processEvents()
    zoom_large = canvas.current_zoom
    assert zoom_large > zoom_small
    canvas.resize(640, 480)
    app.processEvents()
    assert pytest.approx(canvas.current_zoom, rel=0.05) == zoom_small

    # Manual zoom disables auto-fit until fit_to_view() is called again
    canvas.zoom_in()
    assert canvas._auto_fit is False
    canvas.fit_to_view()
    assert canvas._auto_fit is True

    # Verify fullscreen toggle method runs cleanly without error
    win.toggle_fullscreen()
    app.processEvents()
    win.toggle_fullscreen()
    app.processEvents()

    canvas.close()
    win.project_manager.stop_autosave_daemon()
    win.close()
    app.processEvents()
