"""
core/byte_track.py

Real Pure-NumPy ByteTrack Multi-Object Tracker & Asynchronous Batch Worker:
- 8-state constant-velocity Kalman filter [cx, cy, aspect_ratio, height, vx, vy, va, vh].
- Vectorized IoU cost matrix with optimal greedy/assignment matching (class-aware).
- Authentic two-stage BYTE association:
    * Stage 1: High-confidence detections matched against active & recently lost tracks.
    * Stage 2: Low-confidence detections recovered against remaining unmatched active tracks.
- Lost track buffer (TTL) handles brief occlusions without ID switches.
- Optional frame_stride with automatic linear interpolation between strided detections.
- Prevents duplicate track ID collisions within the same frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import traceback
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.annotation_manager import AnnotationManager
from core.annotation_models import Annotation, AnnotationSource
from core.detector import YOLODetector
from core.interpolation import InterpolationEngine

logger = logging.getLogger(__name__)


# ==============================================================================
# Geometry & Linear Assignment Helpers (Pure NumPy)
# ==============================================================================

def _xywh_to_xyah(xywh: Tuple[float, float, float, float]) -> np.ndarray:
    x, y, w, h = xywh
    h = max(1e-3, float(h))
    w = max(1e-3, float(w))
    return np.array([x + w * 0.5, y + h * 0.5, w / h, h], dtype=np.float64)


def _xyah_to_xywh(xyah: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, a, h = xyah[:4]
    h = max(1.0, float(h))
    w = max(1.0, float(a * h))
    return (float(cx - w * 0.5), float(cy - h * 0.5), w, h)


def compute_iou_matrix(
    boxes_a: List[Tuple[float, float, float, float]],
    boxes_b: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Computes pairwise IoU matrix of shape (len(boxes_a), len(boxes_b)) from (x, y, w, h)."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    a_x1, a_y1 = a[:, 0:1], a[:, 1:2]
    a_x2, a_y2 = a_x1 + a[:, 2:3], a_y1 + a[:, 3:4]

    b_x1, b_y1 = b[None, :, 0], b[None, :, 1]
    b_x2, b_y2 = b_x1 + b[None, :, 2], b_y1 + b[None, :, 3]

    inter_x1 = np.maximum(a_x1, b_x1)
    inter_y1 = np.maximum(a_y1, b_y1)
    inter_x2 = np.minimum(a_x2, b_x2)
    inter_y2 = np.minimum(a_y2, b_y2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2:3]) * np.maximum(0.0, a[:, 3:4])
    area_b = np.maximum(0.0, b[None, :, 2]) * np.maximum(0.0, b[None, :, 3])
    union = np.maximum(1e-9, area_a + area_b - inter_area)
    return inter_area / union


def _linear_assignment(
    cost_matrix: np.ndarray,
    thresh: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Optimal one-to-one assignment under a max cost threshold.
    Uses scipy.optimize.linear_sum_assignment when available, otherwise falls back
    to deterministic highest-IoU / lowest-cost greedy matching.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: List[Tuple[int, int]] = []
        matched_rows, matched_cols = set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= thresh:
                matches.append((int(r), int(c)))
                matched_rows.add(int(r))
                matched_cols.add(int(c))
        unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
        unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
        return matches, unmatched_rows, unmatched_cols
    except Exception:
        pass

    # Pure-NumPy greedy fallback (strictly one-to-one)
    flat_order = np.argsort(cost_matrix, axis=None)
    matched_rows = set()
    matched_cols = set()
    matches = []
    for idx in flat_order:
        r = int(idx // n_cols)
        c = int(idx % n_cols)
        if r in matched_rows or c in matched_cols:
            continue
        if cost_matrix[r, c] > thresh:
            break
        matched_rows.add(r)
        matched_cols.add(c)
        matches.append((r, c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


# ==============================================================================
# Constant-Velocity Kalman Filter (8-State)
# ==============================================================================

class _STrack:
    """Single tracked object with Kalman state prediction."""

    _motion_mat = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _motion_mat[_i, _i + 4] = 1.0
    _update_mat = np.eye(4, 8, dtype=np.float64)

    def __init__(self, track_id: int, det: Annotation, frame_id: int):
        self.track_id: int = track_id
        self.class_id: int = det.class_id
        self.class_name: str = det.class_name
        self.score: float = det.confidence
        self.frame_id: int = frame_id
        self.lost_frames: int = 0
        self.hits: int = 1
        self.is_lost: bool = False

        meas = _xywh_to_xyah(det.to_xywh())
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = meas

        std_pos = np.array([
            0.05 * meas[3],
            0.05 * meas[3],
            1e-2,
            0.05 * meas[3],
            0.0625 * meas[3],
            0.0625 * meas[3],
            1e-4,
            0.0625 * meas[3],
        ], dtype=np.float64)
        self.covariance = np.diag(np.square(std_pos))

    @property
    def xywh(self) -> Tuple[float, float, float, float]:
        return _xyah_to_xywh(self.mean)

    def predict(self) -> None:
        h = max(10.0, float(self.mean[3]))
        std = np.array([
            0.05 * h, 0.05 * h, 1e-2, 0.05 * h,
            0.00625 * h, 0.00625 * h, 1e-5, 0.00625 * h,
        ], dtype=np.float64)
        motion_cov = np.diag(np.square(std))
        self.mean = self._motion_mat @ self.mean
        self.covariance = self._motion_mat @ self.covariance @ self._motion_mat.T + motion_cov
        self.lost_frames += 1

    def update(self, det: Annotation, frame_id: int) -> None:
        meas = _xywh_to_xyah(det.to_xywh())
        h = max(10.0, float(self.mean[3]))
        std_meas = np.array([0.05 * h, 0.05 * h, 1e-1, 0.05 * h], dtype=np.float64)
        innovation_cov = np.diag(np.square(std_meas))

        projected_mean = self._update_mat @ self.mean
        projected_cov = self._update_mat @ self.covariance @ self._update_mat.T + innovation_cov

        kalman_gain = np.linalg.solve(
            projected_cov.T,
            (self.covariance @ self._update_mat.T).T,
        ).T

        self.mean = self.mean + kalman_gain @ (meas - projected_mean)
        self.covariance = self.covariance - kalman_gain @ projected_cov @ kalman_gain.T

        self.class_id = det.class_id
        self.class_name = det.class_name
        self.score = det.confidence
        self.frame_id = frame_id
        self.lost_frames = 0
        self.hits += 1
        self.is_lost = False


class ByteTracker:
    """
    Two-stage BYTE multi-object tracker.
    Matches high-confidence detections first, then recovers occluded targets
    using low-confidence detections while enforcing class consistency and 1-to-1 matching.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.75,
        low_match_thresh: float = 0.5,
        track_buffer: int = 30,
        start_id: int = 1,
    ):
        self.track_thresh = float(track_thresh)
        # Cost thresholds are (1 - min_iou)
        self.match_thresh = float(match_thresh)
        self.low_match_thresh = float(low_match_thresh)
        self.max_time_lost = max(1, int(track_buffer))
        self._next_id = max(1, int(start_id))

        self.tracked_stracks: List[_STrack] = []
        self.lost_stracks: List[_STrack] = []

    def _next_track_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _associate(
        self,
        tracks: List[_STrack],
        dets: List[Annotation],
        cost_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))

        iou_mat = compute_iou_matrix([t.xywh for t in tracks], [d.to_xywh() for d in dets])
        cost_mat = 1.0 - iou_mat

        # Prevent cross-class ID swaps
        for ti, trk in enumerate(tracks):
            for di, det in enumerate(dets):
                if trk.class_id != det.class_id:
                    cost_mat[ti, di] = 1.0

        return _linear_assignment(cost_mat, cost_thresh)

    def update(self, detections: List[Annotation], frame_id: int) -> List[Annotation]:
        """Updates tracker with current frame detections and returns tracked Annotations."""
        high_dets = [d for d in detections if d.confidence >= self.track_thresh]
        low_dets = [d for d in detections if d.confidence < self.track_thresh]

        # Predict forward for all tracked and lost tracks
        pool = self.tracked_stracks + self.lost_stracks
        for trk in pool:
            trk.predict()

        # Stage 1: match high-confidence detections against active + lost tracks
        matches_1, u_tracks_1, u_dets_1 = self._associate(pool, high_dets, self.match_thresh)
        output_annotations: List[Annotation] = []
        still_tracked: List[_STrack] = []
        remaining_active: List[_STrack] = []
        newly_lost: List[_STrack] = []

        for ti, di in matches_1:
            trk = pool[ti]
            det = high_dets[di]
            trk.update(det, frame_id)
            still_tracked.append(trk)
            out_ann = det.copy()
            out_ann.track_id = trk.track_id
            out_ann.is_keyframe = True
            out_ann.source = AnnotationSource.AI
            output_annotations.append(out_ann)

        for ti in u_tracks_1:
            trk = pool[ti]
            if not trk.is_lost:
                remaining_active.append(trk)
            else:
                newly_lost.append(trk)

        # Stage 2: recover active unmatched tracks using low-confidence detections
        matches_2, u_tracks_2, _ = self._associate(remaining_active, low_dets, self.low_match_thresh)
        for ti, di in matches_2:
            trk = remaining_active[ti]
            det = low_dets[di]
            trk.update(det, frame_id)
            still_tracked.append(trk)
            out_ann = det.copy()
            out_ann.track_id = trk.track_id
            out_ann.is_keyframe = False
            out_ann.source = AnnotationSource.AI
            output_annotations.append(out_ann)

        for ti in u_tracks_2:
            trk = remaining_active[ti]
            trk.is_lost = True
            newly_lost.append(trk)

        # Initialize new tracks for unmatched high-confidence detections
        for di in u_dets_1:
            det = high_dets[di]
            new_trk = _STrack(self._next_track_id(), det, frame_id)
            still_tracked.append(new_trk)
            out_ann = det.copy()
            out_ann.track_id = new_trk.track_id
            out_ann.is_keyframe = True
            out_ann.source = AnnotationSource.AI
            output_annotations.append(out_ann)

        # Prune expired lost tracks
        self.tracked_stracks = still_tracked
        self.lost_stracks = [t for t in newly_lost if t.lost_frames <= self.max_time_lost]

        return output_annotations


# ==============================================================================
# Asynchronous Qt Worker Thread
# ==============================================================================

class BatchAutoTrackWorker(QThread):
    """Background worker thread executing batch YOLO inference + ByteTrack association."""

    progress = Signal(int, int, str)  # frames_processed, total_target_frames, status_message
    finished = Signal(int, int)       # frames_processed, unique_tracks_created
    error = Signal(str)

    def __init__(
        self,
        weights_path: str,
        video_path: str,
        annotation_manager: AnnotationManager,
        start_frame: int,
        end_frame: int,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        allowed_classes: Optional[List[int]] = None,
        preferred_device: Optional[str] = None,
        track_thresh: float = 0.35,
        track_buffer: int = 30,
        match_thresh: float = 0.75,
        frame_stride: int = 1,
    ):
        super().__init__()
        self.weights_path = weights_path
        self.video_path = video_path
        self.annotation_manager = annotation_manager
        self.start_frame = max(0, int(start_frame))
        self.end_frame = max(self.start_frame, int(end_frame))
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.allowed_classes = allowed_classes
        self.preferred_device = preferred_device
        self.track_thresh = max(self.conf_thresh, float(track_thresh))
        self.track_buffer = max(1, int(track_buffer))
        self.match_thresh = float(match_thresh)
        self.frame_stride = max(1, int(frame_stride))

        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def run(self) -> None:
        cap = None
        try:
            detector = YOLODetector()
            if not self.weights_path:
                self.error.emit("No YOLO model loaded. Please load weights before batch tracking.")
                return
            if not detector.load_model(self.weights_path, self.preferred_device):
                self.error.emit(
                    f"Batch worker failed to load YOLO weights from: {self.weights_path}\n"
                    f"{detector.last_error}"
                )
                return

            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.error.emit(f"Batch worker failed to open video file: {self.video_path}")
                return

            with self.annotation_manager.lock:
                existing_tracks = list(self.annotation_manager.track_manager.tracks.keys())
                start_tid = (max(existing_tracks) + 1) if existing_tracks else 1

            # Allow low-conf detections (down to half of track_thresh) for BYTE stage 2 recovery
            detect_conf = min(self.conf_thresh, max(0.05, self.track_thresh * 0.4))
            tracker = ByteTracker(
                track_thresh=self.track_thresh,
                match_thresh=self.match_thresh,
                low_match_thresh=0.55,
                track_buffer=self.track_buffer,
                start_id=start_tid,
            )

            target_frames = list(range(self.start_frame, self.end_frame + 1, self.frame_stride))
            if target_frames[-1] != self.end_frame:
                target_frames.append(self.end_frame)

            total_target = len(target_frames)
            unique_tracks_set = set()
            last_frame_by_tid: Dict[int, int] = {}
            frames_processed = 0

            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            last_cap_idx = self.start_frame - 1

            for f_idx in target_frames:
                if self._is_cancelled:
                    break

                if f_idx != last_cap_idx + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        frames_processed += 1
                        self.progress.emit(
                            frames_processed,
                            total_target,
                            f"Frame {f_idx} (skipped / read error)",
                        )
                        continue
                last_cap_idx = f_idx

                raw_dets = detector.detect_frame(
                    frame=frame,
                    frame_index=f_idx,
                    conf_thresh=detect_conf,
                    iou_thresh=self.iou_thresh,
                    allowed_classes=self.allowed_classes,
                )

                tracked_boxes = tracker.update(raw_dets, f_idx)

                with self.annotation_manager.lock:
                    for box in tracked_boxes:
                        tid = box.track_id
                        unique_tracks_set.add(tid)
                        self.annotation_manager.add_or_update_annotation(box, auto_create_track=True)

                        # Interpolate skipped frames when frame_stride > 1
                        if self.frame_stride > 1 and tid in last_frame_by_tid:
                            prev_f = last_frame_by_tid[tid]
                            if 1 < (f_idx - prev_f) <= self.frame_stride * 2:
                                InterpolationEngine.interpolate_range(
                                    self.annotation_manager, tid, prev_f, f_idx
                                )
                        last_frame_by_tid[tid] = f_idx

                frames_processed += 1
                msg = f"Frame {f_idx}/{self.end_frame} | {len(unique_tracks_set)} tracks | {len(tracked_boxes)} active"
                self.progress.emit(frames_processed, total_target, msg)

            self.progress.emit(total_target, total_target, "Processing finished. Updating annotations...")
            self.finished.emit(frames_processed, len(unique_tracks_set))

        except Exception as e:
            err_trace = traceback.format_exc()
            logger.error("Batch tracking error: %s", err_trace)
            self.error.emit(f"Batch tracking error:\n{e}\n\n{err_trace}")
        finally:
            if cap is not None:
                cap.release()
