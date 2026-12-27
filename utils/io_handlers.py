"""
utils/io_handlers.py

Unified I/O compatibility layer wrapping the thread-safe AnnotationManager
exporters/importers (YOLO, MOT, COCO, Pascal VOC, CSV, Sampled Dataset,
Privacy Video, Sub-clip Video).
"""

from __future__ import annotations

import csv
import os
from typing import Callable, Dict, List, Optional

from core.annotation_manager import AnnotationManager
from core.annotation_models import ShapeType
from utils.coco_io import export_coco_json as _export_coco_json
from utils.coco_io import import_coco_json as _import_coco_json
from utils.dataset_splitter import export_partitioned_yolo_dataset
from utils.mot_io import export_mot_challenge as _export_mot_challenge
from utils.mot_io import import_mot_challenge as _import_mot_challenge
from utils.privacy import PrivacyMode, render_privacy_video
from utils.video_utils import extract_subclip
from utils.voc_io import export_pascal_voc as _export_pascal_voc
from utils.yolo_io import export_yolo_txt as _export_yolo_txt
from utils.yolo_io import import_yolo_txt as _import_yolo_txt


def export_yolo_txt(
    manager: AnnotationManager,
    width: int,
    height: int,
    out_dir: str,
    class_to_id: Dict[str, int],
    include_track_id: bool = False,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    return _export_yolo_txt(
        manager=manager,
        img_width=width,
        img_height=height,
        out_dir=out_dir,
        class_to_id=class_to_id,
        include_track_id=include_track_id,
        progress_callback=progress_callback,
    )


def import_yolo_txt(
    manager: AnnotationManager,
    labels_dir: str,
    width: int,
    height: int,
    id_to_class: Dict[int, str],
    is_track_format: bool = False,
    clear_existing: bool = False,
) -> int:
    return _import_yolo_txt(
        manager=manager,
        labels_dir=labels_dir,
        img_width=width,
        img_height=height,
        id_to_class=id_to_class,
        is_track_format=is_track_format,
        clear_existing=clear_existing,
    )


def export_mot_challenge(manager: AnnotationManager, out_path: str) -> int:
    return _export_mot_challenge(manager=manager, out_path=out_path)


def import_mot_challenge(
    manager: AnnotationManager,
    file_path: str,
    default_label: str = "target",
    default_class_id: int = 0,
    clear_existing: bool = False,
) -> int:
    return _import_mot_challenge(
        manager=manager,
        file_path=file_path,
        default_class_id=default_class_id,
        default_class_name=default_label,
        clear_existing=clear_existing,
    )


def export_coco_json(
    manager: AnnotationManager,
    width: int,
    height: int,
    out_path: str,
    class_to_id: Dict[str, int],
) -> int:
    return _export_coco_json(
        manager=manager,
        img_width=width,
        img_height=height,
        out_path=out_path,
        class_to_id=class_to_id,
    )


def import_coco_json(manager: AnnotationManager, json_path: str, clear_existing: bool = False) -> int:
    return _import_coco_json(manager=manager, json_path=json_path, clear_existing=clear_existing)


def export_pascal_voc(
    manager: AnnotationManager,
    width: int,
    height: int,
    out_dir: str,
    depth: int = 3,
) -> int:
    return _export_pascal_voc(
        manager=manager,
        img_width=width,
        img_height=height,
        out_dir=out_dir,
        depth=depth,
    )


def export_csv(manager: AnnotationManager, out_path: str) -> int:
    """Exports all visible annotations into a tabular CSV spreadsheet."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    record_count = 0

    with manager.lock, open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_index",
            "track_id",
            "class_id",
            "class_name",
            "source",
            "confidence",
            "x",
            "y",
            "width",
            "height",
            "is_keyframe",
            "interpolated",
            "occluded",
            "outside",
        ])

        for frame_idx in manager.get_annotated_frame_indices():
            boxes = manager.get_annotations(frame_idx, visible_only=True, include_outside=True)
            for b in boxes:
                if b.shape_type != ShapeType.BBOX:
                    continue
                writer.writerow([
                    frame_idx,
                    b.track_id,
                    b.class_id,
                    b.class_name,
                    b.source.value if hasattr(b.source, "value") else str(b.source),
                    f"{b.confidence:.4f}",
                    f"{b.x:.2f}",
                    f"{b.y:.2f}",
                    f"{b.width:.2f}",
                    f"{b.height:.2f}",
                    1 if b.is_keyframe else 0,
                    1 if b.interpolated else 0,
                    1 if b.occluded else 0,
                    1 if b.outside else 0,
                ])
                record_count += 1

    return record_count


def export_sampled_dataset(
    video_provider,
    manager: AnnotationManager,
    output_dir: str,
    class_to_id: Optional[Dict[str, int]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, int]:
    return export_partitioned_yolo_dataset(
        video_provider=video_provider,
        manager=manager,
        output_dir=output_dir,
        class_to_id=class_to_id or {},
        train_ratio=1.0,
        val_ratio=0.0,
        test_ratio=0.0,
        shuffle=False,
    )


def export_privacy_mosaic(
    video_provider,
    manager: AnnotationManager,
    out_path: str,
    blur_kernel_divisor: int = 4,
    track_id_filter: Optional[List[int]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    cb = (lambda c, t, _fps: progress_callback(c, t)) if progress_callback else None
    _, count = render_privacy_video(
        video_provider=video_provider,
        manager=manager,
        out_path=out_path,
        mode=PrivacyMode.GAUSSIAN_BLUR,
        track_ids=set(track_id_filter) if track_id_filter is not None else None,
        progress_callback=cb,
    )
    return count


def export_video_clip(
    video_provider,
    start_frame: int,
    end_frame: int,
    out_path: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    cb = (lambda c, t, _fps: progress_callback(c, t)) if progress_callback else None
    _, count = extract_subclip(
        video_provider=video_provider,
        start_frame=start_frame,
        end_frame=end_frame,
        out_path=out_path,
        progress_callback=cb,
    )
    return count
