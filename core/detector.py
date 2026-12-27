"""
core/detector.py

YOLO Object Detection Engine for FrameTag Suite:
- Resolves hardware devices cleanly for PyTorch CPU / CUDA / MPS builds.
- Gracefully handles environments where torch or ultralytics are not installed.
- Wraps Ultralytics YOLO with fallback device handling and class catalog inspection.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    YOLO = None  # type: ignore[assignment]
    ULTRALYTICS_AVAILABLE = False

from core.annotation_models import Annotation, AnnotationSource, ShapeType

logger = logging.getLogger(__name__)


class HardwareDeviceResolver:
    """Resolves and selects optimal hardware compute devices for PyTorch/Ultralytics."""

    @staticmethod
    def resolve_device(preferred: Optional[str] = None) -> str:
        """
        Returns a valid PyTorch/Ultralytics device string:
        'cpu', '0' (for cuda:0), or 'mps'.
        Never returns 'autodetect'.
        """
        try:
            import torch
        except Exception:
            return "cpu"

        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

        if not preferred or preferred.strip().lower() in ("auto detect", "autodetect", "auto", ""):
            if cuda_ok:
                return "0"
            if mps_ok:
                return "mps"
            return "cpu"

        pref_clean = preferred.strip().lower()
        if "cuda" in pref_clean or "gpu" in pref_clean or "nvidia" in pref_clean:
            return "0" if cuda_ok else "cpu"
        if "mps" in pref_clean or "apple" in pref_clean:
            return "mps" if mps_ok else "cpu"
        return "cpu"


class YOLODetector:
    """Wrapper around Ultralytics YOLO models for inference and auto-labeling."""

    def __init__(self):
        self.model: Optional[Any] = None
        self.weights_path: str = ""
        self.target_device: str = "cpu"
        self.device_name: str = "CPU (Ready)" if ULTRALYTICS_AVAILABLE else "AI Optional (Install ultralytics)"
        self.last_error: str = ""

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def is_available(self) -> bool:
        return ULTRALYTICS_AVAILABLE

    @property
    def class_names(self) -> Dict[int, str]:
        if self.model is None or not hasattr(self.model, "names"):
            return {}
        names = self.model.names
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {idx: str(v) for idx, v in enumerate(names)}
        return {}

    def load_model(self, weights_path: str, preferred_device: Optional[str] = None) -> bool:
        """Loads YOLO weights file and maps inference to a verified hardware device string."""
        self.weights_path = str(weights_path or "")
        self.last_error = ""

        if not ULTRALYTICS_AVAILABLE or YOLO is None:
            self.last_error = (
                "Ultralytics / PyTorch is not installed in this build. "
                "Install `ultralytics` and `torch` to enable YOLO auto-labeling."
            )
            logger.error(self.last_error)
            self.device_name = "Ultralytics Missing"
            return False

        try:
            self.target_device = HardwareDeviceResolver.resolve_device(preferred_device)
            self.model = YOLO(self.weights_path)
            self.device_name = "CUDA:0" if self.target_device == "0" else self.target_device.upper()
            logger.info("Loaded YOLO weights: %s on device: %s", self.weights_path, self.device_name)
            return True
        except Exception as e:
            self.last_error = str(e)
            logger.error("Failed to load YOLO weights from %s: %s", self.weights_path, e)
            self.model = None
            self.device_name = "Load Failed"
            return False

    def unload_model(self) -> None:
        self.model = None
        self.weights_path = ""
        self.device_name = "CPU (Unloaded)" if ULTRALYTICS_AVAILABLE else "AI Optional"

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        allowed_classes: Optional[List[int]] = None,
    ) -> List[Annotation]:
        """Runs inference on a single BGR image frame and returns detected Annotations."""
        if not self.is_loaded or frame is None:
            return []

        try:
            run_device = self.target_device if self.target_device in ("cpu", "0", "mps") else "cpu"

            results = self.model.predict(
                source=frame,
                conf=conf_thresh,
                iou=iou_thresh,
                device=run_device,
                verbose=False,
            )

            annotations: List[Annotation] = []
            if not results:
                return annotations

            r = results[0]
            boxes = r.boxes
            if boxes is None:
                return annotations

            names = r.names if hasattr(r, "names") else {}
            h_img, w_img = frame.shape[:2]

            for box in boxes:
                cls_id = int(box.cls[0].item())
                if allowed_classes and cls_id not in allowed_classes:
                    continue

                conf = float(box.conf[0].item())
                if isinstance(names, dict):
                    class_name = str(names.get(cls_id, f"class_{cls_id}"))
                elif isinstance(names, list) and 0 <= cls_id < len(names):
                    class_name = str(names[cls_id])
                else:
                    class_name = f"class_{cls_id}"

                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                x1 = max(0.0, min(x1, float(w_img - 1)))
                y1 = max(0.0, min(y1, float(h_img - 1)))
                x2 = max(x1 + 1.0, min(x2, float(w_img)))
                y2 = max(y1 + 1.0, min(y2, float(h_img)))

                ann = Annotation(
                    track_id=1,
                    class_id=cls_id,
                    class_name=class_name,
                    frame_index=frame_index,
                    x=x1,
                    y=y1,
                    width=x2 - x1,
                    height=y2 - y1,
                    shape_type=ShapeType.BBOX,
                    is_keyframe=True,
                    source=AnnotationSource.AI,
                    confidence=round(conf, 4),
                )
                annotations.append(ann)

            return annotations

        except Exception as e:
            self.last_error = str(e)
            logger.error("YOLO inference error on frame %d: %s", frame_index, e)
            return []
