"""
gui/model_panel.py

AI & ByteTrack Control Panel for FrameTag Suite:
- Manages YOLO model weights (.pt), hardware device selection, confidence/IoU sliders.
- Exposes ByteTrack association hyperparameters (Track Thresh, Lost Buffer, Frame Stride).
- Gracefully reports optional AI dependency status when ultralytics/torch are absent.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.detector import YOLODetector


class ModelPanel(QWidget):
    """Sidebar tab controlling AI model weights, ByteTrack tuning, and batch operations."""

    auto_tag_single_requested = Signal(float, float, list)  # conf, iou, allowed_classes
    batch_track_requested = Signal(float, float, list)      # conf, iou, allowed_classes
    batch_cancel_requested = Signal()
    model_loaded = Signal(str, str)                         # weights_path, device_name

    def __init__(self, detector: YOLODetector, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.detector = detector
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)

        # 1. Model Weights Box
        grp_weights = QGroupBox("YOLO Weights & Device")
        v_weights = QVBoxLayout(grp_weights)

        self.btn_load_weights = QPushButton("Load Model Weights (.pt)...")
        self.btn_load_weights.setObjectName("primaryButton")
        self.btn_load_weights.clicked.connect(self._on_load_weights_clicked)
        v_weights.addWidget(self.btn_load_weights)

        if self.detector.is_available:
            self.lbl_model_info = QLabel("Status: No model loaded")
            self.lbl_model_info.setStyleSheet("color: #f87171; font-weight: 600;")
        else:
            self.lbl_model_info = QLabel(
                "AI runtime not bundled in this build.\n"
                "Manual + CSRT tracking work natively."
            )
            self.lbl_model_info.setStyleSheet("color: #fbbf24; font-size: 11px;")
        self.lbl_model_info.setWordWrap(True)
        v_weights.addWidget(self.lbl_model_info)

        h_dev = QHBoxLayout()
        h_dev.addWidget(QLabel("Device:"))
        self.cmb_device = QComboBox()
        self.cmb_device.addItems(["Auto Detect", "CUDA (GPU)", "MPS (Apple Silicon)", "CPU"])
        h_dev.addWidget(self.cmb_device)
        v_weights.addLayout(h_dev)
        layout.addWidget(grp_weights)

        # 2. Detection Hyperparameters Box
        grp_params = QGroupBox("Inference Hyperparameters")
        v_params = QVBoxLayout(grp_params)

        h_conf = QHBoxLayout()
        h_conf.addWidget(QLabel("Confidence:"))
        self.lbl_conf_val = QLabel("0.25")
        self.lbl_conf_val.setStyleSheet("color: #38bdf8; font-weight: 600;")
        h_conf.addStretch()
        h_conf.addWidget(self.lbl_conf_val)
        v_params.addLayout(h_conf)
        self.sld_conf = QSlider(Qt.Horizontal)
        self.sld_conf.setRange(1, 99)
        self.sld_conf.setValue(25)
        self.sld_conf.valueChanged.connect(lambda v: self.lbl_conf_val.setText(f"{v / 100.0:.2f}"))
        v_params.addWidget(self.sld_conf)

        h_iou = QHBoxLayout()
        h_iou.addWidget(QLabel("NMS IoU Threshold:"))
        self.lbl_iou_val = QLabel("0.45")
        self.lbl_iou_val.setStyleSheet("color: #38bdf8; font-weight: 600;")
        h_iou.addStretch()
        h_iou.addWidget(self.lbl_iou_val)
        v_params.addLayout(h_iou)
        self.sld_iou = QSlider(Qt.Horizontal)
        self.sld_iou.setRange(1, 99)
        self.sld_iou.setValue(45)
        self.sld_iou.valueChanged.connect(lambda v: self.lbl_iou_val.setText(f"{v / 100.0:.2f}"))
        v_params.addWidget(self.sld_iou)
        layout.addWidget(grp_params)

        # 3. ByteTrack Tuning Box
        grp_bt = QGroupBox("ByteTrack Association")
        bt_form = QFormLayout(grp_bt)

        self.spin_track_thresh = QDoubleSpinBox()
        self.spin_track_thresh.setRange(0.05, 0.95)
        self.spin_track_thresh.setSingleStep(0.05)
        self.spin_track_thresh.setValue(0.45)

        self.spin_track_buffer = QSpinBox()
        self.spin_track_buffer.setRange(1, 300)
        self.spin_track_buffer.setValue(30)
        self.spin_track_buffer.setSuffix(" frames")

        self.spin_match_thresh = QDoubleSpinBox()
        self.spin_match_thresh.setRange(0.2, 0.95)
        self.spin_match_thresh.setSingleStep(0.05)
        self.spin_match_thresh.setValue(0.75)

        self.spin_frame_stride = QSpinBox()
        self.spin_frame_stride.setRange(1, 15)
        self.spin_frame_stride.setValue(1)
        self.spin_frame_stride.setToolTip(
            "Run YOLO every N frames and linearly interpolate skipped frames for huge speedups."
        )

        bt_form.addRow("High-Conf Split:", self.spin_track_thresh)
        bt_form.addRow("Lost Track Buffer:", self.spin_track_buffer)
        bt_form.addRow("Match Cost Limit:", self.spin_match_thresh)
        bt_form.addRow("Frame Stride:", self.spin_frame_stride)
        layout.addWidget(grp_bt)

        # 4. Actions Box
        grp_actions = QGroupBox("Execution")
        v_actions = QVBoxLayout(grp_actions)

        self.btn_auto_tag = QPushButton("Auto-Tag Current Frame (Ctrl+F)")
        self.btn_auto_tag.clicked.connect(self._on_auto_tag_clicked)
        v_actions.addWidget(self.btn_auto_tag)

        self.btn_batch_track = QPushButton("Batch ByteTrack Video... (Ctrl+B)")
        self.btn_batch_track.setObjectName("primaryButton")
        self.btn_batch_track.clicked.connect(self._on_batch_track_clicked)
        v_actions.addWidget(self.btn_batch_track)

        self.btn_cancel_batch = QPushButton("Cancel Batch Processing")
        self.btn_cancel_batch.setObjectName("dangerButton")
        self.btn_cancel_batch.setEnabled(False)
        self.btn_cancel_batch.clicked.connect(self.batch_cancel_requested.emit)
        v_actions.addWidget(self.btn_cancel_batch)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setVisible(False)
        v_actions.addWidget(self.progress_bar)

        self.lbl_batch_status = QLabel("")
        self.lbl_batch_status.setWordWrap(True)
        self.lbl_batch_status.setStyleSheet("color: #9ca3af; font-size: 11px;")
        v_actions.addWidget(self.lbl_batch_status)

        layout.addWidget(grp_actions)
        layout.addStretch(1)

    def get_tracker_params(self) -> Dict[str, float | int]:
        return {
            "track_thresh": self.spin_track_thresh.value(),
            "track_buffer": self.spin_track_buffer.value(),
            "match_thresh": self.spin_match_thresh.value(),
            "frame_stride": self.spin_frame_stride.value(),
        }

    def apply_settings(self, settings: Dict) -> None:
        conf = int(round(float(settings.get("confidence_threshold", 0.25)) * 100))
        iou = int(round(float(settings.get("iou_threshold", 0.45)) * 100))
        self.sld_conf.setValue(max(1, min(99, conf)))
        self.sld_iou.setValue(max(1, min(99, iou)))
        self.spin_track_thresh.setValue(float(settings.get("track_thresh", 0.45)))
        self.spin_track_buffer.setValue(int(settings.get("track_buffer", 30)))
        self.spin_match_thresh.setValue(float(settings.get("match_thresh", 0.75)))
        self.spin_frame_stride.setValue(int(settings.get("frame_stride", 1)))

    def _on_load_weights_clicked(self) -> None:
        if not self.detector.is_available:
            QMessageBox.information(
                self,
                "Optional AI Runtime",
                "This build does not include PyTorch / Ultralytics.\n\n"
                "To enable YOLO inference and batch ByteTrack:\n"
                "  pip install torch torchvision ultralytics\n"
                "and run FrameTag Suite from Python (`python app.py`).",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Load YOLO Weights File", "", "PyTorch Weights (*.pt);;All Files (*)"
        )
        if path:
            device_pref = self.cmb_device.currentText()
            success = self.detector.load_model(path, device_pref)
            if success:
                cls_count = len(self.detector.class_names)
                self.lbl_model_info.setText(
                    f"Loaded: {os.path.basename(path)} [{self.detector.device_name}]\n"
                    f"Classes: {cls_count}"
                )
                self.lbl_model_info.setStyleSheet("color: #4ade80; font-weight: 600;")
                self.model_loaded.emit(path, self.detector.device_name)
            else:
                self.lbl_model_info.setText(f"Error: {self.detector.last_error or 'Failed to load weights.'}")
                self.lbl_model_info.setStyleSheet("color: #f87171; font-weight: 600;")

    def _ensure_model_ready(self) -> bool:
        if not self.detector.is_available:
            self._on_load_weights_clicked()
            return False
        if not self.detector.is_loaded:
            QMessageBox.warning(self, "No Model Loaded", "Please load YOLO weights (.pt) first.")
            return False
        return True

    def _on_auto_tag_clicked(self) -> None:
        if not self._ensure_model_ready():
            return
        self.auto_tag_single_requested.emit(self.sld_conf.value() / 100.0, self.sld_iou.value() / 100.0, [])

    def _on_batch_track_clicked(self) -> None:
        if not self._ensure_model_ready():
            return
        self.batch_track_requested.emit(self.sld_conf.value() / 100.0, self.sld_iou.value() / 100.0, [])

    def start_batch_hud(self) -> None:
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.lbl_batch_status.setText("Initializing ByteTrack worker...")
        self.btn_batch_track.setEnabled(False)
        self.btn_cancel_batch.setEnabled(True)

    def update_batch_hud(self, current: int, total: int, message: str) -> None:
        if total > 0:
            pct = min(100, max(0, int((current / total) * 100)))
            self.progress_bar.setValue(pct)
        self.lbl_batch_status.setText(message)

    def finish_batch_hud(self, message: str = "Batch tracking complete.", is_error: bool = False) -> None:
        self.progress_bar.setValue(0 if is_error else 100)
        self.lbl_batch_status.setText(message)
        self.lbl_batch_status.setStyleSheet(
            "color: #f87171; font-size: 11px;" if is_error else "color: #4ade80; font-size: 11px;"
        )
        self.btn_batch_track.setEnabled(True)
        self.btn_cancel_batch.setEnabled(False)
