# FrameTag-Suite v2.1

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![GUI](https://img.shields.io/badge/GUI-PySide6-green.svg)](https://pypi.org/project/PySide6/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Contrib-red.svg)](https://opencv.org/)
[![Tracking](https://img.shields.io/badge/Tracking-ByteTrack%20%7C%20CSRT-orange.svg)](#)
[![Build](https://img.shields.io/badge/Windows-.exe%20Release-0ea5e9.svg)](#building-the-windows-exe)

**FrameTag-Suite** is a high-throughput desktop workstation for video annotation, multi-object tracking, and computer vision dataset curation. Built with Python, PySide6, OpenCV Contrib, and NumPy, it pairs responsive manual annotation tools with real **ByteTrack** multi-object tracking, **OpenCV CSRT** visual step-tracking, keyframe interpolation, optional **YOLO** AI auto-labeling, dataset QA auditing, and lossless export/import pipelines.

---

## Key Features

* **Interactive Graphics Canvas:** Low-latency 2D bounding box creation with Left/Right drag-to-draw, live dimension badge & crosshair overlay, 8-directional cosmetic resize handles, boundary clamping, true RGB color rendering, and working **Onion-Skin ghosting** (`Off` / `Previous` / `Next` / `Both`).
* **Top Pro Studio Toolbar:** One-click switching between `Draw`, `Select`, and `Pan` modes, Undo/Redo with action descriptions, Onion-Skin dropdown, Fit/1:1 zoom, Track Lanes toggle, Auto-Tag, QA Audit, and Export.
* **Drag & Drop + Recent Projects:** Drop any video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`), image sequence folder, or `.fts` project file directly onto the window.
* **Cadence Hotkey Workflow:** Rapid forward box propagation (`D` for +1 frame, `F` for +20 frames), track termination (`E`), keyframe interpolation (`I`), and occlusion/outside toggles (`X` / `O`).
* **Real Pure-NumPy ByteTrack Engine:**
  * 8-state constant-velocity Kalman filter (`[cx, cy, a, h, vx, vy, va, vh]`).
  * Vectorized IoU association with optimal 1-to-1 matching and class-consistency enforcement.
  * Authentic two-stage **BYTE** matching (high-confidence match + low-confidence recovery) with configurable lost-track buffer and **frame stride** linear interpolation.
* **Visual Object Tracking:** Single-object frame-step tracking via OpenCV CSRT (`Enter`) with drift/collapse guards and full Undo support.
* **AI-Assisted Detection (Optional):** In-app Ultralytics YOLO integration (`.pt` weights) for single-frame auto-tagging and batch ByteTrack pre-labeling on CUDA / MPS / CPU.
* **Dataset Quality Audit (QA) & Analytics:** Detects degenerate/zero-area boxes, out-of-bounds coordinates, extreme aspect ratios, velocity jumps/ID swaps, and orphaned interpolations — double-click any row to jump right to the frame.
* **Bidirectional Dataset Pipelines:** Export/Import **YOLO** (`.txt` detection & track), **COCO** (`.json`), **MOT Challenge** (`gt.txt`), plus export **Pascal VOC** (`.xml`), **CSV** spreadsheets, **Train/Val/Test split YOLO datasets** (`data.yaml`), **Privacy Anonymization videos** (blur / mosaic / blackout), **Verification Overlay videos**, and **Sub-clips** — all non-destructive to the frame cache.
* **Full Command-Pattern Undo/Redo:** Every edit (create, move/resize with pre-edit snapshot, delete box/track, split, merge, class change, interval purge with track/class/all scope, CSRT step) is cleanly reversible.
* **Crash Recovery & Persistent Settings:** Non-destructive autosave snapshots (never overwrite your active project path), dirty-state exit prompt, and persistent preferences (`~/.frametag_suite/settings.json`).

---

## Hotkeys & Shortcuts

| Shortcut | Action | Context |
| :--- | :--- | :--- |
| **Left / Right Drag** | Draw new bounding box | Canvas (`Draw` mode) |
| **Middle Click Drag** | Pan canvas viewport | Canvas |
| **Arrow Keys** | Nudge selected box (`Shift` = 5 px) | Canvas (`Select` mode) |
| **D** / **F** | Propagate active box(es) forward **+1** / **+20** frames | Global |
| **E** | Terminate active track at current frame | Active Track |
| **I** | Interpolate between previous and current keyframe | Active Track |
| **Return / Enter** | Step-track forward 1 frame using CSRT (Undoable) | Active Track |
| **X** / **O** | Toggle **occluded** / **outside** state | Active Box |
| **Delete** / **Shift+Delete** | Delete active box / entire track | Global |
| **Space** | Play / Pause video playback | Global |
| **Left / Right Arrow** | Step backward / forward 1 frame | Global |
| **Shift + Left / Right** | Jump 10 frames | Global |
| **Alt + Left / Right** | Jump to previous / next keyframe | Global |
| **Home / End** | Jump to first / last frame | Global |
| **Ctrl+O / Ctrl+Shift+O** | Open video file / image sequence folder | Global |
| **Ctrl+S / Ctrl+E / Ctrl+T** | Save project / Export studio / QA Audit | Global |
| **Ctrl+Z / Ctrl+Y** | Undo / Redo last action | Global |
| **Shift+F** / **1** | Fit canvas to window / 1:1 native pixel scale | View |
| **F1** | Show keyboard shortcuts dialog | Global |

---

## Downloads & Packages (Windows, Debian/Ubuntu, Arch Linux)

Grab prebuilt packages directly from **[GitHub Releases](https://github.com/ARTESHMAN/FrameTag-Suite/releases)**:

### Windows (`.exe`)
Download **`FrameTag-Suite.exe`** and run directly — no Python installation required.

```powershell
# Or build locally:
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
```

### Debian / Ubuntu (`.deb`)
Download **`frametag-suite_<version>_amd64.deb`** and install via `apt`:

```bash
sudo apt install ./frametag-suite_*_amd64.deb
frametag-suite
```

### Arch Linux / Manjaro / EndeavourOS (`.pkg.tar.zst` & `PKGBUILD`)
Download **`frametag-suite-<version>-1-x86_64.pkg.tar.zst`** and install via `pacman`:

```bash
sudo pacman -U ./frametag-suite-*-x86_64.pkg.tar.zst
frametag-suite
```

Or build from the included `PKGBUILD`:

```bash
cd packaging/arch
makepkg -si
```

> **Note:** Prebuilt binaries bundle PySide6, OpenCV Contrib (with CSRT tracking), NumPy, and all exporters/importers for fast startup and compact size. To enable **YOLO `.pt` GPU/CPU inference**, run from source with `torch`, `torchvision`, and `ultralytics` installed.

---

## Installation from Source

### Prerequisites
* Python 3.10, 3.11, or 3.12
* Optional: CUDA-capable GPU + PyTorch + Ultralytics for accelerated YOLO inference.

```bash
git clone https://github.com/ARTESHMAN/FrameTag-Suite.git
cd FrameTag-Suite

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

### Running Tests

```bash
python -m pytest -v
```

---

## Project Structure

```text
FrameTag-Suite/
├── app.py                     # PySide6 entry point (supports frozen EXE & CLI args)
├── FrameTag-Suite.spec        # PyInstaller one-file Windows build spec
├── build_exe.ps1              # Automated Windows EXE build script
├── requirements.txt           # Python dependencies
├── assets/
│   ├── icon.ico / icon.png    # Application icons
│   └── style.qss              # Modern dark studio stylesheet
├── config/
│   └── default_config.json    # Default studio settings & ByteTrack parameters
├── core/
│   ├── annotation_manager.py  # Thread-safe dual-indexed annotation database
│   ├── annotation_models.py   # Annotation & Track domain models
│   ├── byte_track.py          # Pure-NumPy Kalman ByteTrack & batch QThread worker
│   ├── cadence.py             # Forward-hold propagation & track termination
│   ├── detector.py            # Optional Ultralytics YOLO wrapper & device resolver
│   ├── frame_cache.py         # Memory-bounded LRU frame cache
│   ├── history_manager.py     # Command Pattern Undo/Redo & transactions
│   ├── interpolation.py       # Linear bbox & polygon interpolation engine
│   ├── project_manager.py     # .fts serialization, recent files & crash recovery
│   ├── track_manager.py       # Track lifecycle, split, merge & lock enforcement
│   ├── tracker.py             # OpenCV visual trackers (CSRT / KCF / MIL)
│   └── video_thread.py        # Video/sequence decoder with GOP read optimization
├── gui/
│   ├── canvas.py              # Interactive GraphicsView (RGB fix, onion-skin, HUD)
│   ├── canvas_items.py        # AnnotationBBoxItem & 8-way resize handles
│   ├── class_panel.py         # Category catalog management & active class selector
│   ├── dialogs.py             # Interval purge, merge conflict & preferences dialogs
│   ├── export_dialog.py       # Export Studio (datasets + privacy/overlay/subclip)
│   ├── main_window.py         # Master studio shell, toolbar, menus & drag-and-drop
│   ├── model_panel.py         # YOLO weights & ByteTrack hyperparameter controls
│   ├── object_panel.py        # Track table with inline visibility/lock toggles
│   ├── properties_panel.py    # Per-box attribute & provenance inspector
│   ├── timeline.py            # Viewport-clipped scrubber & timecode display
│   ├── track_lanes.py         # Zoom-synced multi-track horizontal activity lanes
│   └── validation_dialog.py   # Dataset QA checker & analytics dashboard
├── utils/
│   ├── coco_io.py             # COCO JSON importer/exporter
│   ├── colors.py              # Shared deterministic RGB/BGR/Hex color palette
│   ├── dataset_splitter.py    # Train/Val/Test YOLO dataset exporter + data.yaml
│   ├── dataset_validator.py   # Spatial & temporal anomaly validator
│   ├── io_handlers.py         # Unified I/O & CSV exporter
│   ├── logging_utils.py       # Rotating file + console logging setup
│   ├── mot_io.py              # MOT Challenge importer/exporter
│   ├── privacy.py             # Non-destructive blur/mosaic/blackout video renderer
│   ├── statistics.py          # Dataset analytics calculator
│   ├── timecode.py            # Frame-accurate HH:MM:SS:FF formatting & parsing
│   ├── video_utils.py         # Annotated overlay video & sub-clip extractor
│   ├── voc_io.py              # Pascal VOC XML exporter
│   └── yolo_io.py             # YOLO detection/track importer/exporter
└── tests/
    └── test_suite.py          # Automated unit, regression & GUI smoke tests
```

---

## Supported Formats

### Media Input
* **Video Formats:** `.mp4`, `.avi`, `.mkv`, `.mov`, `.webm`, `.m4v`
* **Image Sequences:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`

### Import / Export Formats
* **YOLO Detection & Track:** `.txt` (`<class_id> <xc> <yc> <w> <h> [track_id]`)
* **MS COCO Instances:** `.json`
* **MOT Challenge:** `gt.txt`
* **Pascal VOC (Export):** `.xml`
* **CSV Spreadsheet (Export):** `.csv`
* **Partitioned YOLO Dataset (Export):** `images/` + `labels/` + `data.yaml`
* **Video Rendering (Export):** Privacy blur/mosaic/blackout, verification overlay, clean sub-clip (`.mp4`)
