# Smart Surveillance System — Person Tracking & Zone Monitoring

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics_8.1.47-purple)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9.0-green?logo=opencv&logoColor=white)
![Real-Time](https://img.shields.io/badge/Processing-Real--Time-red)

---

## Overview

Smart Surveillance is a real-time computer vision system that detects and persistently tracks every person in a video feed, monitors their movement across configurable zones, and records live statistics — all without a single frame of delay.

The system accepts any OpenCV-compatible source (webcam index or video file path). Each detected person receives a stable tracking ID that persists across frames. Three spatial zones divide the frame into entry, middle, and exit regions; every crossing triggers an event that is logged both to the console and to a timestamped CSV file. A live statistics dashboard is rendered directly on the video output, and the annotated stream can optionally be saved as a video file.

The architecture is fully multi-agent: five independent agents communicate exclusively through thread-safe queues, so detection, zone analysis, statistics, and display all run in parallel with no shared mutable state between them.

---

## Multi-Agent Architecture

```
[Webcam / Video File]
        |
        |  raw frames
        v
VideoCaptureAgent  (background thread)
        |  resized frames
        v
DetectionTrackingAgent  (background thread)   — YOLOv8 + ByteTrack
        |  tracked persons + bounding boxes + IDs
        v
ZoneMonitorAgent  (background thread)
        |  persons + zone assignments + entry/exit events
        v
StatisticsAgent  (background thread)
        |  persons + zone data + events + live stats snapshot
        v
OutputAgent  (main thread — required by OpenCV GUI)
        |
        +-- annotated display window
        +-- optional .avi video file
        +-- optional timestamped .csv event log
```

Each agent communicates only through a bounded `Queue(maxsize=2)`. If a downstream agent is busy, the oldest frame is dropped so the system always processes the most recent input. All background agents run as daemon threads and are started and joined cleanly through a shared `stop_event`.

---

## Features

### Person Tracking
- YOLOv8n detects persons in every frame (COCO class 0 only).
- ByteTrack assigns each person a persistent numeric ID that survives occlusion and re-entry.
- Each person is annotated with a colored bounding box, a centroid dot, and a label showing `ID | Zone | Confidence`.
- Up to nine visually distinct colors are cycled across tracking IDs.

### Zone Monitoring
- Three polygon zones are defined as normalized coordinates (0.0–1.0), making them resolution-independent.
- Default layout: **Entry Zone** (left third), **Middle Zone** (center third), **Exit Zone** (right third).
- Each zone is rendered with a semi-transparent colored fill and a solid border.
- Every time a person's centroid crosses a zone boundary, a discrete `entry` or `exit` event is fired and appended to the CSV log.
- Persons who leave the frame entirely generate a `left_frame` event so dwell-time accounting remains accurate.

### Real-Time Statistics Dashboard
- A dark semi-transparent side panel is rendered on every frame showing:
  - Current frame number
  - Persons currently visible in the frame
  - Total unique persons seen since the session started
  - Total zone-transition events fired
  - Per-zone live headcount
- FPS counter displayed in the top-right corner.

### Session Logging and Export
- **CSV export** — every entry, exit, and frame-leave event is written as a row with timestamp, frame number, person ID, zone name, event type, and total person count.
- **Video export** — the fully annotated stream is saved as an `.avi` file (XVID codec, 20 fps) in `outputs/videos/`.
- **Log files** — all agents write structured `DEBUG`/`INFO` logs to a shared timestamped `.log` file in `logs/`.
- All output filenames include a `YYYYMMDD_HHMMSS` session timestamp so runs never overwrite each other.

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure the system

Open `configs/config.py` and set the values you need:

| Setting | Default | Description |
|---|---|---|
| `SOURCE` | `0` | Webcam index (`0`) or path to a video file (e.g. `"video.mp4"`) |
| `MODEL_PATH` | `"yolov8n.pt"` | YOLOv8 weights file — downloaded automatically on first run |
| `CONFIDENCE` | `0.40` | Detection confidence threshold |
| `IOU_THRESHOLD` | `0.50` | Non-maximum suppression IoU threshold |
| `TARGET_WIDTH` | `640` | Frame width after resize (height scales proportionally) |
| `ZONES` | 3 default zones | List of polygon zones — each has `name`, `points` (normalized), and `color` (BGR) |
| `SAVE_VIDEO` | `True` | Save annotated output to `.avi` |
| `SAVE_CSV` | `True` | Log zone events to `.csv` |

### 3. Run the system

```bash
python src/main.py
```

Press **Q** in the display window to stop the session cleanly. All threads are joined and output files are finalized before the process exits.

---

## Project Structure

```
SmartSurveillance/
|
|-- configs/
|   `-- config.py              # All tuneable parameters (source, zones, thresholds)
|
|-- src/
|   |-- main.py                # Entry point — wires agents together and starts threads
|   |-- video_capture.py       # VideoCaptureAgent — reads and resizes frames
|   |-- detection_tracking.py  # DetectionTrackingAgent — YOLOv8 + ByteTrack inference
|   |-- zone_monitor.py        # ZoneMonitorAgent — polygon hit-test + entry/exit events
|   |-- stats_agent.py         # StatisticsAgent — unique persons, dwell time, zone counts
|   |-- output_display.py      # OutputAgent — rendering, VideoWriter, CSV logging
|   `-- utils.py               # Shared logger, CSV helpers, path constants
|
|-- outputs/
|   |-- csv/                   # Timestamped event logs (YYYYMMDD_HHMMSS.csv)
|   `-- videos/                # Timestamped annotated video recordings (.avi)
|
|-- logs/                      # Per-session debug logs (YYYYMMDD_HHMMSS.log)
|-- yolov8n.pt                 # YOLOv8 nano weights
`-- requirements.txt
```

---

## Tech Stack

| Component | Technology | Version |
|---|---|---|
| Language | Python | 3.11 |
| Detection model | YOLOv8 (nano) via Ultralytics | 8.1.47 |
| Multi-object tracker | ByteTrack (built into Ultralytics) | — |
| Computer vision | OpenCV | 4.9.0 |
| Numerical ops | NumPy | 1.26.4 |
| Data export | Pandas / csv stdlib | 2.2.1 |
| Concurrency | Python `threading` + `queue` | stdlib |
| Zone geometry | `cv2.pointPolygonTest` | — |
