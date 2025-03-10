"""
SmartSurveillance — Main Configuration
Edit this file to adjust source, zones, and thresholds without touching the code.
"""

from typing import List, Dict, Any

# ── Source ───────────────────────────────────────────────────────────────────
# 0 = default camera
# "path/to/video.mp4" = video file
SOURCE: int | str = 0

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_PATH: str        = "yolov8n.pt"   # auto-downloaded if not present
CONFIDENCE: float      = 0.40
IOU_THRESHOLD: float   = 0.50
TARGET_WIDTH: int      = 640            # frame width after resizing
QUEUE_SIZE: int        = 2              # small = always process latest frame

# ── Zones ────────────────────────────────────────────────────────────────────
# Each zone: name + polygon points (percentage 0.0–1.0 of frame dimensions) + BGR color
ZONES: List[Dict[str, Any]] = [
    {
        "name":   "Entry_Zone",
        "points": [(0.0, 0.0), (0.35, 0.0), (0.35, 1.0), (0.0, 1.0)],
        "color":  (0, 200, 0),    # green
    },
    {
        "name":   "Middle_Zone",
        "points": [(0.35, 0.0), (0.65, 0.0), (0.65, 1.0), (0.35, 1.0)],
        "color":  (0, 165, 255),  # orange
    },
    {
        "name":   "Exit_Zone",
        "points": [(0.65, 0.0), (1.0, 0.0), (1.0, 1.0), (0.65, 1.0)],
        "color":  (0, 0, 220),    # red
    },
]

# ── Recording ─────────────────────────────────────────────────────────────────
SAVE_VIDEO: bool      = True
SAVE_CSV: bool        = True
LOG_EVERY_N_FRAMES: int = 5   # log statistics every N frames to CSV
