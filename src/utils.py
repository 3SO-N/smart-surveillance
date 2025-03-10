"""
SmartSurveillance — Shared Utilities
"""

import csv
import logging
import sys
from datetime import datetime
from pathlib import Path

# ── Project Paths ─────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
CSV_DIR     = OUTPUTS_DIR / "csv"
VIDEO_DIR   = OUTPUTS_DIR / "videos"
LOGS_DIR    = ROOT_DIR / "logs"

for _d in (CSV_DIR, VIDEO_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Unified session name (timestamp) ──────────────────────────────────────────
SESSION_NAME = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH     = CSV_DIR  / f"session_{SESSION_NAME}.csv"
VIDEO_PATH   = VIDEO_DIR / f"surveillance_{SESSION_NAME}.avi"


# ── Logger ────────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """Create a uniformly formatted logger."""
    log_file = LOGS_DIR / f"{SESSION_NAME}.log"
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ── CSV ───────────────────────────────────────────────────────────────────────
_CSV_HEADERS = [
    "time", "frame_number", "person_id",
    "zone", "event", "total_persons",
]

def init_csv() -> None:
    """Create CSV file with headers."""
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=_CSV_HEADERS).writeheader()


def log_event(frame_num: int, person_id: int, zone: str, event: str, total: int) -> None:
    """Log a single event to CSV."""
    row = {
        "time":              datetime.now().strftime("%H:%M:%S"),
        "frame_number":         frame_num,
        "person_id":        person_id,
        "zone":            zone,
        "event":              event,
        "total_persons": total,
    }
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        csv.DictWriter(f, fieldnames=_CSV_HEADERS).writerow(row)
