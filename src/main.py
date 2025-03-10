"""
================================================================================
Project     : SmartSurveillance
Description : A real-time smart surveillance system that detects and tracks
              people with stable IDs, monitors their entry and exit from defined
              zones, and logs statistics.
Author      : Asim Almuayqili
Date        : 2025-12-10
Version     : 1.0.0
================================================================================

System Architecture (Pipeline):

    [Camera / Video File]
           │ raw frames
           ▼
    VideoCaptureAgent (Thread)        <- reads and resizes frames
           │
           ▼
    DetectionTrackingAgent (Thread)   <- YOLOv8 + ByteTrack -> persons + IDs
           │
           ▼
    ZoneMonitorAgent (Thread)         <- determines each person's zone + entry/exit events
           │
           ▼
    StatisticsAgent (Thread)          <- person count, distribution, dwell time
           │
           ▼
    OutputAgent (Main Thread)         <- display + save video + CSV

All Agents communicate via thread-safe Queues — fully independent.
"""

import sys
import threading
from pathlib import Path
from queue import Queue

# Allow `python src/main.py` from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "configs"))

from config import (
    CONFIDENCE, IOU_THRESHOLD, MODEL_PATH,
    QUEUE_SIZE, SAVE_CSV, SAVE_VIDEO, SOURCE,
    TARGET_WIDTH, ZONES,
)
from detection_tracking import DetectionTrackingAgent
from output_display import OutputAgent
from stats_agent import StatisticsAgent
from utils import get_logger, init_csv
from video_capture import VideoCaptureAgent
from zone_monitor import ZoneMonitorAgent

logger = get_logger("main")


def main() -> None:
    logger.info("=" * 60)
    logger.info("SmartSurveillance v1.0.0 — Smart Surveillance System")
    logger.info("=" * 60)
    logger.info("Source: %s | Zones: %d", SOURCE, len(ZONES))

    if SAVE_CSV:
        init_csv()
        logger.info("CSV logging enabled.")

    # ── Queues between Agents ──────────────────────────────────────────────────
    q_capture    = Queue(maxsize=QUEUE_SIZE)
    q_detected   = Queue(maxsize=QUEUE_SIZE)
    q_zoned      = Queue(maxsize=QUEUE_SIZE)
    q_stats      = Queue(maxsize=QUEUE_SIZE)
    stop_event   = threading.Event()

    # ── Create Agents ──────────────────────────────────────────────────────────
    capture_agent = VideoCaptureAgent(
        source       = SOURCE,
        output_queue = q_capture,
        target_width = TARGET_WIDTH,
    )

    detection_agent = DetectionTrackingAgent(
        input_queue  = q_capture,
        output_queue = q_detected,
        model_path   = MODEL_PATH,
        confidence   = CONFIDENCE,
        iou          = IOU_THRESHOLD,
    )

    zone_agent = ZoneMonitorAgent(
        input_queue  = q_detected,
        output_queue = q_zoned,
        zones_config = ZONES,
    )

    stats_agent = StatisticsAgent(
        input_queue  = q_zoned,
        output_queue = q_stats,
    )

    output_agent = OutputAgent(
        input_queue  = q_stats,
        zones_config = ZONES,
        save_video   = SAVE_VIDEO,
    )

    # ── Start Background Threads ───────────────────────────────────────────────
    background_agents = [capture_agent, detection_agent, zone_agent, stats_agent]
    for agent in background_agents:
        agent.start()
        logger.info("%s started.", agent.name)

    # ── OutputAgent on Main Thread (OpenCV requirement) ────────────────────────
    try:
        output_agent.run(stop_event)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down...")
        stop_event.set()
    finally:
        for agent in background_agents:
            agent.stop()
        for agent in background_agents:
            agent.join(timeout=3.0)
            logger.info("%s stopped.", agent.name)

        logger.info("=" * 60)
        logger.info("SmartSurveillance shut down successfully.")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
