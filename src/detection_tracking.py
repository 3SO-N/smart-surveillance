"""
DetectionTrackingAgent — Detection and Tracking
Uses YOLOv8 + ByteTrack to detect and track people with stable IDs.
Runs in a separate thread.
"""

import threading
from queue import Empty, Full, Queue
from typing import List, NamedTuple

import numpy as np
from ultralytics import YOLO

from utils import get_logger

logger = get_logger("DetectionTrackingAgent")

PERSON_CLASS = 0   # class ID for "person" in COCO model


class TrackedPerson(NamedTuple):
    """Data for a detected and tracked person in a single frame."""
    track_id:  int              # stable tracking ID across frames
    bbox:      tuple            # (x1, y1, x2, y2) in pixels
    centroid:  tuple            # (cx, cy) person center
    confidence: float           # confidence score


class DetectionTrackingAgent(threading.Thread):
    """Takes a raw frame -> returns a list of TrackedPerson + original frame."""

    def __init__(
        self,
        input_queue:  Queue,
        output_queue: Queue,
        model_path:   str   = "yolov8n.pt",
        confidence:   float = 0.40,
        iou:          float = 0.50,
    ) -> None:
        super().__init__(name="DetectionTrackingAgent", daemon=True)
        self.input_queue  = input_queue
        self.output_queue = output_queue
        self.confidence   = confidence
        self.iou          = iou
        self._stop_event  = threading.Event()

        logger.info("Loading model: %s", model_path)
        self.model = YOLO(model_path)
        logger.info("Model ready.")

    # ── Control ───────────────────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop_event.set()

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ── Detection and Tracking ────────────────────────────────────────────────
    def _detect_and_track(self, frame: np.ndarray) -> List[TrackedPerson]:
        """Run YOLOv8 + ByteTrack on a single frame, return only persons."""
        results = self.model.track(
            frame,
            persist=True,           # ByteTrack remembers IDs between frames
            classes=[PERSON_CLASS],
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
            device='cpu',
        )

        persons: List[TrackedPerson] = []
        if results[0].boxes is None:
            return persons

        boxes = results[0].boxes
        if boxes.id is None:
            return persons   # no tracking results in this frame

        for i in range(len(boxes)):
            track_id   = int(boxes.id[i].item())
            x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
            conf       = float(boxes.conf[i].item())
            cx, cy     = (x1 + x2) // 2, (y1 + y2) // 2

            persons.append(TrackedPerson(
                track_id   = track_id,
                bbox       = (x1, y1, x2, y2),
                centroid   = (cx, cy),
                confidence = conf,
            ))

        return persons

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        logger.info("DetectionTrackingAgent started.")
        while not self.stopped():
            try:
                frame_num, frame = self.input_queue.get(timeout=1.0)
            except Empty:
                continue

            persons = self._detect_and_track(frame)

            try:
                self.output_queue.put_nowait((frame_num, frame, persons))
            except Full:
                pass

        logger.info("DetectionTrackingAgent stopped.")
