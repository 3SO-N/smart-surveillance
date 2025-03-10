"""
ZoneMonitorAgent — Zone Monitoring
Inspects each person and determines which zone they are in, and detects entry/exit events.
Runs in a separate thread.
"""

import threading
from queue import Empty, Full, Queue
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import get_logger, log_event

logger = get_logger("ZoneMonitorAgent")


def _build_polygon(points_norm: List[Tuple], frame_w: int, frame_h: int) -> np.ndarray:
    """Convert zone points (0–1) to actual pixels based on frame dimensions."""
    return np.array(
        [(int(x * frame_w), int(y * frame_h)) for x, y in points_norm],
        dtype=np.int32,
    )


def _point_in_polygon(point: Tuple[int, int], polygon: np.ndarray) -> bool:
    """Is the point inside the polygon? (OpenCV pointPolygonTest)"""
    result = cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), measureDist=False)
    return result >= 0


class ZoneMonitorAgent(threading.Thread):
    """
    Receives (frame_num, frame, persons) from DetectionTracking.
    Computes each person's zone, detects entry/exit, passes results to StatisticsAgent.
    """

    def __init__(
        self,
        input_queue:  Queue,
        output_queue: Queue,
        zones_config: List[Dict[str, Any]],
    ) -> None:
        super().__init__(name="ZoneMonitorAgent", daemon=True)
        self.input_queue  = input_queue
        self.output_queue = output_queue
        self.zones_config = zones_config
        self._stop_event  = threading.Event()

        # Previous zone record per person {track_id: zone_name or None}
        self._prev_zone: Dict[int, Optional[str]] = {}
        # Frame dimensions (determined from first frame)
        self._frame_size: Optional[Tuple[int, int]] = None
        # Pixel-built polygons {zone_name: np.ndarray}
        self._polygons: Dict[str, np.ndarray] = {}

    # ── Control ───────────────────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop_event.set()

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ── Build Polygons ─────────────────────────────────────────────────────────
    def _init_polygons(self, frame_h: int, frame_w: int) -> None:
        if self._frame_size == (frame_h, frame_w):
            return
        self._frame_size = (frame_h, frame_w)
        self._polygons = {
            z["name"]: _build_polygon(z["points"], frame_w, frame_h)
            for z in self.zones_config
        }
        logger.info("Built %d zones for frame size %dx%d.", len(self._polygons), frame_w, frame_h)

    # ── Determine Zone ─────────────────────────────────────────────────────────
    def _zone_of(self, centroid: Tuple[int, int]) -> Optional[str]:
        """Return name of first zone containing the centroid, or None."""
        for zone_name, polygon in self._polygons.items():
            if _point_in_polygon(centroid, polygon):
                return zone_name
        return None

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        logger.info("ZoneMonitorAgent started.")
        while not self.stopped():
            try:
                frame_num, frame, persons = self.input_queue.get(timeout=1.0)
            except Empty:
                continue

            h, w = frame.shape[:2]
            self._init_polygons(h, w)

            events: List[Dict] = []   # events for this frame
            current_ids = {p.track_id for p in persons}

            # Detect persons who left the frame entirely
            for gone_id in list(self._prev_zone.keys()):
                if gone_id not in current_ids:
                    prev = self._prev_zone.pop(gone_id)
                    if prev:
                        events.append({"id": gone_id, "zone": prev, "event": "left_frame"})
                        log_event(frame_num, gone_id, prev, "left_frame", len(current_ids))

            # Check each person
            person_zones: Dict[int, Optional[str]] = {}
            for p in persons:
                zone = self._zone_of(p.centroid)
                person_zones[p.track_id] = zone
                prev_zone = self._prev_zone.get(p.track_id)

                if zone != prev_zone:
                    # Transition event
                    if prev_zone:
                        events.append({"id": p.track_id, "zone": prev_zone, "event": "exit"})
                        log_event(frame_num, p.track_id, prev_zone, "exit", len(current_ids))
                    if zone:
                        events.append({"id": p.track_id, "zone": zone, "event": "entry"})
                        log_event(frame_num, p.track_id, zone, "entry", len(current_ids))

                self._prev_zone[p.track_id] = zone

            try:
                self.output_queue.put_nowait((frame_num, frame, persons, person_zones, events))
            except Full:
                pass

        logger.info("ZoneMonitorAgent stopped.")
