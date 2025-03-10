"""
StatisticsAgent — Statistics
Tracks: total person count, count per zone, dwell time.
Runs in a separate thread.
"""

import threading
import time
from collections import defaultdict
from queue import Empty, Full, Queue
from typing import Any, Dict, List, Optional, Tuple

from utils import get_logger

logger = get_logger("StatisticsAgent")


class StatisticsAgent(threading.Thread):
    """
    Computes and stores statistics for the full surveillance session.
    Passes (frame_num, frame, persons, person_zones, events, stats) to OutputAgent.
    """

    def __init__(self, input_queue: Queue, output_queue: Queue) -> None:
        super().__init__(name="StatisticsAgent", daemon=True)
        self.input_queue  = input_queue
        self.output_queue = output_queue
        self._stop_event  = threading.Event()

        # Session statistics
        self._unique_persons: set          = set()          # all IDs seen
        self._dwell_start: Dict[int, float] = {}            # entry time per person per zone
        self._zone_dwell:  Dict[str, float] = defaultdict(float)  # total dwell time per zone
        self._zone_counts: Dict[str, int]   = defaultdict(int)    # current count per zone
        self._total_events: int             = 0

    # ── Control ───────────────────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop_event.set()

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ── Summary ───────────────────────────────────────────────────────────────
    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_persons":  len(self._unique_persons),
            "total_events": self._total_events,
            "zone_dwell_time": dict(self._zone_dwell),
        }

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        logger.info("StatisticsAgent started.")
        import time as _time
        now = _time.monotonic

        while not self.stopped():
            try:
                frame_num, frame, persons, person_zones, events = self.input_queue.get(timeout=1.0)
            except Empty:
                continue

            t = now()

            # Update unique persons
            for p in persons:
                self._unique_persons.add(p.track_id)

            # Update entry/exit events to compute dwell time
            for event in events:
                pid   = event["id"]
                zone  = event["zone"]
                event_type = event["event"]
                self._total_events += 1

                if event_type == "entry":
                    self._dwell_start[(pid, zone)] = t
                elif event_type in ("exit", "left_frame"):
                    start = self._dwell_start.pop((pid, zone), None)
                    if start:
                        self._zone_dwell[zone] += t - start

            # Current person count per zone
            self._zone_counts = defaultdict(int)
            for pid, zone in person_zones.items():
                if zone:
                    self._zone_counts[zone] += 1

            # Statistics to send to OutputAgent
            stats = {
                "total_persons":  len(self._unique_persons),
                "persons_in_frame":  len(persons),
                "zone_distribution":   dict(self._zone_counts),
                "total_events": self._total_events,
            }

            try:
                self.output_queue.put_nowait(
                    (frame_num, frame, persons, person_zones, events, stats)
                )
            except Full:
                pass

        logger.info("StatisticsAgent stopped.")
        logger.info("Session summary: %s", self.get_summary())
