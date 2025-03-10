"""
OutputAgent — Display and Save
Draws zones, tracking boxes, and statistics on the frame and saves the video.
Runs on the Main Thread (OpenCV GUI requirement).
"""

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import VIDEO_PATH, get_logger

logger = get_logger("OutputAgent")

# Fixed colors for Tracking IDs (cyclic)
_ID_COLORS = [
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
    (255, 255, 100), (255, 100, 255), (100, 255, 255),
    (200, 150, 50),  (50, 200, 150),  (150, 50, 200),
]


def _id_color(track_id: int) -> Tuple[int, int, int]:
    return _ID_COLORS[track_id % len(_ID_COLORS)]


class OutputAgent:
    """Draws everything on the frame and displays it — runs on Main Thread."""

    def __init__(
        self,
        input_queue,
        zones_config: List[Dict],
        save_video: bool = True,
    ) -> None:
        self.input_queue  = input_queue
        self.zones_config = zones_config
        self.save_video   = save_video
        self._writer: Optional[cv2.VideoWriter] = None
        self._frame_size: Optional[Tuple[int, int]] = None

    # ── Initialize VideoWriter ─────────────────────────────────────────────────
    def _init_writer(self, frame: np.ndarray) -> None:
        if self._writer or not self.save_video:
            return
        h, w = frame.shape[:2]
        self._frame_size = (w, h)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self._writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, 20.0, (w, h))
        logger.info("Saving video to: %s", VIDEO_PATH)

    # ── Draw Zones ─────────────────────────────────────────────────────────────
    def _draw_zones(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        for zone in self.zones_config:
            pts = np.array(
                [(int(x * w), int(y * h)) for x, y in zone["points"]],
                dtype=np.int32,
            )
            color = zone["color"]
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            # Zone name
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(frame, zone["name"], (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # ── Draw Persons ───────────────────────────────────────────────────────────
    def _draw_persons(
        self,
        frame: np.ndarray,
        persons: List,
        person_zones: Dict[int, Optional[str]],
    ) -> None:
        for p in persons:
            color = _id_color(p.track_id)
            x1, y1, x2, y2 = p.bbox
            zone_label = person_zones.get(p.track_id) or "Outside_Zones"

            # Tracking box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Center point
            cv2.circle(frame, p.centroid, 4, color, -1)

            # Label: ID + Zone + Confidence
            label = f"ID{p.track_id} | {zone_label} | {p.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Statistics Panel ───────────────────────────────────────────────────────
    def _draw_stats(self, frame: np.ndarray, stats: Dict[str, Any], frame_num: int) -> None:
        h, w = frame.shape[:2]
        panel_w = 260
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        lines = [
            f"Frame: {frame_num}",
            f"In Frame: {stats['persons_in_frame']} person(s)",
            f"Total: {stats['total_persons']} person(s)",
            f"Events: {stats['total_events']}",
            "-- Zone Distribution --",
        ]
        for zone, count in stats.get("zone_distribution", {}).items():
            lines.append(f"  {zone}: {count}")

        y = 22
        for line in lines:
            cv2.putText(frame, line, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
            y += 22

        # Instructions at bottom of screen
        cv2.putText(frame, "Press Q to stop", (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self, stop_event: threading.Event) -> None:
        logger.info("OutputAgent started — press Q to stop.")
        fps_timer = time.monotonic()
        fps_count = 0
        fps_display = 0.0

        while not stop_event.is_set():
            try:
                frame_num, frame, persons, person_zones, events, stats = \
                    self.input_queue.get(timeout=0.05)
            except Exception:
                # Check if window is still open
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                continue

            self._init_writer(frame)

            # Draw layers in order
            self._draw_zones(frame)
            self._draw_persons(frame, persons, person_zones)
            self._draw_stats(frame, stats, frame_num)

            # FPS
            fps_count += 1
            elapsed = time.monotonic() - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count   = 0
                fps_timer   = time.monotonic()
            h, w = frame.shape[:2]
            cv2.putText(frame, f"FPS: {fps_display:.1f}", (w - 100, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            if self._writer:
                self._writer.write(frame)

            cv2.imshow("SmartSurveillance — Smart Surveillance System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()

        # Cleanup
        if self._writer:
            self._writer.release()
        cv2.destroyAllWindows()
        logger.info("OutputAgent closed the window.")
