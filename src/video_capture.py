"""
VideoCaptureAgent — Reading Video Frames
Runs in a separate thread and puts frames into a queue.
"""

import threading
import time
from queue import Full, Queue
from typing import Union

import cv2

from utils import get_logger

logger = get_logger("VideoCaptureAgent")


class VideoCaptureAgent(threading.Thread):
    """Reads frames from a camera or video file and puts them into output_queue."""

    def __init__(
        self,
        source: Union[int, str],
        output_queue: Queue,
        target_width: int = 640,
    ) -> None:
        super().__init__(name="VideoCaptureAgent", daemon=True)
        self.source       = source
        self.output_queue = output_queue
        self.target_width = target_width
        self._stop_event  = threading.Event()

    # ── Control ───────────────────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop_event.set()

    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        logger.info("Opening source: %s", self.source)
        cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            logger.error("Failed to open source: %s", self.source)
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        logger.info("Source FPS: %.1f", fps)

        frame_num = 0
        while not self.stopped():
            ret, frame = cap.read()
            if not ret:
                logger.info("Source ended or connection lost.")
                break

            # Resize frame for speed
            h, w = frame.shape[:2]
            if w != self.target_width:
                scale  = self.target_width / w
                new_h  = int(h * scale)
                frame  = cv2.resize(frame, (self.target_width, new_h))

            frame_num += 1
            try:
                self.output_queue.put_nowait((frame_num, frame))
            except Full:
                pass   # discard old frame — always take the latest

        cap.release()
        logger.info("VideoCaptureAgent closed the source.")
