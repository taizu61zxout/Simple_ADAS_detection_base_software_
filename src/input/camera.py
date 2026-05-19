from __future__ import annotations

import cv2
import numpy as np


class CameraSource:
    def __init__(self, index: int = 0):
        self.index = index
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {self.index}")
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def read(self) -> tuple[bool, np.ndarray]:
        if self._cap is None:
            raise RuntimeError("Camera source is not opened")
        return self._cap.read()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 30.0
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)

    @property
    def frame_size(self) -> tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)

    @property
    def frame_count(self) -> int | None:
        return None

    def seek(self, frame_idx: int) -> bool:
        return False

    @staticmethod
    def list_devices(max_index: int = 4) -> list[int]:
        """連続して 2 つ失敗したら打ち切る (OpenCV のノイズ警告を抑制)。"""
        found: list[int] = []
        consecutive_misses = 0
        for index in range(max_index):
            cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
            ok = cap.isOpened()
            if not ok:
                cap.release()
                cap = cv2.VideoCapture(index)
                ok = cap.isOpened()
            cap.release()
            if ok:
                found.append(index)
                consecutive_misses = 0
            else:
                consecutive_misses += 1
                if consecutive_misses >= 2 and found:
                    break
        return found
