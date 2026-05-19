from __future__ import annotations

import cv2
import numpy as np


def resize_for_processing(frame: np.ndarray, max_width: int | None) -> tuple[np.ndarray, float]:
    if not max_width or max_width <= 0:
        return frame, 1.0
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame, 1.0
    scale = max_width / width
    resized = cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale
