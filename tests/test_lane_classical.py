import cv2
import numpy as np

from src.lane.classical import ClassicalLaneDetector


def test_dashed_lane_segments_are_merged() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    for y in range(210, 350, 34):
        cv2.line(frame, (260 - (y - 210) // 5, y), (250 - (y - 210) // 5, y + 18), (245, 245, 245), 4)
        cv2.line(frame, (380 + (y - 210) // 5, y), (390 + (y - 210) // 5, y + 18), (245, 245, 245), 4)

    lanes, confidence = ClassicalLaneDetector().detect(frame)

    assert lanes.left_lane is not None
    assert lanes.right_lane is not None
    assert lanes.ego_lane_polygon is not None
    assert confidence > 0.0
