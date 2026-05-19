from collections import deque

import numpy as np

from src.render.renderer import Renderer
from src.types import TrackedObject


def test_renderer_draws_track_label_and_motion_vector() -> None:
    image = np.zeros((180, 240, 3), dtype=np.uint8)
    history = deque([(70, 100), (80, 102), (92, 105), (105, 108)], maxlen=30)
    track = TrackedObject(
        track_id=7,
        bbox=(70, 70, 130, 130),
        cls="car",
        conf=0.87,
        velocity=(8.0, 1.5),
        history=history,
        age=4,
        distance_m=12.0,
    )

    renderer = Renderer()
    renderer._update_scale(image)
    renderer._draw_tracks(image, [track], [])

    assert np.count_nonzero(image) > 0
