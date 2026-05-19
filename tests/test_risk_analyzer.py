from collections import deque

import numpy as np

from src.prediction.risk_analyzer import RiskAnalyzer
from src.types import LaneInfo, SceneContext, TrackedObject


def make_track(
    track_id: int,
    cls: str,
    bbox: tuple[float, float, float, float],
    velocity: tuple[float, float] = (0.0, 0.0),
    age: int = 10,
    distance_m: float | None = 20.0,
    history: deque[tuple[float, float]] | None = None,
) -> TrackedObject:
    if history is None:
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        history = deque([(cx - velocity[0] * i, cy - velocity[1] * i) for i in range(4, -1, -1)], maxlen=30)
    return TrackedObject(track_id, bbox, cls, 0.9, velocity, history, age, distance_m)


def make_context(tracks: list[TrackedObject], road_mask: np.ndarray | None = None, timestamp: float = 0.0) -> SceneContext:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    polygon = np.array([(95, 239), (145, 110), (175, 110), (225, 239)], dtype=np.int32)
    return SceneContext(
        frame_idx=int(timestamp * 30),
        timestamp=timestamp,
        image=image,
        enhanced=image,
        detections=[],
        tracks=tracks,
        road_mask=road_mask,
        lanes=LaneInfo(None, None, polygon, None),
        depth_map=None,
        signs=[],
        signals=[],
    )


def test_sidewalk_person_is_excluded() -> None:
    mask = np.ones((240, 320), dtype=np.uint8)
    mask[:, :] = 1
    mask[180:240, 40:120] = 2
    track = make_track(1, "person", (60, 150, 90, 220), distance_m=5.0)

    alerts = RiskAnalyzer().analyze(make_context([track], mask))

    assert not alerts


def test_person_in_ego_lane_warns() -> None:
    """自車レーンに連続滞在した歩行者は警告対象。横切りだけでは警告しない。"""
    analyzer = RiskAnalyzer()
    track = make_track(1, "person", (145, 145, 175, 220), distance_m=5.0)
    # 滞在判定: 連続 5 フレーム以上で発火するので、複数回呼ぶ
    alerts: list = []
    for i in range(10):
        alerts = analyzer.analyze(make_context([track], timestamp=i / 30))

    assert any(alert.kind == "person_collision" for alert in alerts)


def test_person_just_crossing_does_not_warn() -> None:
    """自車レーンを 1-2 フレームだけ通過する歩行者は警告対象外。"""
    analyzer = RiskAnalyzer()
    # 通過する歩行者: 1 フレーム目はレーン内、その後外に出る
    inside = make_track(10, "person", (145, 145, 175, 220), distance_m=5.0)
    outside = make_track(10, "person", (30, 145, 60, 220), distance_m=5.0)

    a1 = analyzer.analyze(make_context([inside], timestamp=0.0))
    a2 = analyzer.analyze(make_context([outside], timestamp=1 / 30))
    a3 = analyzer.analyze(make_context([outside], timestamp=2 / 30))

    # 1-2フレームだけの滞在では警告しない
    for alerts in (a1, a2, a3):
        assert not any(alert.kind == "person_collision" for alert in alerts)


def test_cut_in_vehicle_warns_but_straight_oncoming_does_not() -> None:
    analyzer = RiskAnalyzer()
    cut_in_history = deque([(245, 130), (225, 150), (205, 170), (185, 190), (165, 210)], maxlen=30)
    cut_in = make_track(2, "car", (230, 150, 285, 210), velocity=(-8, 8), history=cut_in_history)
    straight = make_track(3, "car", (30, 130, 80, 200), velocity=(0, 8))

    alerts = analyzer.analyze(make_context([cut_in, straight]))

    assert any(alert.kind == "cut_in" and alert.target_id == 2 for alert in alerts)
    assert not any(alert.kind == "cut_in" and alert.target_id == 3 for alert in alerts)


def test_following_distance_warns() -> None:
    """前車が連続滞在していれば車間距離警告が出る。"""
    analyzer = RiskAnalyzer()
    track = make_track(4, "car", (140, 145, 190, 220), distance_m=6.5)
    alerts: list = []
    for i in range(10):
        alerts = analyzer.analyze(make_context([track], timestamp=i / 30))

    assert any(alert.kind == "following_distance" for alert in alerts)


def test_front_start_warns_after_stopped_history() -> None:
    """前車が長時間停止 → 急発進 で警告（履歴 8 フレーム以上必要）。"""
    analyzer = RiskAnalyzer()
    stopped = make_track(5, "car", (140, 145, 190, 220), velocity=(0, 0))
    # 8 フレーム以上停止
    for idx in range(8):
        analyzer.analyze(make_context([stopped], timestamp=idx / 30))
    # 急発進 (>3.0)
    moving = make_track(5, "car", (140, 140, 190, 215), velocity=(0, -4))

    alerts = analyzer.analyze(make_context([moving], timestamp=9 / 30))

    assert any(alert.kind == "front_start" for alert in alerts)
