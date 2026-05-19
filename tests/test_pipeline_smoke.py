import numpy as np

from src.pipeline import Pipeline


def _no_model_cfg() -> dict:
    return {
        "detector": {"enabled": False, "device": "cpu"},
        "segmenter": {"enabled": False},
        "depth": {"model": "fallback"},
        "lane": {},
        "risk": {},
        "ui": {
            "enable_enhancement": False,
            "enable_detection": False,
            "enable_lanes": True,
            "enable_signs": False,
            "enable_risk": True,
            "show_debug_mask": False,
        },
    }


def test_pipeline_smoke_without_models() -> None:
    cfg = _no_model_cfg()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    display, meta = Pipeline(cfg).process(frame, 0, 30.0)
    assert display.shape == frame.shape
    assert meta["frame_idx"] == 0


def test_pipeline_tracks_clear_when_detection_empty() -> None:
    """検出が空になったフレームでは tracks が空になり、古い枠が残らないこと。"""
    cfg = _no_model_cfg()
    p = Pipeline(cfg)
    # 検出は無効なので tracks は常に空
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    _, meta1 = p.process(frame, 0, 30.0)
    _, meta2 = p.process(frame, 1, 30.0)
    assert meta1["tracks"] == []
    assert meta2["tracks"] == []
    # _last_tracks も空であること
    assert p._last_tracks == []
