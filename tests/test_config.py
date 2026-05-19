from src.utils.config import load_config


def test_config_extends_default() -> None:
    cfg = load_config("config/realtime_cpu.yaml")
    assert cfg["detector"]["weights"] == "models/yolo11n.pt"
    assert cfg["detector"]["imgsz"] == 480
    assert cfg["detector"]["max_det"] == 120
    assert cfg["detector"]["conf_per_class"]["person"] == 0.18
    assert cfg["detector"]["conf_per_class"]["car"] == 0.32
    assert cfg["detector"]["every_n_frames"] == 1
    assert cfg["detector"]["device"] == "auto"
    assert cfg["segmenter"]["enabled"] is True
    assert cfg["segmenter"]["every_n_frames"] == 18
    assert cfg["ui"]["enable_detection"] is True
    assert cfg["ui"]["enable_lanes"] is True
    assert cfg["ui"]["enable_risk"] is True
    assert cfg["ui"]["show_debug_mask"] is True
    assert cfg["ui"]["enable_enhancement"] is False
    assert cfg["ui"]["enable_signs"] is False
    assert cfg["ui"]["max_process_width"] == 960
    assert cfg["ui"]["display_every_n_frames"] == 1


def test_turbo_config_extends_realtime_cpu() -> None:
    cfg = load_config("config/turbo_cpu.yaml")
    assert cfg["detector"]["weights"] == "models/yolo11n.pt"
    assert cfg["detector"]["imgsz"] == 320
    assert cfg["detector"]["max_det"] == 30
    assert cfg["ui"]["max_process_width"] == 540
    assert cfg["ui"]["enable_signs"] is False


def test_view_only_config_disables_analysis_modules() -> None:
    cfg = load_config("config/view_only.yaml")
    assert cfg["ui"]["enable_detection"] is False
    assert cfg["ui"]["enable_lanes"] is False
    assert cfg["ui"]["enable_signs"] is False
    assert cfg["ui"]["enable_risk"] is False
