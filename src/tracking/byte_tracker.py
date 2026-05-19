from __future__ import annotations

from collections import deque

import numpy as np
from loguru import logger

from src.detection.external_detector import ExternalDetectorBase, make_external_detector
from src.detection.yolo_detector import COCO_NAME, YoloDetector
from src.detection.yolo_detector import _configure_ultralytics_dir
from src.detection.fallback_detector import FallbackVehicleDetector
from src.types import Detection, TrackedObject
from src.utils.config import resolve_device


class YoloTracker:
    # クラス別の最小 conf。検出後フィルタで適用する
    DEFAULT_CONF_PER_CLASS = {
        "person": 0.18,
        "bicycle": 0.15,     # 自転車は遠方でも検出するため最も低く
        "motorcycle": 0.25,
        "car": 0.30,
        "bus": 0.30,
        "truck": 0.30,
    }

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        device: str = "auto",
        conf: float = 0.18,
        iou: float = 0.5,
        imgsz: int = 640,
        max_det: int = 100,
        classes: list[int] | None = None,
        enabled: bool = True,
        fallback_enabled: bool = True,
        conf_per_class: dict | None = None,
    ):
        self.weights = weights
        self.device = resolve_device(device)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.classes = classes or list(COCO_NAME)
        self.enabled = enabled
        self.detector = YoloDetector(weights, device, conf, iou, imgsz, max_det, classes, enabled)
        self.fallback_enabled = fallback_enabled
        self.fallback_detector = FallbackVehicleDetector()
        self.conf_per_class = conf_per_class or dict(self.DEFAULT_CONF_PER_CLASS)
        self._model = None
        self._failed = False
        self._history: dict[int, deque[tuple[float, float]]] = {}
        self._age: dict[int, int] = {}
        self._next_id = 1
        # 外部 detector (YOLOX/NanoDet/EfficientDet): 拡張子が .onnx/.tflite の時のみ
        self._external: ExternalDetectorBase | None = make_external_detector(weights)

    def track(self, frame: np.ndarray) -> list[TrackedObject]:
        if not self.enabled:
            return []
        # 外部モデル (YOLOX / NanoDet / EfficientDet) は detect → 単純トラッキング
        if self._external is not None:
            detections = self._external.detect(frame)
            detections = self._apply_class_conf(detections)
            return self._simple_match(detections)
        if not self._failed:
            return self._track_with_yolo(frame)
        # YOLO がロード/推論失敗時のみ、軽量フォールバックでUIに何か出す
        if self.fallback_enabled:
            detections = self.fallback_detector.detect(frame)
            return self._simple_match(detections)
        return []

    def _apply_class_conf(self, detections: list[Detection]) -> list[Detection]:
        """conf_per_class でクラス別に再フィルタ。"""
        out = []
        for d in detections:
            if d.conf >= self.conf_per_class.get(d.cls, self.conf):
                out.append(d)
        return out

    def _track_with_yolo(self, frame: np.ndarray) -> list[TrackedObject]:
        model = self._load_model()
        if model is None:
            return []
        try:
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                device=self.device,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                max_det=self.max_det,
                classes=self.classes,
                verbose=False,
            )[0]
        except Exception as exc:
            if self.device != "cpu":
                logger.warning("ByteTrack failed on {}; retrying on cpu: {}", self.device, exc)
                self.device = "cpu"
                return self._track_with_yolo(frame)
            logger.warning("ByteTrack disabled after failure: {}", exc)
            self._failed = True
            return []
        if result.boxes.id is None:
            return []
        out: list[TrackedObject] = []
        seen: set[int] = set()
        for box in result.boxes:
            track_id = int(box.id[0])
            cls_id = int(box.cls[0])
            cls_name = result.names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            # クラス別の conf 閾値で再フィルタ
            min_conf = self.conf_per_class.get(cls_name, self.conf)
            if conf < min_conf:
                continue
            seen.add(track_id)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            hist = self._append_history(track_id, x1, y1, x2, y2)
            out.append(
                TrackedObject(
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                    cls=cls_name,
                    conf=conf,
                    velocity=self._velocity(hist),
                    history=hist,
                    age=self._age[track_id],
                    distance_m=None,
                )
            )
        self._forget_missing(seen)
        return out

    def _simple_match(self, detections: list[Detection]) -> list[TrackedObject]:
        out: list[TrackedObject] = []
        seen: set[int] = set()
        previous = {track_id: hist[-1] for track_id, hist in self._history.items() if hist}
        for det in detections:
            cx, cy = _center(det.bbox)
            track_id = self._nearest_track((cx, cy), previous, seen)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
            seen.add(track_id)
            x1, y1, x2, y2 = det.bbox
            hist = self._append_history(track_id, x1, y1, x2, y2)
            out.append(TrackedObject(track_id, det.bbox, det.cls, det.conf, self._velocity(hist), hist, self._age[track_id], None))
        self._forget_missing(seen)
        return out

    def _nearest_track(
        self,
        point: tuple[float, float],
        previous: dict[int, tuple[float, float]],
        seen: set[int],
        max_distance: float = 80.0,
    ) -> int | None:
        best_id = None
        best_distance = max_distance
        for track_id, prev in previous.items():
            if track_id in seen:
                continue
            distance = float(np.linalg.norm(np.array(point) - np.array(prev)))
            if distance < best_distance:
                best_id = track_id
                best_distance = distance
        return best_id

    def _append_history(self, track_id: int, x1: float, y1: float, x2: float, y2: float) -> deque[tuple[float, float]]:
        hist = self._history.setdefault(track_id, deque(maxlen=30))
        hist.append(((x1 + x2) / 2, (y1 + y2) / 2))
        self._age[track_id] = self._age.get(track_id, 0) + 1
        return hist

    def _forget_missing(self, seen: set[int]) -> None:
        for track_id in list(self._history):
            if track_id not in seen:
                self._age[track_id] = max(0, self._age.get(track_id, 0) - 1)
                if self._age[track_id] == 0:
                    self._history.pop(track_id, None)
                    self._age.pop(track_id, None)

    @staticmethod
    def _velocity(hist: deque[tuple[float, float]]) -> tuple[float, float]:
        if len(hist) < 2:
            return (0.0, 0.0)
        pts = np.array(list(hist)[-5:], dtype=np.float32)
        t = np.arange(len(pts), dtype=np.float32)
        vx = float(np.polyfit(t, pts[:, 0], 1)[0])
        vy = float(np.polyfit(t, pts[:, 1], 1)[0])
        return vx, vy

    def set_weights(self, weights: str) -> None:
        """重みファイル差し替え。次の track 呼び出しで再ロードされる。"""
        if weights == self.weights:
            return
        self.weights = weights
        self.detector.weights = weights
        self._model = None
        self.detector._model = None
        self._failed = False
        self.detector._failed = False
        self._history.clear()
        self._age.clear()
        # 外部 detector も差し替え（YOLO11 系に戻したら None になる）
        self._external = make_external_detector(weights)

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            _configure_ultralytics_dir()
            from ultralytics import YOLO

            self._model = YOLO(self.weights)
        except Exception as exc:
            logger.warning("YOLO tracker model could not be loaded: {}", exc)
            self._failed = True
            return None
        return self._model


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2
