from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.types import Alert, SceneContext, TrackedObject


CLASS_COLOR = {
    "person": (60, 220, 60),       # 緑
    "bicycle": (200, 100, 255),    # ピンク（自転車を区別しやすく）
    "motorcycle": (0, 200, 255),   # シアン
    "car": (255, 150, 40),         # 橙
    "truck": (255, 150, 40),
    "bus": (255, 150, 40),
    "candidate": (180, 180, 180),
}
ALERT_COLOR = {1: (255, 255, 80), 2: (0, 220, 255), 3: (0, 0, 255)}

# 描画パラメータの基準解像度。1280px で従来同等の見え方。
# Pipeline は元解像度フレーム (display_frame) に描画するため、ここの値は実フレーム幅基準。
REFERENCE_WIDTH = 1280


class Renderer:
    def __init__(self) -> None:
        self._s = 1.0  # フレーム幅基準のスケール係数（render 毎に再計算）
        self.overlay_scale = 1.0  # ユーザー指定の太さ倍率 (0.5=細い, 1=普通, 1.5=太い, 2=極太)

    def render(self, ctx: SceneContext, alerts: list[Alert], meta: dict) -> np.ndarray:
        image = ctx.enhanced.copy()
        self._update_scale(image)
        if meta.get("show_debug_mask") and ctx.road_mask is not None:
            image = self._draw_mask(image, ctx.road_mask)
        self._draw_lanes(image, ctx)
        self._draw_reference_zone(image, meta)
        self._draw_roi_rect(image, meta)
        self._draw_tracks(image, ctx.tracks, alerts, meta.get("track_labels", {}))
        if ctx.signals:
            self._draw_detections(image, ctx.signals)
        self._draw_alert_panel(image, alerts)
        self._draw_status(image, ctx, meta)
        return image

    def render_lightweight(self, frame: np.ndarray, alerts: list[Alert], meta: dict) -> np.ndarray:
        image = frame.copy()
        self._update_scale(image)
        self._draw_reference_zone(image, meta)
        self._draw_alert_panel(image, alerts)
        self._draw_simple_status(image, meta)
        return image

    # ---- スケール基盤 ----

    def _update_scale(self, image: np.ndarray) -> None:
        # フレーム幅に応じたベース倍率 × ユーザー指定の大きさ倍率
        # クランプは最小限にしてユーザー指定 (0.5x / 0.75x 等) が確実に反映されるようにする
        base = image.shape[1] / float(REFERENCE_WIDTH)
        self._s = base * max(0.2, float(self.overlay_scale))

    def _t(self, base: int) -> int:
        """太さ（線/枠）。物理 1px が下限。"""
        return max(1, int(round(base * self._s)))

    def _f(self, base: float) -> float:
        """フォント scale。cv2 が描画できる最小 0.15 まで許容。"""
        return max(0.15, base * self._s)

    def _p(self, base: int) -> int:
        """ピクセル数（パディング・半径・オフセット等）。"""
        return max(1, int(round(base * self._s)))

    # ---- 各描画 ----

    @staticmethod
    def _draw_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        overlay = image.copy()
        overlay[mask == 1] = (40, 120, 40)
        overlay[mask == 2] = (120, 80, 40)
        return cv2.addWeighted(overlay, 0.25, image, 0.75, 0)

    def _draw_lanes(self, image: np.ndarray, ctx: SceneContext) -> None:
        lanes = ctx.lanes
        if lanes.ego_lane_polygon is not None:
            overlay = image.copy()
            cv2.fillPoly(overlay, [lanes.ego_lane_polygon.astype(np.int32)], (0, 0, 180))
            cv2.addWeighted(overlay, 0.15, image, 0.85, 0, dst=image)
            cv2.polylines(image, [lanes.ego_lane_polygon.astype(np.int32)], True, (0, 80, 255), self._t(2))
        for lane in (lanes.left_lane, lanes.right_lane):
            if lane is not None:
                cv2.polylines(image, [lane.astype(np.int32)], False, (0, 255, 80), self._t(3))

    def _draw_reference_zone(self, image: np.ndarray, meta: dict) -> None:
        center_x_ratio = float(meta.get("center_x_ratio", 0.5))
        x = int(image.shape[1] * np.clip(center_x_ratio, 0.25, 0.75))
        top_y = int(image.shape[0] * np.clip(float(meta.get("zone_top_y_ratio", 0.45)), 0.15, 0.85))
        top_center = x + int(image.shape[1] * np.clip(float(meta.get("zone_top_offset_ratio", 0.0)), -0.25, 0.25))
        bottom_half = int(image.shape[1] * np.clip(float(meta.get("zone_bottom_width_ratio", 0.40)), 0.10, 0.80) / 2)
        top_half = int(image.shape[1] * np.clip(float(meta.get("zone_top_width_ratio", 0.10)), 0.02, 0.50) / 2)
        polygon = np.array(
            [
                (x - bottom_half, image.shape[0] - 1),
                (top_center - top_half, top_y),
                (top_center + top_half, top_y),
                (x + bottom_half, image.shape[0] - 1),
            ],
            dtype=np.int32,
        )
        overlay = image.copy()
        cv2.fillPoly(overlay, [polygon], (0, 0, 180))
        cv2.addWeighted(overlay, 0.12, image, 0.88, 0, dst=image)
        cv2.polylines(image, [polygon], True, (0, 80, 255), self._t(2))

    def _draw_roi_rect(self, image: np.ndarray, meta: dict) -> None:
        """矩形 ROI をうっすら可視化（半透明の薄黄色塗り + 細い枠 + 小ラベル）。"""
        box = meta.get("roi_rect_box")
        if not box:
            return
        x1, y1, x2, y2 = box
        # 中の薄い塗りつぶし (alpha 0.10 程度)
        overlay = image.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), -1)
        cv2.addWeighted(overlay, 0.10, image, 0.90, 0, dst=image)
        # 細めの外枠 (1px、薄黄)
        cv2.rectangle(image, (x1, y1), (x2, y2), (80, 220, 220), self._t(1))
        # 4 隅にコーナーマーカー (位置/サイズが視認しやすくなる)
        corner = self._p(12)
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            sx = -1 if cx == x2 else 1
            sy = -1 if cy == y2 else 1
            cv2.line(image, (cx, cy), (cx + sx * corner, cy), (255, 255, 0), self._t(2))
            cv2.line(image, (cx, cy), (cx, cy + sy * corner), (255, 255, 0), self._t(2))
        # 小さなラベル (サイズと位置を表示)
        w, h = x2 - x1, y2 - y1
        label = f"ROI {w}x{h}px @ ({x1},{y1})"
        cv2.putText(image, label, (x1 + self._p(4), max(y1 - self._p(6), self._p(14))),
                    cv2.FONT_HERSHEY_SIMPLEX, self._f(0.45), (200, 230, 230), self._t(1), cv2.LINE_AA)

    def _draw_tracks(self, image: np.ndarray, tracks: list[TrackedObject], alerts: list[Alert],
                     track_labels: dict | None = None) -> None:
        alert_by_id = {alert.target_id: alert for alert in alerts if alert.target_id is not None}
        blink = int(time.time() * 5) % 2 == 0
        labels = track_labels or {}
        for track in sorted(tracks, key=Renderer._track_draw_priority):
            x1, y1, x2, y2 = map(int, track.bbox)
            alert = alert_by_id.get(track.track_id)
            color = ALERT_COLOR.get(alert.level, (0, 0, 255)) if alert and blink else CLASS_COLOR.get(track.cls, (220, 220, 220))
            box_thickness = self._t(4) if alert else self._t(2)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, box_thickness)
            label = f"{track.cls} {track.conf:.2f} ID:{track.track_id}"
            if track.distance_m is not None:
                label += f" {track.distance_m:.1f}m"
            self._draw_label(image, label, (x1, max(self._p(20), y1 - self._p(8))), color)
            info = labels.get(track.track_id)
            if info and track.cls in {"car", "truck", "bus", "motorcycle"}:
                facing = info.get("facing", "unknown")
                heading = info.get("heading", "unknown")
                facing_color = {
                    "front": (60, 60, 255), "rear": (80, 220, 80),
                    "side": (200, 200, 60), "unknown": (180, 180, 180),
                }.get(facing, (180, 180, 180))
                self._draw_label(image, f"{facing}/{heading}",
                                 (x1, min(image.shape[0] - self._p(4), y2 + self._p(18))),
                                 facing_color)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self._draw_history(image, track, color)
            self._draw_motion_vector(image, (cx, cy), track.velocity)

    @staticmethod
    def _track_draw_priority(track: TrackedObject) -> tuple[int, int]:
        vehicle_priority = 1 if track.cls in {"car", "truck", "bus", "motorcycle"} else 0
        return vehicle_priority, track.track_id

    def _draw_label(self, image: np.ndarray, label: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = origin
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = self._f(0.58)
        thickness = self._t(2)
        pad_x = self._p(4)
        pad_y = self._p(6)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
        y = max(text_h + pad_y + 2, y)
        cv2.rectangle(image, (x, y - text_h - baseline - pad_y), (x + text_w + 2 * pad_x, y + baseline + pad_x), (15, 15, 15), -1)
        cv2.rectangle(image, (x, y - text_h - baseline - pad_y), (x + text_w + 2 * pad_x, y + baseline + pad_x), color, 1)
        cv2.putText(image, label, (x + pad_x, y), font, scale, color, thickness, cv2.LINE_AA)

    def _draw_history(self, image: np.ndarray, track: TrackedObject, color: tuple[int, int, int]) -> None:
        points = np.array(list(track.history), dtype=np.int32)
        if len(points) < 2:
            return
        cv2.polylines(image, [points], False, color, self._t(2))
        for point in points[-6:]:
            cv2.circle(image, tuple(point), self._p(3), color, -1)

    def _draw_motion_vector(self, image: np.ndarray, center: tuple[int, int], velocity: tuple[float, float]) -> None:
        vx, vy = velocity
        speed = float(np.hypot(vx, vy))
        if speed < 0.25:
            cv2.circle(image, center, self._p(5), (0, 255, 255), self._t(2))
            cv2.putText(image, "v 0.0", (center[0] + self._p(8), center[1] + self._p(18)),
                        cv2.FONT_HERSHEY_SIMPLEX, self._f(0.48), (0, 255, 255), self._t(2), cv2.LINE_AA)
            return
        unit = np.array([vx, vy], dtype=np.float32) / speed
        length = int(np.clip(speed * 12, 28, 95) * self._s)
        end = (int(center[0] + unit[0] * length), int(center[1] + unit[1] * length))
        cv2.arrowedLine(image, center, end, (0, 255, 255), self._t(3), tipLength=0.28)
        cv2.putText(
            image,
            f"v {speed:.1f}px/f",
            (end[0] + self._p(6), end[1] + self._p(6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            self._f(0.5),
            (0, 255, 255),
            self._t(2),
            cv2.LINE_AA,
        )

    def _draw_detections(self, image: np.ndarray, detections) -> None:
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            color = (80, 80, 255) if "red" in det.cls else (80, 255, 80)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, self._t(2))
            cv2.putText(image, det.cls, (x1, max(self._p(20), y1 - self._p(4))),
                        cv2.FONT_HERSHEY_SIMPLEX, self._f(0.48), color, self._t(1), cv2.LINE_AA)

    def _draw_alert_panel(self, image: np.ndarray, alerts: list[Alert]) -> None:
        if not alerts:
            return
        text_size = max(12, int(round(22 * self._s)))
        row_h = max(20, int(round(42 * self._s)))
        panel_w = max(160, int(round(430 * self._s)))
        x0 = max(self._p(10), image.shape[1] - panel_w)
        y0 = self._p(20)
        panel_h = row_h * len(alerts) + self._p(16)
        cv2.rectangle(image, (x0, y0), (image.shape[1] - self._p(16), y0 + panel_h), (20, 20, 20), -1)
        cv2.rectangle(image, (x0, y0), (image.shape[1] - self._p(16), y0 + panel_h), (80, 80, 80), 1)
        for idx, alert in enumerate(alerts):
            y = y0 + self._p(34) + idx * row_h
            color = ALERT_COLOR.get(alert.level, (255, 255, 255))
            cv2.circle(image, (x0 + self._p(22), y - self._p(7)), self._p(7), color, -1)
            self._draw_unicode_text(image, alert.message, (x0 + self._p(42), y - int(text_size * 1.1)),
                                    (245, 245, 245), text_size)

    @staticmethod
    def _draw_unicode_text(image: np.ndarray, text: str, xy: tuple[int, int], color: tuple[int, int, int], size: int) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_image)
        bgr = color
        draw.text(xy, text, font=_alert_font(size), fill=(bgr[2], bgr[1], bgr[0]))
        image[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)

    def _draw_status(self, image: np.ndarray, ctx: SceneContext, meta: dict) -> None:
        status = (
            f"FPS {meta.get('fps', 0):.1f} | Frame {ctx.frame_idx} | "
            f"Tracks {len(ctx.tracks)} | YOLO {meta.get('device', '-')} | "
            f"{meta.get('process_ms', 0):.0f}ms"
        )
        bar_h = max(22, int(round(34 * self._s)))
        y = image.shape[0] - self._p(12)
        cv2.rectangle(image, (0, image.shape[0] - bar_h), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
        cv2.putText(image, status, (self._p(14), y), cv2.FONT_HERSHEY_SIMPLEX, self._f(0.58),
                    (240, 240, 240), self._t(1), cv2.LINE_AA)

    def _draw_simple_status(self, image: np.ndarray, meta: dict) -> None:
        skipped = " | skip" if meta.get("analysis_skipped") else ""
        status = f"FPS {meta.get('fps', 0):.1f} | Frame {meta.get('frame_idx', 0)}{skipped}"
        bar_h = max(22, int(round(34 * self._s)))
        y = image.shape[0] - self._p(12)
        cv2.rectangle(image, (0, image.shape[0] - bar_h), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
        cv2.putText(image, status, (self._p(14), y), cv2.FONT_HERSHEY_SIMPLEX, self._f(0.58),
                    (240, 240, 240), self._t(1), cv2.LINE_AA)


@lru_cache(maxsize=16)
def _alert_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()
