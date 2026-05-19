from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from src.types import TrackedObject


class BBoxFlowInterpolator:
    """検出スキップフレームで Lucas-Kanade を使い BB を平行移動で追従する。

    各 BB 内に均等格子サンプル点を撒き、前フレームの gray と現フレームの gray で
    LK を計算。中央値の (dx, dy) で BB を平行移動する。回転・スケール変化は無視
    （短時間補間用なので十分）。
    """

    LK_PARAMS = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def __init__(self, samples_per_bbox: int = 9):
        self.samples_per_bbox = samples_per_bbox
        self._prev_gray: np.ndarray | None = None

    def remember(self, frame: np.ndarray) -> None:
        self._prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def interpolate(self, tracks: list[TrackedObject], frame: np.ndarray) -> list[TrackedObject]:
        if not tracks or self._prev_gray is None:
            self.remember(frame)
            return tracks
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = cur_gray.shape
        # 全 BB の格子点を 1 つの配列にまとめて 1 回の LK で処理
        bbox_ranges: list[tuple[int, int]] = []
        all_pts: list[np.ndarray] = []
        for t in tracks:
            pts = self._sample_points(t.bbox, w, h)
            start = sum(p.shape[0] for p in all_pts)
            bbox_ranges.append((start, start + pts.shape[0]))
            all_pts.append(pts)
        if not all_pts:
            self._prev_gray = cur_gray
            return tracks
        pts_arr = np.concatenate(all_pts, axis=0).reshape(-1, 1, 2).astype(np.float32)
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, cur_gray, pts_arr, None, **self.LK_PARAMS)
        if nxt is None:
            self._prev_gray = cur_gray
            return tracks
        delta = (nxt - pts_arr).reshape(-1, 2)
        ok = status.reshape(-1).astype(bool)
        out: list[TrackedObject] = []
        for t, (s, e) in zip(tracks, bbox_ranges):
            mask = ok[s:e]
            if mask.sum() < 2:
                out.append(t)
                continue
            dx = float(np.median(delta[s:e, 0][mask]))
            dy = float(np.median(delta[s:e, 1][mask]))
            x1, y1, x2, y2 = t.bbox
            new_bbox = (
                float(np.clip(x1 + dx, 0, w - 1)),
                float(np.clip(y1 + dy, 0, h - 1)),
                float(np.clip(x2 + dx, 0, w - 1)),
                float(np.clip(y2 + dy, 0, h - 1)),
            )
            out.append(replace(t, bbox=new_bbox))
        self._prev_gray = cur_gray
        return out

    def _sample_points(self, bbox: tuple[float, float, float, float], w: int, h: int) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        n = int(np.sqrt(self.samples_per_bbox))
        xs = np.linspace(x1 + (x2 - x1) * 0.15, x2 - (x2 - x1) * 0.15, n)
        ys = np.linspace(y1 + (y2 - y1) * 0.15, y2 - (y2 - y1) * 0.15, n)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
        return pts.astype(np.float32)
