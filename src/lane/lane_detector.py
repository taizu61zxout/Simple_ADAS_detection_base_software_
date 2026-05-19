from __future__ import annotations

from collections import deque

import numpy as np

from src.lane.classical import ClassicalLaneDetector
from src.types import Alert, LaneInfo


class LaneDetector:
    """ClassicalLaneDetector に時間平滑化と confidence を加えた高水準API。

    生活道路など白線が薄い・無い場合でも、過去 N フレームの平均で安定化する。
    全フレームで信頼できない場合はフォールバック台形を使う（既存挙動）。
    """

    def __init__(
        self,
        ldw_threshold_px: int = 25,
        ldw_release_px: int = 45,
        center_x_ratio: float = 0.5,
        zone_top_y_ratio: float = 0.45,
        zone_bottom_width_ratio: float = 0.40,
        zone_top_width_ratio: float = 0.10,
        zone_top_offset_ratio: float = 0.0,
        dashed_support: bool = True,
        hough_threshold: int = 20,
        min_line_length: int = 14,
        max_line_gap: int = 220,
        smoothing_window: int = 15,
        min_confidence: float = 0.3,
    ):
        self.center_x_ratio = center_x_ratio
        self.classical = ClassicalLaneDetector(
            center_x_ratio=center_x_ratio,
            zone_top_y_ratio=zone_top_y_ratio,
            zone_bottom_width_ratio=zone_bottom_width_ratio,
            zone_top_width_ratio=zone_top_width_ratio,
            zone_top_offset_ratio=zone_top_offset_ratio,
            dashed_support=dashed_support,
            hough_threshold=hough_threshold,
            min_line_length=min_line_length,
            max_line_gap=max_line_gap,
        )
        self.ldw_threshold_px = ldw_threshold_px
        self.ldw_release_px = ldw_release_px
        self._ldw_active = False
        # LDW 連続フレームカウンタ（瞬間ノイズ除去）
        self._ldw_warn_streak: int = 0
        self._ldw_critical_streak: int = 0
        # レーン位置履歴（左右の上下点座標を保存して平滑化）
        self._left_hist: deque[np.ndarray] = deque(maxlen=smoothing_window)
        self._right_hist: deque[np.ndarray] = deque(maxlen=smoothing_window)
        self._confidence_hist: deque[float] = deque(maxlen=smoothing_window)
        self.min_confidence = min_confidence
        self._last_confidence: float = 0.0

    def detect(self, frame: np.ndarray, road_mask: np.ndarray | None = None, **_kwargs) -> LaneInfo:
        """車線を検出して LaneInfo を返す。

        まず古典手法（白/黄線、Hough）で実線・点線を試す。
        両側とも検出できず履歴も足りない場合、路面マスクの左右輪郭から
        仮レーンを構築するフォールバックを試みる（白線なし道路向け）。
        """
        info, confidence = self.classical.detect(frame)
        self._last_confidence = confidence

        # 白線なし道フォールバック: classical で両側とも検出できず履歴も少ない時のみ
        if (info.left_lane is None and info.right_lane is None
                and len(self._left_hist) < 3 and road_mask is not None):
            road_info = _road_mask_to_lane(road_mask, frame.shape[1], frame.shape[0])
            if road_info is not None:
                info = road_info
                confidence = 0.20   # 古典より低めの信頼度
                self._last_confidence = confidence

        # 信頼できる検出のみ履歴に積む
        # 左右レーンの交差ガード: 上下どちらでも左の x が右の x を超えていたら無効化
        if confidence >= self.min_confidence and info.left_lane is not None and info.right_lane is not None:
            ll, rl = info.left_lane, info.right_lane
            crossed = (ll[0][0] >= rl[0][0]) or (ll[1][0] >= rl[1][0])
            if not crossed:
                self._left_hist.append(ll.astype(np.float32))
                self._right_hist.append(rl.astype(np.float32))
                self._confidence_hist.append(confidence)
            else:
                # 交差した検出は信頼性ゼロ扱い、今回 confidence も下げる
                self._last_confidence = max(0.0, confidence - 0.5)
                confidence = self._last_confidence

        # 平滑化結果がまだ無ければ、今回の生検出 or フォールバック
        if not self._left_hist or not self._right_hist:
            return info

        # 平滑化（重み付き平均: 信頼度で重み付け）
        left_smoothed = self._weighted_average(self._left_hist, list(self._confidence_hist))
        right_smoothed = self._weighted_average(self._right_hist, list(self._confidence_hist))
        # 台形ゾーンの中心 (center_x_ratio) を自動調整: 自車レーン底辺中点を採用
        if self._last_confidence >= self.min_confidence:
            lane_center_x = (left_smoothed[1][0] + right_smoothed[1][0]) / 2
            frame_width = frame.shape[1]
            auto_center = float(lane_center_x / max(frame_width, 1))
            # 既存値と急変しないよう緩やか追従
            self.center_x_ratio = 0.7 * self.center_x_ratio + 0.3 * float(np.clip(auto_center, 0.3, 0.7))
        polygon = np.array(
            [left_smoothed[-1], left_smoothed[0], right_smoothed[0], right_smoothed[-1]],
            dtype=np.int32,
        )
        from src.utils.geometry import line_intersection
        vp = line_intersection(
            tuple(left_smoothed[0]), tuple(left_smoothed[-1]),
            tuple(right_smoothed[0]), tuple(right_smoothed[-1]),
        )
        return LaneInfo(
            left_lane=left_smoothed.astype(np.int32),
            right_lane=right_smoothed.astype(np.int32),
            ego_lane_polygon=polygon,
            vanishing_point=vp,
        )

    @staticmethod
    def _weighted_average(hist: deque[np.ndarray], weights: list[float]) -> np.ndarray:
        stack = np.stack(list(hist))   # (N, 2, 2)
        w = np.array(weights, dtype=np.float32).reshape(-1, 1, 1)
        return (stack * w).sum(axis=0) / max(w.sum(), 1e-6)

    @property
    def last_confidence(self) -> float:
        return self._last_confidence

    def analyze_ldw(self, lanes: LaneInfo, frame_width: int) -> Alert | None:
        """車線逸脱を「自車レーン中心からの偏差率」で判定する。

        - 自車位置 = 画像中央 (frame_width / 2)
        - 自車レーン中心 = 左右レーン底辺 x の中点
        - 偏差率 = |自車x - レーン中心x| / 車線半幅
          - < 0.6  → 正常
          - 0.6-0.9 → warn (車線寄り)
          - ≥ 0.9   → critical (車線外れた)
        - 連続 3 フレーム以上同じ判定が続いた時のみ発火（瞬間ノイズ除去）
        """
        # 検出信頼度が低い時は LDW を出さない（誤発火防止）
        if self._last_confidence < self.min_confidence:
            self._ldw_active = False
            self._ldw_warn_streak = 0
            self._ldw_critical_streak = 0
            return None
        if lanes.ego_lane_polygon is None or len(lanes.ego_lane_polygon) < 4:
            return None

        # ego_lane_polygon の構成: [左下, 左上, 右上, 右下]
        left_bottom_x = float(lanes.ego_lane_polygon[0][0])
        right_bottom_x = float(lanes.ego_lane_polygon[3][0])
        lane_center_x = (left_bottom_x + right_bottom_x) / 2
        lane_half_width = (right_bottom_x - left_bottom_x) / 2
        if lane_half_width < 8:   # 車線幅が小さすぎる → 信頼できない
            self._ldw_active = False
            return None

        ego_x = frame_width / 2
        offset = ego_x - lane_center_x
        ratio = abs(offset) / lane_half_width
        direction = "右" if offset > 0 else "左"

        # 連続フレームカウンタを更新
        if ratio >= 0.9:
            self._ldw_critical_streak += 1
            self._ldw_warn_streak = 0
        elif ratio >= 0.6:
            self._ldw_warn_streak += 1
            self._ldw_critical_streak = 0
        else:
            self._ldw_warn_streak = 0
            self._ldw_critical_streak = 0
            self._ldw_active = False
            return None

        # 連続 3 フレーム以上で発火
        if self._ldw_critical_streak >= 3:
            self._ldw_active = True
            return Alert("ldw", 3, None,
                          f"⚠ 車線逸脱 ({direction}方向 {int(ratio*100)}%)",
                          None)
        if self._ldw_warn_streak >= 3:
            self._ldw_active = True
            return Alert("ldw", 2, None,
                          f"車線寄り注意 ({direction}側 {int(ratio*100)}%)",
                          None)
        return None


def _road_mask_to_lane(road_mask: np.ndarray, width: int, height: int) -> LaneInfo | None:
    """白線が無い道で、路面マスクの左右輪郭から仮レーンを作る。

    画像下半分で各 y 行ごとに路面領域 (==1) の最左・最右 x を取り、線形フィット。
    自車レーンとして「路面の中央寄り 1/2 幅」を採用（広すぎる道で2車線分にならないように）。
    """
    if road_mask is None or road_mask.shape != (height, width):
        return None
    half = height // 2
    bottom = road_mask[half:]
    if (bottom == 1).sum() < 200:
        return None
    left_xs: list[int] = []
    right_xs: list[int] = []
    ys: list[int] = []
    for y_local in range(0, bottom.shape[0], 5):
        row = bottom[y_local]
        idx = np.where(row == 1)[0]
        if len(idx) < 15:
            continue
        left_xs.append(int(idx[0]))
        right_xs.append(int(idx[-1]))
        ys.append(y_local + half)
    if len(ys) < 4:
        return None
    ys_arr = np.array(ys, dtype=np.float32)
    left_fit = np.polyfit(ys_arr, np.array(left_xs, dtype=np.float32), 1)
    right_fit = np.polyfit(ys_arr, np.array(right_xs, dtype=np.float32), 1)
    y_top = int(height * 0.62)
    y_bot = height - 1
    road_left_x_top = int(np.polyval(left_fit, y_top))
    road_left_x_bot = int(np.polyval(left_fit, y_bot))
    road_right_x_top = int(np.polyval(right_fit, y_top))
    road_right_x_bot = int(np.polyval(right_fit, y_bot))
    lane_w = road_right_x_bot - road_left_x_bot
    if lane_w < 30:
        return None
    cx = (road_left_x_bot + road_right_x_bot) / 2
    cx_top = (road_left_x_top + road_right_x_top) / 2
    # 自車レーン幅は路面幅の 1/2（路面が広くても自車レーンだけを推定）
    half_bot = min(lane_w * 0.5, width * 0.20)
    half_top = max(8.0, half_bot * 0.35)
    left_lane = np.array([
        (int(cx_top - half_top), y_top),
        (int(cx - half_bot), y_bot),
    ], dtype=np.int32)
    right_lane = np.array([
        (int(cx_top + half_top), y_top),
        (int(cx + half_bot), y_bot),
    ], dtype=np.int32)
    polygon = np.array([
        left_lane[1], left_lane[0], right_lane[0], right_lane[1],
    ], dtype=np.int32)
    from src.utils.geometry import line_intersection
    vp = line_intersection(
        tuple(left_lane[0]), tuple(left_lane[1]),
        tuple(right_lane[0]), tuple(right_lane[1]),
    )
    return LaneInfo(left_lane, right_lane, polygon, vp)
