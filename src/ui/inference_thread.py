from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np
from PySide6.QtCore import QThread, Signal

from src.input.base import InputSource
from src.pipeline import Pipeline
from src.utils.frame import resize_for_processing


class InferenceThread(QThread):
    """入力→解析→描画の素直なループ。毎フレーム解析し、結果（空でも空）を必ず反映する。"""

    frame_ready = Signal(np.ndarray, dict)
    error = Signal(str)
    finished_signal = Signal()

    def __init__(self, source: InputSource, cfg: dict[str, Any]):
        super().__init__()
        self.source = source
        self.cfg = cfg
        self._running = False
        self._paused = False
        self._seek_to: int | None = None
        self._pending_settings: dict | None = None
        self._pipeline: Pipeline | None = None
        # 直近フレームのタイムスタンプを保持 → リアルタイム遅延率算出に使用
        self._recent_frames: deque[tuple[int, float]] = deque(maxlen=60)

    def run(self) -> None:
        try:
            self.source.open()
            pipeline = Pipeline(self.cfg)
            self._pipeline = pipeline

            self._running = True
            frame_idx = 0
            source_fps = max(self.source.fps, 1.0)
            target_dt = 1.0 / source_fps
            started = time.perf_counter()
            displayed = 0

            while self._running:
                if self._paused:
                    self.msleep(20)
                    continue
                if self._seek_to is not None:
                    if self.source.seek(self._seek_to):
                        frame_idx = self._seek_to
                    self._seek_to = None

                ok, frame = self.source.read()
                if not ok:
                    break

                # 設定変更がキューイングされていれば反映
                if self._pending_settings is not None:
                    pipeline.update_settings(self._pending_settings)
                    self._pending_settings = None

                # 処理解像度・表示間隔・表示解像度は self.cfg から毎フレーム読み取り（UI変更を即反映）
                ui_cfg = self.cfg.get("ui", {})
                max_process_width = int(ui_cfg.get("max_process_width", 0) or 0)
                display_every_n_frames = max(1, int(ui_cfg.get("display_every_n_frames", 1)))
                display_max_width = int(ui_cfg.get("display_max_width", 0) or 0)
                process_frame, scale = resize_for_processing(frame, max_process_width)

                # display_size を計算: 指定なしなら元動画サイズ、指定ありならそれに合わせる
                if display_max_width > 0:
                    aspect = frame.shape[0] / frame.shape[1]
                    display_size = (display_max_width, max(1, int(display_max_width * aspect)))
                else:
                    display_size = (frame.shape[1], frame.shape[0])
                display, meta = pipeline.process(
                    process_frame, frame_idx, source_fps, display_size=display_size,
                )

                # 直近フレームを記録（リアルタイム遅延率算出用）
                now = time.perf_counter()
                self._recent_frames.append((frame_idx, now))
                meta = self._with_common_meta(
                    meta, frame_idx, frame, process_frame, scale,
                    source_fps, displayed, started, now,
                )
                if frame_idx % display_every_n_frames == 0:
                    self.frame_ready.emit(display, meta)
                    displayed += 1
                frame_idx += 1

                elapsed = time.perf_counter() - started
                sleep = frame_idx * target_dt - elapsed
                if sleep > 0:
                    self.msleep(int(sleep * 1000))
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self.source.close()
            self.finished_signal.emit()

    def stop(self) -> None:
        self._running = False

    def apply_settings(self, cfg: dict[str, Any]) -> None:
        """UIから設定変更を通知する。次フレームで Pipeline に反映される。"""
        self.cfg = cfg
        self._pending_settings = cfg

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def seek(self, frame_idx: int) -> None:
        self._seek_to = frame_idx

    @property
    def paused(self) -> bool:
        return self._paused

    def _with_common_meta(
        self,
        meta: dict[str, Any],
        frame_idx: int,
        frame: np.ndarray,
        process_frame: np.ndarray,
        scale: float,
        source_fps: float,
        displayed: int,
        started: float,
        now: float | None = None,
    ) -> dict[str, Any]:
        now = now if now is not None else time.perf_counter()
        elapsed = now - started
        # ---- リアルタイム遅延率: 直近 ~1 秒分のスライディングウィンドウで算出 ----
        # 累積 elapsed ベースだと過去の遅延を引きずるので、直近データだけで現在速度を測る
        recent = self._recent_frames
        if len(recent) >= 2:
            first_idx, first_t = recent[0]
            last_idx, last_t = recent[-1]
            dt = last_t - first_t
            d_frames = last_idx - first_idx
            current_fps = d_frames / dt if dt > 1e-6 else source_fps
        else:
            current_fps = displayed / max(elapsed, 1e-6)
        realtime_ratio = current_fps / max(source_fps, 1e-6)
        lag_percent = max(0.0, (1.0 - realtime_ratio) * 100.0)
        # 累積平均: 起動からの全 frame に対する平均速度
        avg_fps = (frame_idx + 1) / max(elapsed, 1e-6)
        avg_realtime_ratio = avg_fps / max(source_fps, 1e-6)
        avg_lag_percent = max(0.0, (1.0 - avg_realtime_ratio) * 100.0)
        meta.update(
            {
                "frame_idx": frame_idx,
                "input_size": (frame.shape[1], frame.shape[0]),
                "process_size": (process_frame.shape[1], process_frame.shape[0]),
                "process_scale": scale,
                "source_fps": source_fps,
                "fps": current_fps,
                "realtime_ratio": realtime_ratio,
                "lag_percent": lag_percent,
                "avg_realtime_ratio": avg_realtime_ratio,
                "avg_lag_percent": avg_lag_percent,
                "frame_count": self.source.frame_count,
            }
        )
        return meta
