from __future__ import annotations

from dataclasses import replace

from src.types import Alert


class AlertManager:
    def __init__(self):
        self._last_emit: dict[tuple[int | None, str], float] = {}
        self._cooldown = {
            "collision": 0.5,
            "ldw": 1.0,
            "front_start": 5.0,
            "following": 1.0,
            "pedestrian": 0.8,
            "cut_in": 0.8,
            "red_signal": 1.0,
        }
        self._active: list[tuple[float, Alert]] = []
        self.last_emitted: list[Alert] = []

    def update(self, alerts: list[Alert], timestamp: float) -> list[Alert]:
        emitted: list[Alert] = []
        for alert in sorted(alerts, key=lambda item: item.level, reverse=True):
            key = (alert.target_id, alert.kind)
            cooldown = self._cooldown.get(alert.kind, 1.0)
            if timestamp - self._last_emit.get(key, -999.0) >= cooldown:
                self._last_emit[key] = timestamp
                emitted.append(alert)
                self._active.append((timestamp, alert))
        self.last_emitted = emitted
        self._active = [(ts, alert) for ts, alert in self._active if timestamp - ts <= 1.5]
        current = [replace(alert) for _, alert in self._active]
        return sorted(current, key=lambda item: item.level, reverse=True)[:5]
