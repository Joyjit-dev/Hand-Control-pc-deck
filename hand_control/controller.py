"""State machine that turns gestures into mouse, keyboard and app actions."""

from __future__ import annotations

import time

import numpy as np

from .actions import command_for, detect_screen_size
from .config import Config
from .gestures import two_hand_label
SCROLL_LINES = 3

class HoldGate:
    """Fire once when the same gesture is held for a given time. Per-gesture cooldown."""

    def __init__(self):
        self.current: str | None = None
        self.since = 0.0
        self.fired_for_current = False
        self.last_fire: dict[str, float] = {}

    def reset(self) -> None:
        self.current = None
        self.fired_for_current = False

    def update(self, label: str, now: float, hold_time: float, cooldown: float) -> bool:
        if label != self.current:
            self.current = label
            self.since = now
            self.fired_for_current = False
        if self.fired_for_current:
            return False
        if now - self.since < hold_time:
            return False
        if now - self.last_fire.get(label, -1e9) < cooldown:
            return False
        self.fired_for_current = True
        self.last_fire[label] = now
        return True


class Controller:
    def __init__(self, cfg: Config, backend, classifier, screen_size: tuple[int, int] | None = None):
        self.cfg = cfg
        self.backend = backend
        self.classifier = classifier
        self.enabled = bool(cfg.control.enabled_on_start)
        self.dry_run = getattr(backend, "name", "") == "dry-run"

        if cfg.control.screen_width > 0 and cfg.control.screen_height > 0:
            self.screen_width = cfg.control.screen_width
            self.screen_height = cfg.control.screen_height
        elif screen_size:
            self.screen_width, self.screen_height = screen_size
        else:
            self.screen_width, self.screen_height = detect_screen_size()

        self._x = self.screen_width / 2
        self._y = self.screen_height / 2
        self._prev_label: str | None = None
        self._pinch_latched = False
        self._right_latched = False
        self._dragging = False
        self._scroll_latched = False
        self._hold = HoldGate()
        self._last_seen = 0.0

    # -- public API ---------------------------------------------------------
    def process(self, hands, now: float | None = None) -> dict:
        """Turn hand landmarks into actions. 'hands' is one (21, 3) array,
        a list of such arrays, or None."""
        now = time.time() if now is None else now
        event = {"label": None, "conf": 0.0, "enabled": self.enabled, "status": ""}

        hands = _as_hands(hands)
        if not hands:
            self._end_drag()
            self._hold.reset()
            self._pinch_latched = self._right_latched = False
            self._scroll_latched = False
            self._prev_label = None
            event["status"] = "no hand"
            return event

        landmarks = hands[0]
        pair = two_hand_label(hands)
        if pair:
            label, conf = pair, 0.95
        else:
            label, conf = self.classifier.predict(landmarks)
        event["label"], event["conf"] = label, round(float(conf), 2)
        spec = self.cfg.actions.get(label, "none")
        self._last_seen = now

        if label != self._prev_label:
            if label != "pinch":
                self._pinch_latched = False
            if label != "pinch_middle":
                self._right_latched = False
            if label != "fist":
                self._end_drag()
            if label != "v_sign":
                self._scroll_latched = False

        event["status"] = spec

        # Toggle always works, even when control is paused.
        if spec == "toggle":
            if self._hold.update(label, now, self.cfg.control.hold_time, self.cfg.control.gesture_cooldown):
                self.enabled = not self.enabled
                event["enabled"] = self.enabled
                event["status"] = "control on" if self.enabled else "control paused"
            self._prev_label = label
            return event

        # Only hold-based commands keep the gate; everything else resets it.
        if not (spec.startswith("open_app:") or spec.startswith("hotkey:")):
            self._hold.reset()

        if not self.enabled:
            event["status"] = "paused"
            self._prev_label = label
            return event

        if spec == "move":
            self._move(landmarks)
        elif spec == "left_click":
            if not self._pinch_latched:
                self.backend.click("left")
                self._pinch_latched = True
                event["status"] = "left click"
        elif spec == "right_click":
            if not self._right_latched:
                self.backend.click("right")
                self._right_latched = True
                event["status"] = "right click"
        elif spec == "middle_click":
            if not self._pinch_latched:
                self.backend.click("middle")
                self._pinch_latched = True
        elif spec == "drag":
            if not self._dragging:
                self.backend.down("left")
                self._dragging = True
                event["status"] = "drag"
        elif spec == "scroll":
            if not self._scroll_latched:
                # One scroll per V sign. Right hand = up, left hand = down.
                side = getattr(landmarks, "handedness", "")
                ticks = -SCROLL_LINES if side == "Left" else SCROLL_LINES
                self.backend.scroll(ticks)
                self._scroll_latched = True
                event["status"] = f"scroll {'up' if ticks > 0 else 'down'}"
        elif spec == "toggle":
            pass
        elif spec.startswith("open_app:") or spec.startswith("hotkey:"):
            if self._hold.update(label, now, self.cfg.control.hold_time, self.cfg.control.gesture_cooldown):
                if spec.startswith("open_app:"):
                    app = spec.split(":", 1)[1]
                    self.backend.open_app(app, command_for(self.cfg, app))
                    event["status"] = f"opened {app}"
                else:
                    combo = spec.split(":", 1)[1]
                    self.backend.hotkey(combo)
                    event["status"] = f"hotkey {combo}"

        self._prev_label = label
        return event

    def shutdown(self) -> None:
        self._end_drag()

    # -- internals ----------------------------------------------------------
    def _move(self, lm: np.ndarray) -> None:
        x_min, x_max = self.cfg.control.active_region_x
        y_min, y_max = self.cfg.control.active_region_y
        nx = float(np.clip((lm[8][0] - x_min) / max(x_max - x_min, 1e-6), 0.0, 1.0))
        ny = float(np.clip((lm[8][1] - y_min) / max(y_max - y_min, 1e-6), 0.0, 1.0))
        target_x = nx * (self.screen_width - 1)
        target_y = ny * (self.screen_height - 1)

        a = float(np.clip(self.cfg.control.smoothing, 0.05, 1.0))
        self._x = a * target_x + (1 - a) * self._x
        self._y = a * target_y + (1 - a) * self._y
        self.backend.move(int(self._x), int(self._y))


    def _end_drag(self) -> None:
        if self._dragging:
            try:
                self.backend.up("left")
            finally:
                self._dragging = False


def _as_hands(hands) -> list[np.ndarray]:
    """Accept one landmark array, a list of arrays, or None."""
    if hands is None:
        return []
    if isinstance(hands, np.ndarray):
        return [hands] if hands.size else []
    return [h for h in hands if h is not None]
