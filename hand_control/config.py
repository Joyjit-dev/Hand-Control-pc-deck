"""Config loading with safe defaults."""

from __future__ import annotations

import json
import platform
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    mirror: bool = True
    model_complexity: int = 1
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6
    hand_model: str = ""  # path to hand_landmarker.task; empty = models/hand_landmarker.task


@dataclass
class ControlConfig:
    enabled_on_start: bool = True
    smoothing: float = 0.45            # 0.1 = very smooth / slow, 1.0 = direct
    active_region_x: list = field(default_factory=lambda: [0.15, 0.85])
    active_region_y: list = field(default_factory=lambda: [0.15, 0.75])
    click_distance: float = 0.32       # thumb-index distance / hand size for a pinch
    scroll_speed: float = 14.0
    hold_time: float = 1.2             # seconds a pose must be held to fire a command
    gesture_cooldown: float = 2.5      # seconds before the same command can fire again
    screen_width: int = 0              # 0 = detect automatically
    screen_height: int = 0


DEFAULT_ACTIONS = {
    "point": "move",
    "pinch": "left_click",
    "pinch_middle": "right_click",
    "fist": "drag",
    "v_sign": "scroll",
    "palm3": "open_app:browser",
    "palm4": "open_app:terminal",
    "palm5": "open_app:files",
    "pinky": "hotkey:win+d",
    "thumbs_up": "toggle",
    "both_v_sign": "open_app:vscode",
}

DEFAULT_APPS = {
    "browser": {
        "windows": "start chrome",
        "darwin": "open -a 'Google Chrome'",
        "linux": "xdg-open https://www.google.com",
    },
    "terminal": {
        "windows": "start wt",
        "darwin": "open -a Terminal",
        "linux": "x-terminal-emulator",
    },
    "files": {
        "windows": "explorer .",
        "darwin": "open .",
        "linux": "xdg-open .",
    },
    "editor": {
        "windows": "start code",
        "darwin": "open -a 'Visual Studio Code'",
        "linux": "code",
    },
    "vscode": {
        "windows": "start code",
        "darwin": "open -a 'Visual Studio Code'",
        "linux": "code",
    },
}


@dataclass
class VoiceConfig:
    enabled: bool = False               # True = listen and type all the time
    sample_rate: int = 16000
    min_confidence: float = 0.55        # quieter = more random words
    send_words: list = field(default_factory=lambda: ["john send"])
    model_dir: str = ""                 # empty = models/vosk-model-small-en-us-0.15


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    actions: dict = field(default_factory=lambda: dict(DEFAULT_ACTIONS))
    apps: dict = field(default_factory=lambda: dict(DEFAULT_APPS))
    config_path: str = "config.json"


def _merge(base: dict, extra: dict) -> dict:
    out = deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str = "config.json") -> Config:
    cfg = Config(config_path=path)
    raw: dict[str, Any] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        print(f"[info] {path} not found - using built-in defaults")
    except json.JSONDecodeError as exc:
        print(f"[warn] {path} is not valid JSON ({exc}) - using defaults")

    cam = raw.get("camera", {}) or {}
    for key, value in cam.items():
        if hasattr(cfg.camera, key):
            setattr(cfg.camera, key, value)

    ctl = raw.get("control", {}) or {}
    region = ctl.pop("active_region", None)
    for key, value in ctl.items():
        if hasattr(cfg.control, key):
            setattr(cfg.control, key, value)
    if region:
        cfg.control.active_region_x = list(region.get("x", cfg.control.active_region_x))
        cfg.control.active_region_y = list(region.get("y", cfg.control.active_region_y))

    voice = raw.get("voice", {}) or {}
    for key, value in voice.items():
        if hasattr(cfg.voice, key):
            setattr(cfg.voice, key, value)

    cfg.actions = _merge(DEFAULT_ACTIONS, raw.get("actions", {}) or {})
    cfg.apps = _merge(DEFAULT_APPS, raw.get("apps", {}) or {})
    return cfg


def app_command(apps: dict, name: str) -> str | None:
    """Return the shell command for this app on the current platform."""
    entry = apps.get(name)
    if not entry:
        return None
    if isinstance(entry, str):
        return entry
    system = platform.system().lower()
    key = {"windows": "windows", "darwin": "darwin", "linux": "linux"}.get(system, "linux")
    return entry.get(key) or entry.get("linux") or entry.get("windows") or entry.get("darwin")
