"""Mouse, keyboard and app-launch backend. Real hardware or a dry-run logger."""

from __future__ import annotations

import platform
import shlex
import subprocess

from .config import Config, app_command

_BUTTONS = {"left": "left", "right": "right", "middle": "middle"}

_KEY_ALIASES = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "shift": "shift",
    "win": "cmd",
    "super": "cmd",
    "cmd": "cmd",
    "command": "cmd",
    "enter": "enter",
    "return": "enter",
    "tab": "tab",
    "space": "space",
    "esc": "esc",
    "escape": "esc",
    "backspace": "backspace",
    "delete": "delete",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
}


def enable_dpi_awareness() -> None:
    """Windows only: correct screen size and cursor placement on scaled displays."""
    if platform.system() != "Windows":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def detect_screen_size() -> tuple[int, int]:
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080


class DryRunBackend:
    """Records actions instead of moving the real mouse. Safe for testing."""

    name = "dry-run"

    def __init__(self):
        self.log: list[tuple[str, tuple]] = []

    def move(self, x: int, y: int) -> None:
        self.log.append(("move", (x, y)))

    def click(self, button: str = "left") -> None:
        self.log.append(("click", (button,)))

    def down(self, button: str = "left") -> None:
        self.log.append(("down", (button,)))

    def up(self, button: str = "left") -> None:
        self.log.append(("up", (button,)))

    def scroll(self, ticks: int) -> None:
        self.log.append(("scroll", (ticks,)))

    def hotkey(self, combo: str) -> None:
        self.log.append(("hotkey", (combo,)))

    def open_app(self, name: str, command: str | None) -> None:
        self.log.append(("open_app", (name, command)))

    def type_text(self, text: str) -> None:
        self.log.append(("type", (text,)))

    def press(self, key: str) -> None:
        self.log.append(("press", (key,)))

    def position(self) -> tuple[int, int]:
        return (0, 0)


class DesktopBackend:
    """Real mouse and keyboard control with pynput."""

    name = "desktop"

    def __init__(self):
        enable_dpi_awareness()
        from pynput.keyboard import Controller as KeyboardController
        from pynput.mouse import Button, Controller as MouseController

        self._mouse = MouseController()
        self._keyboard = KeyboardController()
        self._Button = Button

    def move(self, x: int, y: int) -> None:
        self._mouse.position = (int(x), int(y))

    def click(self, button: str = "left") -> None:
        self._mouse.click(getattr(self._Button, _BUTTONS.get(button, "left")))

    def down(self, button: str = "left") -> None:
        self._mouse.press(getattr(self._Button, _BUTTONS.get(button, "left")))

    def up(self, button: str = "left") -> None:
        self._mouse.release(getattr(self._Button, _BUTTONS.get(button, "left")))

    def scroll(self, ticks: int) -> None:
        self._mouse.scroll(0, int(ticks))

    def hotkey(self, combo: str) -> None:
        from pynput.keyboard import Key

        keys = []
        for part in combo.split("+"):
            part = part.strip().lower()
            if not part:
                continue
            name = _KEY_ALIASES.get(part, part)
            keys.append(getattr(Key, name, name))
        if not keys:
            return
        for key in keys[:-1]:
            self._keyboard.press(key)
        self._keyboard.press(keys[-1])
        self._keyboard.release(keys[-1])
        for key in reversed(keys[:-1]):
            self._keyboard.release(key)

    def type_text(self, text: str) -> None:
        """Type text into the focused window, one character at a time.

        Small pauses keep fast chat apps from dropping letters.
        """
        import time

        for char in str(text):
            self._keyboard.type(char)
            time.sleep(0.004)

    def press(self, key: str) -> None:
        from pynput.keyboard import Key

        name = _KEY_ALIASES.get(str(key).lower(), str(key).lower())
        target = getattr(Key, name, name)
        self._keyboard.press(target)
        self._keyboard.release(target)

    def open_app(self, name: str, command: str | None) -> None:
        if not command:
            return
        if platform.system() == "Windows":
            subprocess.Popen(command, shell=True)
        else:
            subprocess.Popen(shlex.split(command), stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)

    def position(self) -> tuple[int, int]:
        x, y = self._mouse.position
        return int(x), int(y)


def build_backend(cfg: Config, dry_run: bool = False):
    if dry_run:
        return DryRunBackend()
    try:
        return DesktopBackend()
    except Exception as exc:
        print(f"[warn] cannot control the real mouse/keyboard ({exc}).")
        print("[warn] running in dry-run mode: gestures are detected but nothing moves.")
        return DryRunBackend()


def command_for(cfg: Config, app: str) -> str | None:
    return app_command(cfg.apps, app)
