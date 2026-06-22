"""Global push-to-talk hotkey via pynput.

Fires `on_down` once when the key goes down and `on_up` when it is released
(pynput repeats key-down events while held, so we de-bounce with `_held`).
Works system-wide even if the browser tab isn't focused.
"""
from __future__ import annotations

from typing import Callable, Optional

from pynput import keyboard

_SPECIAL = {f"f{i}": getattr(keyboard.Key, f"f{i}") for i in range(1, 13)}
_SPECIAL.update(
    {
        "space": keyboard.Key.space,
        "enter": keyboard.Key.enter,
        "tab": keyboard.Key.tab,
        "esc": keyboard.Key.esc,
        "ctrl": keyboard.Key.ctrl,
        "alt": keyboard.Key.alt,
        "shift": keyboard.Key.shift,
        "caps_lock": keyboard.Key.caps_lock,
    }
)


class HotkeyListener:
    def __init__(self, key_name: str, on_down: Callable[[], None], on_up: Callable[[], None]):
        self.on_down = on_down
        self.on_up = on_up
        self._held = False
        self._listener: Optional[keyboard.Listener] = None
        self.key_name = "f9"
        self.target = _SPECIAL["f9"]
        self.set_key(key_name)

    def set_key(self, name: str):
        name = (name or "f9").lower().strip()
        self.key_name = name
        self.target = _SPECIAL.get(name) or keyboard.KeyCode.from_char(name[:1])

    def _matches(self, key) -> bool:
        try:
            if isinstance(self.target, keyboard.Key):
                return key == self.target
            return getattr(key, "char", None) == self.target.char
        except Exception:  # noqa: BLE001
            return False

    def _on_press(self, key):
        if self._matches(key) and not self._held:
            self._held = True
            try:
                self.on_down()
            except Exception:  # noqa: BLE001
                pass

    def _on_release(self, key):
        if self._matches(key) and self._held:
            self._held = False
            try:
                self.on_up()
            except Exception:  # noqa: BLE001
                pass

    def start(self):
        if self._listener:
            return
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self):
        if self._listener:
            self._listener.stop()
            self._listener = None

    def rebind(self, name: str):
        was = self._listener is not None
        self.stop()
        self.set_key(name)
        if was:
            self.start()
