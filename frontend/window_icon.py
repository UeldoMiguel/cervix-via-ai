"""Taskbar / native-window icon on Windows.

The native window is spawned via pywebview under `pythonw`, so without this
the taskbar shows the Python interpreter's own icon instead of the app's.
Fix = a private AppUserModelID (set BEFORE the window exists) + WM_SETICON
on each window of the process, with the .ico loaded from disk. Everything is
wrapped in try/except and only runs on Windows. Same pattern as the sibling
`cachoeirinha-regulation` dashboard's `window_icon.py`, per the project
plan's instruction to reuse it (§10, §16).
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

log = logging.getLogger(__name__)

_APP_ID = "unisinos.ppgca.cervix.via.ai"
_WM_SETICON = 0x0080
_ICON_SMALL, _ICON_BIG, _ICON_SMALL2 = 0, 1, 2
_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x0010
_LR_DEFAULTSIZE = 0x0040


def _is_windows() -> bool:
    return sys.platform == "win32"


def set_app_id() -> None:
    """Register a private AppUserModelID. Call BEFORE opening the window."""
    if not _is_windows():
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_APP_ID)
    except Exception as exc:  # noqa: BLE001
        log.debug("AppUserModelID not set: %s", exc)


def _process_windows() -> list[int]:
    user32 = ctypes.windll.user32
    found: list[int] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _lparam):  # noqa: ANN001
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid() and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(proto(visit), 0)
    return found


def _load_icon(path: Path, side: int) -> int | None:
    user32 = ctypes.windll.user32
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                  ctypes.c_int, ctypes.c_int, wintypes.UINT]
    flags = _LR_LOADFROMFILE | (_LR_DEFAULTSIZE if side == 0 else 0)
    return user32.LoadImageW(None, str(path), _IMAGE_ICON, side, side, flags) or None


def _apply(path: Path) -> int:
    if not _is_windows() or not path.exists():
        return 0
    user32 = ctypes.windll.user32
    big = _load_icon(path, 32)
    small = _load_icon(path, 16)
    if not big and not small:
        return 0
    changed = 0
    for hwnd in _process_windows():
        try:
            if big:
                user32.SendMessageW(hwnd, _WM_SETICON, _ICON_BIG, big)
            if small:
                user32.SendMessageW(hwnd, _WM_SETICON, _ICON_SMALL, small)
                user32.SendMessageW(hwnd, _WM_SETICON, _ICON_SMALL2, small)
            changed += 1
        except Exception as exc:  # noqa: BLE001
            log.debug("icon not applied to %s: %s", hwnd, exc)
    return changed


def apply_when_window_opens(path: Path, wait_s: float = 40.0) -> None:
    """The pywebview window doesn't exist yet when `main()` runs, so poll
    for up to `wait_s` seconds in a background thread, applying the icon to
    every window found each second (harmless once it's already set)."""
    if not _is_windows():
        return

    def task() -> None:
        deadline = time.monotonic() + wait_s
        last = 0
        while time.monotonic() < deadline:
            try:
                last = _apply(path)
            except Exception as exc:  # noqa: BLE001
                log.debug("icon apply failed: %s", exc)
            time.sleep(1.0)
        log.info("window icon applied to %d window(s).", last)

    threading.Thread(target=task, daemon=True).start()
