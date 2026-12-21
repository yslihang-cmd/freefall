"""Small Win32 helpers shared by the Windows-only backends.

ctypes only: no new dependency, and nothing here is imported on other platforms
except for the shared tag constant (which is plain data).
"""

from __future__ import annotations

import ctypes
import os
import sys

# Marks our own injected events in dwExtraInfo so the input hook can tell
# agent input from real user input, like Quartz's kCGEventSourceUserData tag.
OUR_TAG = 0x05C7D1FE

_DPI_AWARE = False


def ensure_dpi_aware() -> None:
    """Put the process in per-monitor DPI-aware mode (once).

    Display rects, cursor positions and mouse injection then all share the
    same physical virtual-screen pixel space instead of being virtualized by
    Windows at non-100% scaling.
    """
    global _DPI_AWARE
    if _DPI_AWARE or sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    # Windows 10 1703+ supports per-monitor awareness v2.
    set_context = getattr(user32, "SetProcessDpiAwarenessContext", None)
    if set_context and set_context(ctypes.c_void_p(-4)):
        _DPI_AWARE = True
        return

    # Earlier builds support v1. If the host already set a DPI mode, Windows
    # rejects changes. Verify that the current mode still gives physical pixels.
    shcore = ctypes.WinDLL("shcore", use_last_error=True)
    per_monitor = 2
    if shcore.SetProcessDpiAwareness(per_monitor) != 0:
        current = ctypes.c_int()
        if shcore.GetProcessDpiAwareness(None, ctypes.byref(current)) != 0 or current.value != per_monitor:
            raise RuntimeError("Per-monitor DPI awareness unavailable. Run Freefall in a fresh Python process.")
    _DPI_AWARE = True


# --- Window routing (foreground / bring-to-front) -------------------------
# Shared by the Windows front-app reader (act/focus.py) and the Windows app
# launcher. ctypes only, no new dependency; every DLL is loaded lazily so the
# module still imports on macOS and Linux (nothing here touches the Win32
# DLLs at import time).

_DLL_CACHE: dict[str, ctypes.WinDLL] = {}
_U32_READY = False


def _lib(name: str) -> ctypes.WinDLL:
    dll = _DLL_CACHE.get(name)
    if dll is None:
        dll = ctypes.WinDLL(name, use_last_error=True)
        _DLL_CACHE[name] = dll
    return dll


def _user32() -> ctypes.WinDLL:
    global _U32_READY
    u = _lib("user32")
    if not _U32_READY:
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = ctypes.c_void_p
        u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        u.GetWindowThreadProcessId.restype = ctypes.c_ulong
        u.IsWindowVisible.argtypes = [ctypes.c_void_p]
        u.IsWindowVisible.restype = ctypes.c_int
        u.IsWindowEnabled.argtypes = [ctypes.c_void_p]
        u.IsWindowEnabled.restype = ctypes.c_int
        u.IsIconic.argtypes = [ctypes.c_void_p]
        u.IsIconic.restype = ctypes.c_int
        u.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        u.ShowWindow.restype = ctypes.c_int
        u.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        u.SetForegroundWindow.restype = ctypes.c_int
        u.AttachThreadInput.argtypes = [ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int]
        u.AttachThreadInput.restype = ctypes.c_int
        u.DetachThreadInput.argtypes = [ctypes.c_ulong, ctypes.c_ulong, ctypes.c_int]
        u.DetachThreadInput.restype = ctypes.c_int
        u.AllowSetForegroundWindow.argtypes = [ctypes.c_ulong]
        u.AllowSetForegroundWindow.restype = ctypes.c_ulong
        u.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        u.GetWindowTextW.restype = ctypes.c_int
        u.GetCurrentThreadId.restype = ctypes.c_ulong
        _U32_READY = True
    return u


# Win32 constants.
SW_RESTORE = 9
ASFW_ANY = 0xFFFFFFFF
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TITLE_MAX = 512


def _top_level_windows() -> list[tuple[int, int, str]]:
    """Every visible top-level window as (hwnd, pid, title), main-window order.

    An empty caption marks a borderless or un-captured window; callers prefer a
    window with a caption. `lParam` is ignored (we walk the whole desktop, not
    one window's children)."""
    user32 = _user32()
    rows: list[tuple[int, int, str]] = []

    def _body(hwnd: int) -> bool:
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        buf = ctypes.create_unicode_buffer(_TITLE_MAX)
        user32.GetWindowTextW(hwnd, buf, _TITLE_MAX)
        if user32.IsWindowVisible(hwnd):
            rows.append((hwnd, pid.value, buf.value))
        return True  # keep enumerating

    _WND = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    fn = _WND(_body)  # hold the reference for the whole call
    user32.EnumWindows(fn, None)
    del fn
    return rows


def main_window(pid: int) -> int | None:
    """The hwnd to bring `pid` forward: the first visible top-level window of
    the process with a caption, else the first visible one, else None."""
    rows = [r for r in _top_level_windows() if r[1] == pid]
    for hwnd, _, title in rows:
        if title.strip():
            return hwnd
    return rows[0][0] if rows else None


def window_title(hwnd: int | None) -> str | None:
    if not hwnd:
        return None
    user32 = _user32()
    buf = ctypes.create_unicode_buffer(_TITLE_MAX)
    user32.GetWindowTextW(hwnd, buf, _TITLE_MAX)
    return buf.value.strip() or None


def foreground_pid() -> int | None:
    """The process that owns the frontmost window, or None if it cannot be read."""
    user32 = _user32()
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    pid = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value) or None


def bring_window_front(hwnd: int | None, attach: bool = False) -> bool:
    """Ask Windows to put `hwnd` in the front.

    Without `attach` this is the light ask: un-minimize and
    `SetForegroundWindow`, which Windows can refuse when another app holds the
    foreground lock. With `attach` it escalates: grant ourselves the
    foreground, then attach to the window's thread (the documented trick) and
    `SetForegroundWindow` again. The return value of `SetForegroundWindow` is
    unreliable, so the caller reads the front app back and decides."""
    if not hwnd:
        return False
    user32 = _user32()
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    if not attach:
        return bool(user32.SetForegroundWindow(hwnd))
    user32.AllowSetForegroundWindow(ASFW_ANY)
    target_tid = user32.GetWindowThreadProcessId(hwnd, None)
    my_tid = user32.GetCurrentThreadId()
    if target_tid and target_tid != my_tid:
        if user32.AttachThreadInput(my_tid, target_tid, True):
            ok = bool(user32.SetForegroundWindow(hwnd))
            user32.AttachThreadInput(my_tid, target_tid, False)
            return ok
    return bool(user32.SetForegroundWindow(hwnd))


def is_window_ready(pid: int) -> bool:
    """A usable main window for `pid`: visible, enabled, and (Windows 8.1+)
    ready for input. False when the process has no window yet, or its window
    is still initializing after a cold launch."""
    hwnd = main_window(pid)
    if not hwnd:
        return False
    user32 = _user32()
    if not user32.IsWindowEnabled(hwnd):
        return False
    ready = getattr(user32, "IsWindowReadyForInput", None)
    if ready is not None:
        ready.argtypes = [ctypes.c_void_p]
        ready.restype = ctypes.c_int
        return bool(ready(hwnd))
    return True


def process_name(pid: int) -> str | None:
    """The process's main module, by file name (e.g. `notepad.exe`), the
    Windows stand-in for a bundle id; None when it cannot be read."""
    k32 = _lib("kernel32")
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = ctypes.c_ulong(len(buf))
        if not k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        name = buf.value
        return os.path.basename(name) or None
    finally:
        k32.CloseHandle(handle)
