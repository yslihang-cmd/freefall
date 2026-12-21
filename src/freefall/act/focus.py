"""Bring the target app back to the front before keyboard input (issue #236).

The CLI posts keys to whichever app has focus. To answer a terminal
confirmation the user brings the terminal forward (cmd-tab or a click), so
after the prompt an approved `type` or `press` would land in the terminal.
The brain records the app in front when a prompt opens and, before the next
keyboard line, activates it again and checks it is frontmost
(`bring_to_front`); if it cannot, the line is refused and nothing is typed.

macOS: Activation is asked of AppKit first; `activateWithOptions_` is
deprecated from macOS 14 and may be declined for a process that is not an
app with a main run loop (the CLI), so when the target is not read back in
front the app is opened by its bundle id (`/usr/bin/open -b`) and read back
again. The frontmost app is read from LaunchServices (`lsappinfo`), which is
always current: NSWorkspace's frontmostApplication is refreshed on the main
run loop, which the CLI does not run, so it can be stale.

Windows: the same contract is served by `WindowsFrontApp` over Win32
(`GetForegroundWindow`, `EnumWindows`, `SetForegroundWindow` with an
`AttachThreadInput` escalation). Where macOS records a bundle id, Windows
identifies a process by its executable name; where macOS `open -b` re-opens a
bundle, the Windows fallback re-activates the process's own window.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from typing import Callable, Protocol

LSAPPINFO = "/usr/bin/lsappinfo"
OPEN = "/usr/bin/open"
# NSApplicationActivateIgnoringOtherApps
ACTIVATE_IGNORING_OTHER_APPS = 1 << 1
# How long the target app has to become frontmost after it is activated.
REFOCUS_TIMEOUT_S = 1.0
REFOCUS_POLL_S = 0.05
_PID = re.compile(r'"pid"\s*=\s*(\d+)')
# A bundle id as `open -b` takes it; anything else (NULL, an option-like
# string) is not passed on.
_BUNDLE = re.compile(r'"CFBundleIdentifier"\s*=\s*"([A-Za-z0-9][A-Za-z0-9.\-]*)"')
_NAME = re.compile(r'"LSDisplayName"\s*=\s*"(.*)"\s*$', re.M)


class FrontApp(Protocol):
    def front_pid(self) -> int | None:
        """The frontmost app's process id, None if it cannot be read."""

    def activate(self, pid: int) -> bool:
        """Ask for the app with this pid to come to the front."""

    def open_app(self, pid: int) -> bool:
        """Fallback: open the app with this pid by its bundle id."""

    def bundle_id(self, pid: int) -> str | None:
        """The app's bundle id, None if it cannot be read."""

    def app_name(self, pid: int) -> str | None:
        """The app's display name, None if it cannot be read."""


class MacFrontApp:
    def _run(self, *args: str) -> str:
        return subprocess.run([LSAPPINFO, *args], capture_output=True, text=True, timeout=2, check=False).stdout.strip()

    def front_pid(self) -> int | None:
        try:
            asn = self._run("front")
            if not asn:
                return None
            m = _PID.search(self._run("info", "-only", "pid", asn))
        except Exception:
            return None
        return int(m.group(1)) if m else None

    def activate(self, pid: int) -> bool:
        try:
            from AppKit import NSRunningApplication

            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            return bool(app is not None and app.activateWithOptions_(ACTIVATE_IGNORING_OTHER_APPS))
        except Exception:
            return False

    def bundle_id(self, pid: int) -> str | None:
        try:
            m = _BUNDLE.search(self._run("info", "-only", "bundleid", f"#{pid}"))
        except Exception:
            return None
        return m.group(1) if m else None

    def app_name(self, pid: int) -> str | None:
        """The display name for a prompt: control characters dropped, at
        most 60 characters."""
        try:
            m = _NAME.search(self._run("info", "-only", "name", f"#{pid}"))
        except Exception:
            return None
        if not m:
            return None
        name = "".join(ch for ch in m.group(1) if ch.isprintable())[:60].strip()
        return name or None

    def open_app(self, pid: int) -> bool:
        """`/usr/bin/open -b <bundle id>`: a fixed argv, no shell. If several
        instances share the bundle id, another may come forward; the caller
        reads the front app back by pid, so that fails closed."""
        bundle = self.bundle_id(pid)
        if bundle is None:
            return False
        try:
            done = subprocess.run([OPEN, "-b", bundle], capture_output=True, text=True, timeout=5, check=False)
        except Exception:
            return False
        return done.returncode == 0


class WindowsFrontApp:
    """The Windows side of the same `FrontApp` contract, over the Win32
    helpers in `freefall._win32` (no new dependency).

    The brain calls only the protocol methods; the two-stage
    `activate` / `open_app` split mirrors macOS: `activate` is the light
    `SetForegroundWindow` ask, `open_app` is the escalated
    `AttachThreadInput` re-activation. `bring_to_front` reads the front app
    back either way, so a refused activation still fails closed.
    """

    def __init__(self) -> None:
        from .. import _win32

        self._w = _win32

    def front_pid(self) -> int | None:
        try:
            return self._w.foreground_pid()
        except Exception:
            return None

    def activate(self, pid: int) -> bool:
        try:
            return self._w.bring_window_front(self._w.main_window(pid), attach=False)
        except Exception:
            return False

    def open_app(self, pid: int) -> bool:
        try:
            return self._w.bring_window_front(self._w.main_window(pid), attach=True)
        except Exception:
            return False

    def bundle_id(self, pid: int) -> str | None:
        try:
            return self._w.process_name(pid)
        except Exception:
            return None

    def app_name(self, pid: int) -> str | None:
        """The main window's caption, printable and capped, else the process
        name: the same prompt-facing label macOS derives from the display name."""
        try:
            name = (self._w.window_title(self._w.main_window(pid)) or "").strip()
            name = "".join(ch for ch in name if ch.isprintable())[:60].strip()
            return name or self._w.process_name(pid)
        except Exception:
            return None


def bring_to_front(
    front: FrontApp,
    pid: int,
    timeout_s: float = REFOCUS_TIMEOUT_S,
    poll_s: float = REFOCUS_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Bring `pid` to the front and wait until it is frontmost. Returns how it
    got there ("already", "activate", "open") only once the frontmost app has
    been read back as `pid`; None if it never was (activation declined or not
    obeyed, and the `open -b` fallback did not bring it either)."""
    if front.front_pid() == pid:
        return "already"

    def read_back() -> bool:
        for _ in range(max(1, round(timeout_s / poll_s))):
            sleep(poll_s)
            if front.front_pid() == pid:
                return True
        return False

    if front.activate(pid) and read_back():
        return "activate"
    if front.open_app(pid) and read_back():
        return "open"
    return None


def make_front_app() -> FrontApp | None:
    """The front-app reader for this platform: the macOS reader, the Windows
    reader, or None on other platforms (no target is recorded and keyboard
    lines go to whichever app has focus, as before)."""
    if sys.platform == "darwin":
        return MacFrontApp()
    if sys.platform == "win32":
        return WindowsFrontApp()
    return None
