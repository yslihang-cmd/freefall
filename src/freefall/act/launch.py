"""Cold-start app launch on Windows for the CLI (no app client).

`open "Notepad"` used to require the macOS app client, so a live Windows
session could not start an app that was not already open: the planner would
type into whatever was in front, lose its input, and exhaust its turns. This
launcher starts the app by name (an executable, a path, or a Start-Menu item),
then waits until one of its windows is visible and ready for input, so the
next keyboard lines land in the app rather than in a half-initialized window
or on the desktop. It reports a clear status string the brain can show instead
of silently burning max-turns.

ctypes + standard library only; process/window enumeration reuses
`freefall._win32` (`_top_level_windows`, `process_name`, `is_window_ready`).
No new dependency.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

from .. import _win32

# How long an app gets to show a usable window after it starts.
DEFAULT_READY_TIMEOUT_S = 15.0
READY_POLL_S = 0.25
_EXEC_EXT = (".exe", ".com", ".bat", ".cmd", ".ps1")


def _start_menu_dirs() -> list[str]:
    out: list[str] = []
    for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("PROGRAMDATA")):
        if base:
            out.append(os.path.join(base, "Microsoft", "Windows", "Start Menu", "Programs"))
    return out


def _which(name: str) -> str | None:
    """`shutil.which`, but with the bare name tried too (Windows app files)."""
    found = shutil.which(name)
    if found:
        return found
    if os.path.isfile(name) and os.access(name, os.X_OK):
        return os.path.abspath(name)
    return None


def _find_start_menu(name: str) -> str | None:
    base = name.lower()
    for d in _start_menu_dirs():
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        for want in (base + ".lnk", base + ".exe", base):
            for e in entries:
                if e.lower() == want:
                    return os.path.join(d, e)
    return None


@dataclass
class OpenResult:
    name: str
    launched: bool
    pid: int | None
    ready: bool
    status: str | None
    """`status` is the report the brain shows: None when the app is up and
    ready, else a reason (launch failed, or no ready window within the
    timeout)."""


def resolve(name: str) -> tuple[str, str]:
    """(what to launch, the process image to wait for, lower case + `.exe`)."""
    name = name.strip()
    low = name.lower()
    if low.endswith(_EXEC_EXT) and os.path.exists(name):
        return name, os.path.basename(low)
    for ext in (".exe", ".com", ""):
        found = _which(name + ext if ext else name)
        if found:
            return found, os.path.basename(found).lower()
    if os.path.exists(name):
        return name, os.path.basename(low)
    link = _find_start_menu(name)
    if link:
        base = os.path.basename(link)
        # The image name is lower case everywhere else (`_newest_pid_for`
        # compares it to the process list), so a Start-Menu link is folded
        # the same way: `Word.lnk` -> `word.exe`.
        image = base[:-4].lower() + ".exe" if base.lower().endswith(".lnk") else base.lower()
        return link, image
    # Nothing found on disk: hand the name to the shell (a Start-Menu or
    # association may resolve it) and wait for `<name>.exe` if it is not already
    # an image name.
    image = low if low.endswith(".exe") else low + ".exe"
    return name, image


def _start(target: str, image: str) -> int | None:
    """Start `target`; its process id, or None when the OS accepted it but did
    not report a pid (a `.lnk` / shell association launched via the shell)."""
    if target.lower().endswith(".lnk"):
        _shell_open(target)
        return _newest_pid_for(image)
    if target.lower().endswith(_EXEC_EXT) or os.path.exists(target):
        try:
            return subprocess.Popen([target]).pid
        except OSError:
            return None
    _shell_open(target)
    return _newest_pid_for(image)


def _shell_open(target: str) -> None:
    # ShellExecute: a `.lnk` or an app name by association. `os.startfile` is
    # the Windows spelling of that.
    os.startfile(target)


def _newest_pid_for(image: str) -> int | None:
    """A live process whose image is `image` (lower case `.exe`), or None. Used
    only when the OS did not hand us a pid; the launch is what put it there."""
    pids: list[int] = []
    for _, pid, _ in _win32._top_level_windows():
        if pid and pid not in pids:
            pids.append(pid)
    for pid in pids:
        name = _win32.process_name(pid)
        if name and name.lower() == image:
            return pid
    return None


def wait_ready(pid: int | None, image: str, timeout_s: float = DEFAULT_READY_TIMEOUT_S, poll_s: float = READY_POLL_S, sleep=time.sleep) -> bool:
    """Wait for a usable window: the launcher's pid when the OS gave one, else
    any live window whose process image is `image`."""
    deadline = time.monotonic() + timeout_s
    while True:
        if pid is not None and _win32.is_window_ready(pid):
            return True
        if pid is None:
            found = _newest_pid_for(image)
            if found is not None and _win32.is_window_ready(found):
                return True
        if time.monotonic() >= deadline:
            return False
        sleep(poll_s)


def launch(name: str, timeout_s: float = DEFAULT_READY_TIMEOUT_S, sleep=time.sleep) -> OpenResult:
    """Open `name` on Windows and wait for its window to be ready.

    The status is None when the app is up and ready; otherwise it says what
    went wrong, so the planner (and the log) see a reason instead of the next
    line silently typing into the desktop."""
    target, image = resolve(name)
    pid = _start(target, image)
    if pid is None and not (os.path.exists(target) and target.lower().endswith(_EXEC_EXT)):
        # Nothing we can point at: no file, no association. Report it.
        return OpenResult(name, False, None, False, f'could not find or launch "{name}"')
    ready = wait_ready(pid, image, timeout_s, sleep=sleep)
    where = f"pid {pid}" if pid is not None else "via the shell"
    if ready:
        return OpenResult(name, True, pid, True, None)
    return OpenResult(
        name,
        True,
        pid,
        False,
        f'opened "{name}" ({where}) but no ready window appeared within {timeout_s:g}s; '
        f"it may still be starting, or it needs a click before it will take keys",
    )


def make_opener():
    """A Windows CLI opener, or None off Windows (macOS/Linux keep the
    `open needs the Freefall app client` behaviour)."""
    if not sys.platform == "win32":
        return None
    return lambda name: launch(name)
