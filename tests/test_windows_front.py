"""The Windows front-app reader (`act/focus.WindowsFrontApp`) and the window
routing it rides on (`freefall._win32`).

Every Win32 call is mocked, so this runs on macOS and Linux too: no real
window is ever activated. The reader is tested at the protocol boundary (which
`_win32` helper each protocol method calls, with which argument) and the
pure-logic helpers are tested by mocking the window walk.
"""

from __future__ import annotations

from freefall import _win32 as w
from freefall.act.focus import WindowsFrontApp, bring_to_front


def _front() -> WindowsFrontApp:
    return WindowsFrontApp()


# ---------------------------------------------------------------- protocol
def test_front_pid_reads_the_foreground(monkeypatch):
    monkeypatch.setattr(w, "foreground_pid", lambda: 4242)
    assert _front().front_pid() == 4242


def test_front_pid_is_none_when_unreadable(monkeypatch):
    def boom():
        raise OSError

    monkeypatch.setattr(w, "foreground_pid", boom)
    assert _front().front_pid() is None


def test_activate_is_the_light_ask(monkeypatch):
    calls = []

    def main_window(pid):
        calls.append(("main_window", pid))
        return 0x1000

    def bwin(hwnd, attach):
        calls.append(("bring_window_front", hwnd, attach))
        return True

    monkeypatch.setattr(w, "main_window", main_window)
    monkeypatch.setattr(w, "bring_window_front", bwin)
    assert _front().activate(9) is True
    assert calls == [("main_window", 9), ("bring_window_front", 0x1000, False)]


def test_open_app_is_the_escalated_fallback(monkeypatch):
    calls = []

    def bwin(hwnd, attach):
        calls.append(("bring_window_front", hwnd, attach))
        return attach

    monkeypatch.setattr(w, "main_window", lambda pid: 0x1000)
    monkeypatch.setattr(w, "bring_window_front", bwin)
    assert _front().open_app(9) is True
    assert _front().activate(9) is False
    # open_app uses attach=True, activate uses attach=False, on the same hwnd
    assert calls == [("bring_window_front", 0x1000, True), ("bring_window_front", 0x1000, False)]


def test_activate_is_false_when_the_process_has_no_window(monkeypatch):
    monkeypatch.setattr(w, "main_window", lambda pid: None)
    monkeypatch.setattr(w, "bring_window_front", lambda hwnd, attach: False)
    assert _front().activate(9) is False
    assert _front().open_app(9) is False


def test_bundle_id_is_the_process_name(monkeypatch):
    monkeypatch.setattr(w, "process_name", lambda pid: "notepad.exe")
    assert _front().bundle_id(9) == "notepad.exe"


def test_app_name_prefers_the_caption(monkeypatch):
    monkeypatch.setattr(w, "main_window", lambda pid: 0x1000)
    monkeypatch.setattr(w, "window_title", lambda hwnd: "Untitled - Notepad")
    monkeypatch.setattr(w, "process_name", lambda pid: "notepad.exe")
    assert _front().app_name(9) == "Untitled - Notepad"


def test_app_name_falls_back_to_the_process(monkeypatch):
    monkeypatch.setattr(w, "main_window", lambda pid: 0x1000)
    monkeypatch.setattr(w, "window_title", lambda hwnd: None)
    monkeypatch.setattr(w, "process_name", lambda pid: "notepad.exe")
    assert _front().app_name(9) == "notepad.exe"


def test_app_name_strips_and_caps(monkeypatch):
    monkeypatch.setattr(w, "main_window", lambda pid: 0x1000)
    monkeypatch.setattr(w, "window_title", lambda hwnd: "x" * 80)
    monkeypatch.setattr(w, "process_name", lambda pid: "notepad.exe")
    assert _front().app_name(9) == "x" * 60


# ---------------------------------------------------------------- bring_to_front
def test_bring_to_front_says_activate_when_the_light_ask_lands(monkeypatch):
    state = {"front": 1}

    def bwin(hwnd, attach):
        if not attach:
            state["front"] = 9
        return not attach

    monkeypatch.setattr(w, "foreground_pid", lambda: state["front"])
    monkeypatch.setattr(w, "main_window", lambda pid: 0xB)
    monkeypatch.setattr(w, "bring_window_front", bwin)
    assert bring_to_front(_front(), 9, sleep=lambda s: None) == "activate"
    assert state["front"] == 9


def test_bring_to_front_falls_back_to_escalation(monkeypatch):
    state = {"front": 1}

    def bwin(hwnd, attach):
        if attach:
            state["front"] = 9
            return True
        return False  # the light ask is refused

    monkeypatch.setattr(w, "foreground_pid", lambda: state["front"])
    monkeypatch.setattr(w, "main_window", lambda pid: 0xB)
    monkeypatch.setattr(w, "bring_window_front", bwin)
    assert bring_to_front(_front(), 9, sleep=lambda s: None) == "open"


def test_bring_to_front_fails_closed_when_neither_lands(monkeypatch):
    state = {"front": 1}
    monkeypatch.setattr(w, "foreground_pid", lambda: state["front"])
    monkeypatch.setattr(w, "main_window", lambda pid: 0xB)
    monkeypatch.setattr(w, "bring_window_front", lambda hwnd, attach: False)
    assert bring_to_front(_front(), 9, sleep=lambda s: None) is None


# ------------------------------------------------ the _win32 helper logic
def test_main_window_prefers_a_caption(monkeypatch):
    monkeypatch.setattr(
        w,
        "_top_level_windows",
        lambda: [(0xA, 7, ""), (0xB, 7, "Doc 1.docx"), (0xC, 9, "Other")],
    )
    assert w.main_window(7) == 0xB
    assert w.main_window(9) == 0xC
    assert w.main_window(11) is None


def test_main_window_accepts_an_uncaptioned_window(monkeypatch):
    monkeypatch.setattr(w, "_top_level_windows", lambda: [(0xA, 7, "")])
    assert w.main_window(7) == 0xA


def test_main_window_is_none_when_the_process_is_gone(monkeypatch):
    monkeypatch.setattr(w, "_top_level_windows", lambda: [(0xA, 7, "Doc")])
    assert w.main_window(9) is None


def test_is_window_ready_is_false_when_no_window(monkeypatch):
    monkeypatch.setattr(w, "main_window", lambda pid: None)
    assert w.is_window_ready(7) is False

