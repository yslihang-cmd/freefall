"""The Windows cold-start launcher (`act/launch`): name resolution, launch, and
the readiness wait. Every OS call is mocked, so this runs on macOS and Linux
too: no app is actually started and no window is ever waited on for real.
"""

from __future__ import annotations

import asyncio
import os
import sys

from freefall.act import launch
from freefall.act.executor import Executor
from freefall.act.launch import OpenResult, make_opener, resolve
from freefall.act.quartz import DryRunBackend
from freefall.clock import SessionClock
from freefall.commands import parse_line


# ---------------------------------------------------------------- resolve
def test_resolve_keeps_an_existing_executable_path(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: p.lower().endswith(".exe"))
    target, image = resolve(r"C:\Program Files\Notepad\nt.exe")
    assert target == r"C:\Program Files\Notepad\nt.exe"
    assert image == "nt.exe"


def test_resolve_finds_an_executable_on_path(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(launch, "_which", lambda n: "C:\\Program Files\\Python\\python.exe" if n.endswith(".exe") else None)
    target, image = resolve("python")
    assert target == "C:\\Program Files\\Python\\python.exe"
    assert image == "python.exe"


def test_resolve_uses_a_start_menu_link(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(launch, "_which", lambda n: None)
    monkeypatch.setattr(launch, "_find_start_menu", lambda n: r"C:\Users\me\AppData\Local\Microsoft\Windows\Start Menu\Programs\Word.lnk")
    target, image = resolve("Word")
    assert target.endswith("Word.lnk")
    assert image == "word.exe"


def test_resolve_last_resort_hands_the_name_to_the_shell(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(launch, "_which", lambda n: None)
    monkeypatch.setattr(launch, "_find_start_menu", lambda n: None)
    target, image = resolve("Notepad")
    assert target == "Notepad"
    assert image == "notepad.exe"


# ---------------------------------------------------------------- launch
def test_launch_reports_a_ready_window(monkeypatch):
    monkeypatch.setattr(launch, "resolve", lambda n: ("X.exe", "x.exe"))
    monkeypatch.setattr(launch, "_start", lambda t, i: 4242)
    monkeypatch.setattr(launch, "wait_ready", lambda pid, image, timeout_s, sleep: True)
    r = launch.launch("X")
    assert isinstance(r, OpenResult)
    assert r.launched and r.ready and r.pid == 4242 and r.status is None


def test_launch_reports_no_ready_window(monkeypatch):
    monkeypatch.setattr(launch, "resolve", lambda n: ("X.exe", "x.exe"))
    monkeypatch.setattr(launch, "_start", lambda t, i: 4242)
    monkeypatch.setattr(launch, "wait_ready", lambda pid, image, timeout_s, sleep: False)
    r = launch.launch("X", timeout_s=5)
    assert r.launched and not r.ready
    assert r.status and "no ready window" in r.status


def test_launch_reports_could_not_find(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(launch, "resolve", lambda n: ("nope", "nope.exe"))
    monkeypatch.setattr(launch, "_start", lambda t, i: None)
    r = launch.launch("nope")
    assert not r.launched and not r.ready
    assert r.status and "could not find" in r.status


def test_make_opener_is_windows_only(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert make_opener() is None
    monkeypatch.setattr(launch.sys, "platform", "win32")
    assert make_opener() is not None


# ------------------------------------------------- the executor's open path
from freefall.commands import Command


def _open_cmd(name: str):
    return Command(verb="open", args={"text": name}, raw=f'open "{name}"')


def test_executor_open_uses_the_opener(monkeypatch):
    calls = []

    def opener(name):
        calls.append(name)
        return OpenResult(name=name, launched=True, pid=123, ready=True, status=None)

    ex = Executor(DryRunBackend(), SessionClock(), live=True, opener=opener)
    res = asyncio.run(ex.execute(_open_cmd("Notepad"), None))
    assert calls == ["Notepad"]
    assert res.opened_app == "Notepad"
    assert res.opened_kind == "app"
    assert res.error is None


def test_executor_open_surfaces_a_readiness_failure(monkeypatch):
    def opener(name):
        return OpenResult(name=name, launched=True, pid=None, ready=False, status='opened "X" but no ready window appeared within 15s')

    ex = Executor(DryRunBackend(), SessionClock(), live=True, opener=opener)
    res = asyncio.run(ex.execute(_open_cmd("X"), None))
    assert res.opened_app == "X"
    assert res.error and "no ready window" in res.error


def test_executor_open_without_an_opener_keeps_the_app_client_error():
    ex = Executor(DryRunBackend(), SessionClock(), live=True, opener=None)
    res = asyncio.run(ex.execute(_open_cmd("Notepad"), None))
    assert res.error == "open needs the Freefall app client"
    assert res.opened_app is None
