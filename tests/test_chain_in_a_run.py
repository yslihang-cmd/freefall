"""The chain inside a real run: a slow model must not end the turn.

These tests run the brain the way the CLI does, with the chain as its
planner, and check that a model which cannot answer in time hands over to
the next one instead of leaving the user waiting.
"""

from __future__ import annotations

import asyncio

import pytest

from freefall.act.ax import AXElement
from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.base import Message, ProviderError, StreamTiming
from freefall.providers.chain import ChainedProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


class Slow:
    """A planner that takes far too long to answer."""

    supports_images = True
    supports_audio_in = False

    def __init__(self, name: str, delay_s: float = 5.0):
        self.name = name
        self.delay_s = delay_s
        self.timing = StreamTiming()
        self.calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        self.timing = StreamTiming()
        await asyncio.sleep(self.delay_s)
        self.timing.mark_token()
        yield "done \"ok\"\n"
        self.timing.mark_done()


class Quick:
    """A planner that answers at once."""

    supports_images = True
    supports_audio_in = False

    def __init__(self, name: str = "quick:model", text: str = 'done "ok"\n'):
        self.name = name
        self.text = text
        self.timing = StreamTiming()
        self.calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        self.timing = StreamTiming()
        self.timing.mark_token()
        yield self.text
        self.timing.mark_done()


def run_brain(provider, max_turns: int = 3):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    gate = SafetyGate(FakeDecider({"risk": 0, "step_done": 0.9}))
    # A gate without a platform takes the brain's own OS, which is what the
    # brain does when nothing names one (tests/conftest.py).
    brain = Brain(
        provider=provider,
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=gate,
        clock=clock,
        killswitch=ks,
        config=BrainConfig(max_turns=max_turns, dry_run=True),
        printer=lambda msg: None,
    )
    return brain.run("do the thing")


def test_a_slow_planner_hands_over_and_the_turn_finishes():
    slow = Slow("slow:model", delay_s=5.0)
    quick = Quick()
    chain = ChainedProvider([("slow:model", slow), ("quick:model", quick)], timeouts=[0.2, 5.0])

    result = asyncio.run(run_brain(chain))

    assert result.status != "error", f"the run failed instead of handing over: {result.error}"
    assert quick.calls == 1, "the quick model answered"


def test_the_run_ends_quickly_rather_than_waiting_for_the_slow_model():
    """The point of the deadline: the user is not left waiting for minutes."""
    slow = Slow("slow:model", delay_s=30.0)
    quick = Quick()
    chain = ChainedProvider([("slow:model", slow), ("quick:model", quick)], timeouts=[0.2, 5.0])

    loop = asyncio.get_event_loop_policy().new_event_loop()
    try:
        started = loop.time()
        result = loop.run_until_complete(run_brain(chain))
        elapsed = loop.time() - started
    finally:
        loop.close()

    assert result.status != "error"
    assert elapsed < 10.0, f"the run waited {elapsed:.1f}s for the slow model"


def test_a_slow_planner_alone_still_fails_the_turn():
    """With nothing to fall back to, the turn reports the failure."""
    slow = Slow("slow:model", delay_s=5.0)
    chain = ChainedProvider([("slow:model", slow)], timeouts=[0.2])

    result = asyncio.run(run_brain(chain))

    assert result.status == "error"
    assert "did not answer" in (result.error or "")
