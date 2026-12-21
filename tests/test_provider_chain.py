"""The planner chain: a slow model must not hang the turn.

A local CPU-only vision model can take minutes for its first token. The
brain checks the run's own time limit between turns, so one slow call can
outlast the whole budget. These tests cover the three parts that fix it:
the deadline on one call, the handover to the next model, and the choice
of model by what it actually measured here.
"""

from __future__ import annotations

import asyncio

import pytest

import httpx

from freefall.config import Config
from freefall.latency import LatencyLedger
from freefall.providers.base import Message, Provider, ProviderError, StreamTiming
from freefall.providers.chain import ChainedProvider, build_chain


class Slow:
    """A provider that answers after a delay, or not at all."""

    supports_images = True
    supports_audio_in = False

    def __init__(self, name: str, delay_s: float = 0.0, text: str = "ok\n", error: Exception | None = None):
        self.name = name
        self.delay_s = delay_s
        self.text = text
        self.error = error
        self.timing = StreamTiming()
        self.calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        self.timing = StreamTiming()
        if self.error is not None:
            raise self.error
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        self.timing.mark_token()
        yield self.text
        self.timing.mark_done()


def collect(provider, **kwargs) -> str:
    async def run():
        out = []
        async for chunk in provider.stream([Message("user", "hi")], **kwargs):
            out.append(chunk)
        return "".join(out)

    return asyncio.run(run())


# ---- the deadline on one call ------------------------------------------
def test_a_call_that_takes_too_long_is_given_up_on():
    slow = Slow("slow:model", delay_s=5.0)
    chain = ChainedProvider([("slow:model", slow)], timeouts=[0.2])

    with pytest.raises(ProviderError) as excinfo:
        collect(chain)

    assert "did not answer" in str(excinfo.value)
    assert excinfo.value.status == 504, "a timeout is a blip the brain may retry"


def test_a_model_that_answers_in_time_is_left_alone():
    quick = Slow("quick:model", delay_s=0.01, text="done\n")
    chain = ChainedProvider([("quick:model", quick)], timeouts=[5.0])

    assert collect(chain) == "done\n"


def test_a_model_that_never_answers_is_given_up_on_rather_than_hanging():
    class Never:
        supports_images = True
        supports_audio_in = False
        name = "never:model"

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            await asyncio.sleep(3600)
            yield "never\n"  # pragma: no cover - the sleep ends the test first

    chain = ChainedProvider([("never:model", Never())], timeouts=[0.2])

    with pytest.raises(ProviderError):
        collect(chain)


def test_no_deadline_leaves_the_call_alone():
    slow = Slow("slow:model", delay_s=0.05, text="ok\n")
    chain = ChainedProvider([("slow:model", slow)], timeouts=[0.0])

    assert collect(chain) == "ok\n"


# ---- handover to the next model ----------------------------------------
def test_a_model_that_fails_hands_over_to_the_next_one():
    broken = Slow("broken:model", error=ProviderError("HTTP 503 from host: busy", status=503))
    good = Slow("good:model", text="done\n")
    chain = ChainedProvider([("broken:model", broken), ("good:model", good)], timeouts=[5.0, 5.0])

    assert collect(chain) == "done\n"
    assert broken.calls == 1 and good.calls == 1


def test_a_model_that_times_out_hands_over_to_the_next_one():
    slow = Slow("slow:model", delay_s=5.0)
    good = Slow("good:model", text="done\n")
    chain = ChainedProvider([("slow:model", slow), ("good:model", good)], timeouts=[0.2, 5.0])

    assert collect(chain) == "done\n"
    assert good.calls == 1


def test_a_model_that_times_out_is_not_asked_again_in_the_same_run():
    slow = Slow("slow:model", delay_s=5.0)
    good = Slow("good:model", text="done\n")
    chain = ChainedProvider([("slow:model", slow), ("good:model", good)], timeouts=[0.2, 5.0])

    assert collect(chain) == "done\n"
    assert collect(chain) == "done\n"
    assert slow.calls == 1, "a model that already blew the deadline is not asked again"
    assert good.calls == 2


def test_a_reply_that_already_started_is_not_replaced_by_another_model():
    """A model that said something already planned the turn.

    Another model's lines would be a different plan for the same screen, so
    the error goes up instead of the chain quietly switching models.
    """

    class Half:
        supports_images = True
        supports_audio_in = False
        name = "half:model"

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            yield "click 10 10\n"
            raise ProviderError("HTTP 503 from host: busy", status=503)

    other = Slow("other:model", text="done\n")
    chain = ChainedProvider([("half:model", Half()), ("other:model", other)], timeouts=[5.0, 5.0])

    with pytest.raises(ProviderError):
        collect(chain)
    assert other.calls == 0, "the second model must not answer for a plan already started"


def test_a_model_whose_server_never_answers_hands_over_to_the_next_one():
    """A server that is not there is worth trying elsewhere."""

    class Down:
        supports_images = True
        supports_audio_in = False
        name = "down:model"

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            raise httpx.ConnectError("connection refused")
            yield ""  # pragma: no cover - the error ends the call

    other = Slow("other:model", text="done\n")
    chain = ChainedProvider([("down:model", Down()), ("other:model", other)], timeouts=[5.0, 5.0])

    assert collect(chain) == "done\n"
    assert other.calls == 1


def test_a_refused_key_is_not_worked_around():
    """A wrong key fails the same way everywhere, so it is reported."""
    refused = Slow("primary:model", error=ProviderError("no key", status=401))
    other = Slow("other:model", text="done\n")
    chain = ChainedProvider([("primary:model", refused), ("other:model", other)], timeouts=[5.0, 5.0])

    with pytest.raises(ProviderError) as excinfo:
        collect(chain)
    assert excinfo.value.status == 401
    assert other.calls == 0


def test_when_every_model_fails_the_last_error_is_reported():
    first = Slow("a:model", error=ProviderError("HTTP 500", status=500))
    second = Slow("b:model", error=ProviderError("HTTP 502", status=502))
    chain = ChainedProvider([("a:model", first), ("b:model", second)], timeouts=[5.0, 5.0])

    with pytest.raises(ProviderError) as excinfo:
        collect(chain)
    assert excinfo.value.status == 502


# ---- the chain as the brain sees it ------------------------------------
def test_the_chain_reports_the_model_that_is_answering():
    good = Slow("good:model", text="done\n")
    chain = ChainedProvider([("good:model", good)], timeouts=[5.0])

    assert chain.name == "good:model"
    assert chain.supports_images is True
    assert chain.supports_audio_in is False
    assert chain.timing is good.timing, "the run's timing table reads the answering model"


def test_the_chain_names_the_model_that_answered_after_a_handover():
    broken = Slow("broken:model", error=ProviderError("HTTP 503", status=503))
    good = Slow("good:model", text="done\n")
    chain = ChainedProvider([("broken:model", broken), ("good:model", good)], timeouts=[5.0, 5.0])

    collect(chain)
    assert chain.name == "good:model"


# ---- what a model costs, and choosing by it ---------------------------
def test_the_chain_records_what_a_model_cost(tmp_path):
    ledger = LatencyLedger(tmp_path / "latency.json")
    quick = Slow("quick:model", text="done\n")
    chain = ChainedProvider([("quick:model", quick)], timeouts=[5.0], ledger=ledger)

    collect(chain)

    assert ledger.known("quick:model")
    assert ledger.first_token("quick:model") is not None
    assert ledger.total("quick:model") is not None


def test_a_model_measured_to_be_too_slow_is_not_asked(tmp_path):
    """A model that took longer than the budget cannot answer in time."""
    ledger = LatencyLedger(tmp_path / "latency.json")
    ledger.record("openai:gpt-6-luna", 300.0, 320.0)
    ledger.record("openrouter:anthropic/claude-haiku-5.5", 1.0, 2.0)

    cfg = Config(
        provider="openai:gpt-6-luna",
        provider_fallbacks=["openrouter:anthropic/claude-haiku-5.5"],
        max_seconds=60.0,
    )
    chain = build_chain("openai:gpt-6-luna", cfg, ledger=ledger)

    asked = chain.specs
    assert asked == ["openrouter:anthropic/claude-haiku-5.5"], "the model that measured too slow is left out"
    assert any("over the" in note for note in chain.notes)


def test_a_model_measured_to_be_slow_is_kept_when_nothing_else_is_faster(tmp_path):
    """One model that is slow is still better than no model."""
    ledger = LatencyLedger(tmp_path / "latency.json")
    ledger.record("openai:gpt-6-luna", 300.0, 320.0)

    cfg = Config(provider="openai:gpt-6-luna", max_seconds=60.0)
    chain = build_chain("openai:gpt-6-luna", cfg, ledger=ledger)

    assert chain.specs == ["openai:gpt-6-luna"]


def test_an_unmeasured_model_is_asked_first_time(tmp_path):
    """Nobody measured it yet: the first call is how it gets measured."""
    ledger = LatencyLedger(tmp_path / "latency.json")

    cfg = Config(provider="ollama:qwen3-vl:8b", max_seconds=60.0)
    chain = build_chain("ollama:qwen3-vl:8b", cfg, ledger=ledger)

    assert chain.specs == ["ollama:qwen3-vl:8b"]


# ---- the chain as it is built ------------------------------------------
def test_the_fallbacks_are_the_ones_the_user_named():
    cfg = Config(provider="openai:gpt-6-luna", provider_fallbacks=["openrouter:anthropic/claude-haiku-5.5"])

    chain = build_chain("openai:gpt-6-luna", cfg)

    assert chain.specs == [
        "openai:gpt-6-luna",
        "openrouter:anthropic/claude-haiku-5.5",
    ]


def test_a_fallback_without_a_model_is_skipped_with_a_note():
    cfg = Config(provider="openai:gpt-6-luna", provider_fallbacks=["openrouter"])

    chain = build_chain("openai:gpt-6-luna", cfg)

    assert chain.specs == ["openai:gpt-6-luna"]
    assert any("needs a model" in note for note in chain.notes)


def test_a_fallback_in_a_different_grid_is_skipped():
    """The brain reads the grid once, so a fallback must write the same one."""
    cfg = Config(provider="openai:gpt-6-luna", provider_fallbacks=["ollama:qwen3-vl:8b"])

    chain = build_chain("openai:gpt-6-luna", cfg)

    assert chain.specs == ["openai:gpt-6-luna"]
    assert any("different grid" in note for note in chain.notes)


def test_a_local_planner_keeps_its_fallbacks_local():
    """Public #1220: a planner on this computer keeps every job on it."""
    cfg = Config(provider="ollama:qwen3-vl:8b", provider_fallbacks=["openai:gpt-6-luna"])

    chain = build_chain("ollama:qwen3-vl:8b", cfg)

    assert chain.specs == ["ollama:qwen3-vl:8b"]
    assert any("stay here too" in note for note in chain.notes)


def test_the_budget_is_shared_between_the_models_that_may_answer():
    """The first model cannot use the whole budget and leave nothing."""
    cfg = Config(
        provider="openai:gpt-6-luna",
        provider_fallbacks=["openrouter:anthropic/claude-haiku-5.5"],
        max_seconds=120.0,
    )

    chain = build_chain("openai:gpt-6-luna", cfg)

    assert chain.timeouts == [60.0, 60.0]


def test_one_model_alone_is_not_given_a_deadline_of_its_own():
    """A slow model on this computer may legitimately need minutes (#1225)."""
    cfg = Config(provider="ollama:qwen3-vl:8b", max_seconds=120.0)

    chain = build_chain("ollama:qwen3-vl:8b", cfg)

    assert chain.timeouts == [0.0]


def test_the_configured_deadline_is_used_as_it_is():
    cfg = Config(
        provider="openai:gpt-6-luna",
        provider_fallbacks=["openrouter:anthropic/claude-haiku-5.5"],
        provider_timeout_s=25.0,
    )

    chain = build_chain("openai:gpt-6-luna", cfg)

    assert chain.timeouts == [25.0, 25.0]
