"""A planner that gives up on a slow model and answers from the next one.

The brain asks one model for a reply. On a slow computer a local vision
model can take minutes for its first token, while the run's own time limit
(`max_seconds`) is only checked between turns, so one slow call can spend
the whole budget and still leave the user waiting.

A chain fixes that in three parts:

- every call is bounded by a deadline, so a slow model cannot hang the
  turn. The timeout becomes an ordinary provider error, which the brain
  already knows how to retry;
- when a model is too slow or fails, the next model the user configured
  answers instead;
- which model answers is decided by measurement, not by guesswork: a model
  already known to be too slow for the budget is not asked at all.

Only models the user named are ever used: the configured planner and the
`provider_fallbacks` next to it, in the user's own config or environment (a
cloned repo's config may not add any: it would send the screen to another
company, config.CWD_CONFIG_UNTRUSTED). A planner on this computer keeps
its fallbacks on this computer too (public #1220). A model that has already
produced text is never swapped for another one: the lines the brain already
ran belong to that model's plan.
"""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Callable, Sequence

from ..config import Config, split_spec
from ..latency import LatencyLedger
from .base import Frame, Message, Provider, ProviderError, ToolSpec, blip_delay

__all__ = ["ChainedProvider", "build_chain"]

# A timeout is a blip like any other: the server was too slow to answer.
# 504 is in BLIP_STATUS, so the brain waits a moment and plans the turn once
# more (only while nothing of it has run).
TIMEOUT_STATUS = 504


class ChainedProvider:
    """Several models in order; the first one that answers wins.

    `plan` is a list of `(spec, provider)` pairs and `timeouts` the
    deadline for each of them (0: no deadline of its own). The spec is the
    key the latency ledger knows the model by ("ollama:qwen3-vl:8b"); the
    provider is the adapter that talks to it.
    """

    def __init__(
        self,
        plan: Sequence[tuple[str, Provider]],
        *,
        timeouts: Sequence[float] | None = None,
        ledger: LatencyLedger | None = None,
        coordinate_space: str = "pixels",
    ) -> None:
        if not plan:
            raise ValueError("a chain needs at least one model")
        self._plan = list(plan)
        self._timeouts = list(timeouts) if timeouts is not None else [0.0] * len(self._plan)
        self._ledger = ledger
        self._active_spec, self._active = self._plan[0]
        # Models that already blew the deadline in this run: asking them
        # again would spend the same budget on the same slow answer.
        self._timed_out: set[str] = set()
        # Why each of them gave up, so a later call that finds every model
        # skipped still reports the real reason instead of a bare "no model
        # could answer".
        self._errors: dict[str, Exception] = {}
        # Why a model was left out, in plain words, for the run to print.
        self.notes: list[str] = []
        # What the brain reads off a provider. The protocol wants plain
        # attributes, and they follow the model that is answering now.
        self.name = getattr(self._active, "name", self._active_spec)
        self.supports_images = bool(getattr(self._active, "supports_images", True))
        self.supports_audio_in = bool(getattr(self._active, "supports_audio_in", False))
        self.coordinate_space = coordinate_space

    @property
    def spec(self) -> str:
        """The spec of the model that is answering now."""
        return self._active_spec

    @property
    def specs(self) -> list[str]:
        """The specs in the chain, in the order they are tried."""
        return [spec for spec, _ in self._plan]

    @property
    def timeouts(self) -> list[float]:
        """The deadline for each model in the chain (0: none of its own)."""
        return list(self._timeouts)

    @property
    def timing(self):
        """The timing of the model that is answering now, for the run's table.

        Adapters replace their own `timing` on every call, so this reads
        through to the active one rather than copying it once.
        """
        return getattr(self._active, "timing", None)

    def _activate(self, index: int) -> None:
        spec, provider = self._plan[index]
        self._active_spec, self._active = spec, provider
        self.name = getattr(provider, "name", spec)
        self.supports_images = bool(getattr(provider, "supports_images", True))
        self.supports_audio_in = bool(getattr(provider, "supports_audio_in", False))

    # ---- answering -----------------------------------------------------
    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        """Yield the reply of the first model that answers.

        A model that fails before it says anything hands over to the next
        one. A model that fails after it has said something does not: its
        lines are already part of the plan the brain is running, and another
        model's lines would be a different plan for the same screen.
        """
        last: Exception | None = None
        for index, (spec, provider) in enumerate(self._plan):
            if spec in self._timed_out:
                continue
            self._activate(index)
            started = time.monotonic()
            first_at: float | None = None
            try:
                async for chunk in self._bounded(index, provider, messages, images, tools, max_tokens):
                    if first_at is None:
                        first_at = time.monotonic()
                    yield chunk
            except Exception as exc:
                if first_at is not None:
                    raise  # its plan is already running: do not mix in another model's
                if not self._retryable(exc):
                    raise
                last = exc
                self._errors[spec] = exc
                continue
            else:
                self._record(spec, first_at - started if first_at is not None else 0.0, time.monotonic() - started)
                return
        raise last or self._last_error() or ProviderError("no model could answer")

    def _last_error(self) -> Exception | None:
        """The error of the model that gave up last, if one did."""
        for spec, _ in reversed(self._plan):
            if spec in self._errors:
                return self._errors[spec]
        return None

    def _retryable(self, exc: Exception) -> bool:
        """True when another model might do better than this one.

        A blip (busy, rate limited, dropped connection), a connection that
        never came up and our own timeout are worth trying again elsewhere.
        A refused key, a missing model or a malformed request would fail the
        same way everywhere, so that error goes up and the user is told what
        to fix.
        """
        return blip_delay(exc) is not None

    async def _bounded(
        self,
        index: int,
        provider: Provider,
        messages: list[Message],
        images: Sequence[Frame],
        tools: Sequence[ToolSpec],
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """One model's reply, cut off at the deadline.

        The deadline covers the whole call, not each chunk: a model that
        keeps trickling tokens must not be able to hold the turn open
        forever either.
        """
        timeout_s = self._timeouts[index] if index < len(self._timeouts) else 0.0
        if timeout_s <= 0:
            async for chunk in provider.stream(messages, images=images, tools=tools, max_tokens=max_tokens):
                yield chunk
            return

        inner = provider.stream(messages, images=images, tools=tools, max_tokens=max_tokens)
        sender = inner.__aiter__() if hasattr(inner, "__aiter__") else inner
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._timeout(provider, timeout_s)
                try:
                    # asyncio.timeout, not wait_for: on 3.11 a cancel that lands
                    # in the same loop step as a wait_for result is dropped, and
                    # a brain-cancelling turn would hang on it.
                    async with asyncio.timeout(remaining):
                        chunk = await sender.__anext__()
                except StopAsyncIteration:
                    return
                except TimeoutError:
                    raise self._timeout(provider, timeout_s) from None
                yield chunk
        finally:
            aclose = getattr(inner, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass

    def _timeout(self, provider: Provider, timeout_s: float) -> ProviderError:
        name = getattr(provider, "name", "the model")
        self._timed_out.add(self._active_spec)
        self.notes.append(f"{name} did not answer within {timeout_s:g}s")
        error = ProviderError(f"{name} did not answer within {timeout_s:g}s", status=TIMEOUT_STATUS)
        self._errors[self._active_spec] = error
        return error

    def _record(self, spec: str, first_token_s: float, total_s: float) -> None:
        """Remember what this model cost, so the next run can use it."""
        if self._ledger is not None:
            self._ledger.record(spec, first_token_s, total_s)


def build_chain(
    spec: str,
    cfg: Config,
    *,
    ledger: LatencyLedger | None = None,
    restrict_fallbacks: bool = False,
    make_provider: Callable[[str, Config], Provider] | None = None,
) -> ChainedProvider:
    """The planner the brain runs with: the configured model, and the
    fallbacks the user configured next to it.

    `restrict_fallbacks` is set on the caller-facing server: there a client
    may be limited to a few providers, so a fallback only counts when that
    client is allowed to reach it. The CLI is the user's own machine and
    trusts their whole fallback list.

    `make_provider` is how each spec turns into a provider. It defaults to
    the registry, but the CLI and server pass their own lookup so a test
    (or a build step) that swaps that lookup for a fake keeps working.

    The models are the ones the user named, in their order. A model already
    measured to be too slow for the budget is left out: it could not answer
    in time anyway, and asking it would spend the budget on a model that
    cannot use it.

    Every model in the chain writes its reply in the same grid. The brain
    reads the grid once, when it starts, and parses every reply in it, so a
    fallback that writes pixels while the planner writes a 0-1000 grid would
    send clicks to the wrong place.
    """
    from ..safety.egress import allowed, is_local
    make = make_provider
    if make is None:
        from . import get_provider  # the registry imports this package

        make = get_provider

    primary = make(spec, cfg)
    plan: list[tuple[str, Provider]] = [(spec, primary)]
    notes: list[str] = []

    for fallback in cfg.provider_fallbacks:
        vendor, model = split_spec(fallback)
        if not model:
            notes.append(f"{fallback} skipped: a fallback needs a model, e.g. {vendor}:<model>")
            continue
        if is_local("provider", spec, cfg) and not is_local("provider", fallback, cfg):
            notes.append(f"{fallback} skipped: {spec} runs on this computer, so its fallbacks stay here too")
            continue
        if restrict_fallbacks and not allowed("provider", fallback, cfg):
            notes.append(
                f"{fallback} skipped: the server only offers providers you may use, "
                "and this one is not among them (add it to allowed_providers)"
            )
            continue
        try:
            provider = make(fallback, cfg)
        except Exception as exc:  # a typo in the config must not stop the run
            notes.append(f"{fallback} skipped: {exc}")
            continue
        plan.append((fallback, provider))

    # The budget a model has to answer in: the per-call limit the user set,
    # else the run's own time limit, which is what a turn may take anyway.
    budget = cfg.provider_timeout_s if cfg.provider_timeout_s > 0 else cfg.max_seconds

    space = _space(primary, cfg)
    kept: list[tuple[str, Provider]] = []
    for fallback_spec, provider in plan:
        if _space(provider, cfg) != space:
            notes.append(f"{fallback_spec} skipped: it writes a different grid than {spec}")
            continue
        if not getattr(provider, "supports_images", True) and getattr(primary, "supports_images", True):
            notes.append(f"{fallback_spec} skipped: it cannot see the screen")
            continue
        kept.append((fallback_spec, provider))

    if ledger is not None:
        kept, slow = _without_slow(kept, ledger, budget)
        notes.extend(slow)

    timeouts = _timeouts(kept, cfg)
    chain = ChainedProvider(kept, timeouts=timeouts, ledger=ledger, coordinate_space=space)
    chain.notes.extend(notes)
    return chain


def _timeouts(plan: list[tuple[str, Provider]], cfg: Config) -> list[float]:
    """The deadline for each model in the chain.

    With one model there is nothing to fall back to, so the call is left
    alone: a slow model on this computer may legitimately need minutes
    (public #1225), and the run's own limit still ends the run.

    With fallbacks, the run's time budget is shared between them, so the
    first model cannot use it all and leave the next one nothing.
    """
    if cfg.provider_timeout_s > 0:
        return [cfg.provider_timeout_s] * len(plan)
    if len(plan) < 2:
        return [0.0] * len(plan)
    share = cfg.max_seconds / len(plan)
    return [share] * len(plan)


def _space(provider: Provider, cfg: Config) -> str:
    """The grid this provider's reply is written in, under the user's setting."""
    from ..commands import coordinate_space

    return coordinate_space(provider, cfg.coordinate_space)


def _without_slow(
    plan: list[tuple[str, Provider]],
    ledger: LatencyLedger,
    budget: float,
) -> tuple[list[tuple[str, Provider]], list[str]]:
    """Leave out the models already measured to be too slow for the budget.

    A model that answered in 300 s when the call may take 60 s cannot
    answer in time; asking it anyway only spends the budget on a model that
    cannot use it. The user's own first choice is only left out when another
    model has been measured to answer in time, so a run never ends up with
    no model at all.
    """
    if len(plan) < 2:
        return plan, []
    slow = {spec for spec, _ in plan if _too_slow(ledger, spec, budget)}
    if not slow:
        return plan, []
    if not any(spec not in slow and _fits(ledger, spec, budget) for spec, _ in plan):
        return plan, []  # nothing is known to be quicker: keep them all
    kept = [(spec, provider) for spec, provider in plan if spec not in slow]
    notes = [
        f"{spec} skipped: it took {ledger.first_token(spec):g}s to answer, over the {budget:g}s budget"
        for spec, _ in plan
        if spec in slow
    ]
    return kept, notes


def _too_slow(ledger: LatencyLedger, spec: str, budget: float) -> bool:
    first = ledger.first_token(spec)
    return first is not None and first > budget


def _fits(ledger: LatencyLedger, spec: str, budget: float) -> bool:
    """True when this model is known to answer inside the budget."""
    first = ledger.first_token(spec)
    return first is not None and first <= budget
