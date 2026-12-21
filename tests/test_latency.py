"""What each model cost on this computer, kept between runs.

The ledger is a hint the next run uses to pick a model that can answer in
time. It holds model names and two timings, nothing else, and a ledger that
cannot be read or written never stops a run.
"""

from __future__ import annotations

import json

from freefall.latency import LatencyLedger


def test_a_model_that_was_measured_is_known(tmp_path):
    ledger = LatencyLedger(tmp_path / "latency.json")
    assert not ledger.known("openai:gpt-6-luna")

    ledger.record("openai:gpt-6-luna", 1.5, 4.0)

    assert ledger.known("openai:gpt-6-luna")
    assert ledger.first_token("openai:gpt-6-luna") == 1.5
    assert ledger.total("openai:gpt-6-luna") == 4.0


def test_the_ledger_is_read_back_from_the_file(tmp_path):
    path = tmp_path / "latency.json"
    LatencyLedger(path).record("openai:gpt-6-luna", 1.5, 4.0)

    again = LatencyLedger(path)

    assert again.known("openai:gpt-6-luna")
    assert again.first_token("openai:gpt-6-luna") == 1.5


def test_the_median_is_used_not_the_last_value(tmp_path):
    """One slow afternoon must not make a model look slow forever."""
    ledger = LatencyLedger(tmp_path / "latency.json")
    for first in (1.0, 1.1, 1.2, 30.0):
        ledger.record("openai:gpt-6-luna", first, first + 1)

    assert ledger.first_token("openai:gpt-6-luna") == 1.15


def test_a_model_nobody_measured_has_no_time(tmp_path):
    ledger = LatencyLedger(tmp_path / "latency.json")

    assert ledger.first_token("openai:gpt-6-luna") is None
    assert ledger.total("openai:gpt-6-luna") is None


def test_only_the_last_few_samples_are_kept(tmp_path):
    path = tmp_path / "latency.json"
    ledger = LatencyLedger(path)
    for i in range(40):
        ledger.record("openai:gpt-6-luna", float(i), float(i))

    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["specs"]["openai:gpt-6-luna"]) <= 20


def test_a_corrupt_file_is_ignored_rather_than_fatal(tmp_path):
    path = tmp_path / "latency.json"
    path.write_text("{not json", encoding="utf-8")

    ledger = LatencyLedger(path)

    assert not ledger.known("openai:gpt-6-luna")
    ledger.record("openai:gpt-6-luna", 1.0, 2.0)
    assert LatencyLedger(path).known("openai:gpt-6-luna")


def test_a_file_that_is_not_an_object_is_ignored(tmp_path):
    path = tmp_path / "latency.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")

    assert not LatencyLedger(path).known("openai:gpt-6-luna")


def test_a_nonsense_sample_is_not_stored(tmp_path):
    ledger = LatencyLedger(tmp_path / "latency.json")

    ledger.record("openai:gpt-6-luna", -1.0, 2.0)
    ledger.record("", 1.0, 2.0)

    assert not ledger.known("openai:gpt-6-luna")
    assert not ledger.known("")


def test_the_folder_is_created_when_it_is_missing(tmp_path):
    ledger = LatencyLedger(tmp_path / "deep" / "latency.json")

    ledger.record("openai:gpt-6-luna", 1.0, 2.0)

    assert (tmp_path / "deep" / "latency.json").exists()


def test_the_models_are_listed_fastest_first(tmp_path):
    ledger = LatencyLedger(tmp_path / "latency.json")
    ledger.record("slow:model", 30.0, 40.0)
    ledger.record("quick:model", 1.0, 2.0)

    assert ledger.specs() == ["quick:model", "slow:model"]


def test_the_ledger_lives_in_the_data_folder(tmp_path):
    ledger = LatencyLedger.in_data_dir(tmp_path)

    ledger.record("openai:gpt-6-luna", 1.0, 2.0)

    assert (tmp_path / "latency.json").exists()
