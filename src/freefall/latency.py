"""What each model costs on this computer, remembered between runs.

A local CPU-only vision model can need minutes for one reply while a hosted
one answers in seconds. Which is which depends on the machine, the model and
the screenshot, so Freefall measures it: the time to the first token of every
planner call is kept here, per model, and the next run uses it.

The file is one small JSON object in the data folder
(`~/.freefall/latency.json`). It holds model names and two timings, nothing
else. A ledger that cannot be read or written never stops a run: the worst
case is that the next run knows nothing and measures again.
"""

from __future__ import annotations

import json
import os
import statistics
import tempfile
from pathlib import Path

LATENCY_FILE = "latency.json"
VERSION = 1
MAX_SAMPLES = 20  # per model, so one slow morning does not dominate the median


class LatencyLedger:
    """Median first-token and total time per model spec, in one JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._samples: dict[str, list[list[float]]] = {}
        self._load()

    @classmethod
    def in_data_dir(cls, data_dir: str | Path) -> "LatencyLedger":
        """The ledger in Freefall's own data folder."""
        return cls(Path(data_dir).expanduser() / LATENCY_FILE)

    # ---- reading -------------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        specs = data.get("specs")
        if not isinstance(specs, dict):
            return
        for spec, rows in specs.items():
            if not isinstance(spec, str) or not isinstance(rows, list):
                continue
            clean: list[list[float]] = []
            for row in rows:
                if (
                    isinstance(row, list)
                    and len(row) == 2
                    and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in row)
                ):
                    clean.append([float(row[0]), float(row[1])])
            if clean:
                self._samples[spec] = clean[-MAX_SAMPLES:]

    def known(self, spec: str) -> bool:
        """True when this model has been measured at least once."""
        return bool(self._samples.get(spec))

    def first_token(self, spec: str) -> float | None:
        """Median seconds to the first token, or None when never measured."""
        return self._median(spec, 0)

    def total(self, spec: str) -> float | None:
        """Median seconds for the whole call, or None when never measured."""
        return self._median(spec, 1)

    def _median(self, spec: str, index: int) -> float | None:
        rows = self._samples.get(spec)
        if not rows:
            return None
        values = [row[index] for row in rows]
        return float(statistics.median(values)) if values else None

    def specs(self) -> list[str]:
        """Every model with a measurement, fastest first-token first."""
        return sorted(self._samples, key=lambda spec: (self.first_token(spec) is None, self.first_token(spec) or 0.0, spec))

    # ---- writing -------------------------------------------------------
    def record(self, spec: str, first_token_s: float, total_s: float) -> None:
        """Remember one call. Cheap enough to do on every planner turn."""
        if not spec or first_token_s < 0 or total_s < 0:
            return
        rows = self._samples.setdefault(spec, [])
        rows.append([float(first_token_s), float(total_s)])
        del rows[:-MAX_SAMPLES]
        self._save()

    def _save(self) -> None:
        """Write the file whole, or leave it as it was.

        The file is a hint, not a record of truth: a run that cannot write it
        still runs, it just measures again next time.
        """
        payload = {"version": VERSION, "specs": self._samples}
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".latency-", suffix=".tmp")
            with os.fdopen(handle, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp, self.path)
            tmp = None
        except OSError:
            pass
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
