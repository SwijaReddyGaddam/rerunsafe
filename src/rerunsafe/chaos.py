"""Chaos harness: random schedules of loads, reruns and backfills must converge to a clean rebuild.

Each seed drives ``load_partition`` through a simulated calendar. Landing files are revealed one day
at a time (the ``now`` of every load is the end of the simulated day), and each day runs the daily
job's loads, reruns of arbitrary old partitions, overlapping backfill ranges and stale reruns, all
shuffled into one out-of-order queue. A stale rerun passes a ``now`` earlier than data already
loaded, as a replayed or queued run would, and is only aimed at partitions whose horizon is still
open, because those are the ones the daily job reloads later. A load can be failed between its
DELETE and its COMMIT; the schedule then retries it, as a Dagster retry policy would. After every
injected failure the whole ``installs`` table and the ledger must be exactly as they were before
the attempt. After the last day, the ``installs`` table must hash the same as a table built from
scratch with the same lookback.

What this does and does not show: the daily job reloads each partition on the day its horizon
closes, so convergence of the end state leans on that load. The harness checks that nothing done
in between (reruns, stale runs, overlapping backfills, failed loads) damages other partitions or
survives that closing load. A stale run against a partition whose horizon has already closed is not
repaired by the daily job; it needs a rerun or backfill with the current time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np

from rerunsafe.jobs import daily_event_dates
from rerunsafe.landing import end_of_day, event_date_range
from rerunsafe.load import FAULT_STAGES, load_partition
from rerunsafe.store import connect, table_hash

FAILURE_PROBABILITY = 0.2
MAX_INJECTED_PER_LOAD = 4
STALE_RERUN_PROBABILITY = 0.4


class InjectedFailure(RuntimeError):
    """Raised inside a load to simulate a crash between DELETE and COMMIT."""


@dataclass
class SeedResult:
    seed: int
    loads: int = 0
    injected_failures: int = 0
    retries: int = 0
    stale_runs: int = 0
    atomicity_violations: int = 0
    final_hash: str = ""
    clean_hash: str = ""
    diverged: bool = False
    notes: list[str] = field(default_factory=list)


def _ledger_rows(con) -> int:
    return con.execute("SELECT count(*) FROM _load_ledger").fetchone()[0]


def _warehouse_state(con) -> tuple[str, int]:
    """The whole ``installs`` table (as a hash) and the number of ledger rows."""
    return table_hash(con), _ledger_rows(con)


def _attempt_until_success(con, landing, event_date, lookback_days, now, rng, result) -> None:
    injected_here = 0
    while True:
        inject = injected_here < MAX_INJECTED_PER_LOAD and rng.random() < FAILURE_PROBABILITY
        stage = FAULT_STAGES[int(rng.integers(len(FAULT_STAGES)))]
        before = _warehouse_state(con) if inject else None

        def fault(name: str, inject=inject, stage=stage) -> None:
            if inject and name == stage:
                raise InjectedFailure(stage)

        try:
            load_partition(con, landing, event_date, lookback_days, now, fault=fault)
        except InjectedFailure:
            injected_here += 1
            result.injected_failures += 1
            result.retries += 1
            if _warehouse_state(con) != before:
                result.atomicity_violations += 1
                result.notes.append(f"{event_date}: table or ledger changed by a failed load")
            continue
        result.loads += 1
        return


def run_schedule(landing: Path, seed: int, lookback_days: int) -> SeedResult:
    """Run one seeded schedule and compare its final table with a clean rebuild."""
    span = event_date_range(landing)
    if span is None:
        raise ValueError(f"no landed files under {landing}")
    first_event, last_event = span
    rng = np.random.default_rng(seed)
    result = SeedResult(seed)
    con = connect()
    final_day = last_event + timedelta(days=lookback_days)
    day = first_event + timedelta(days=1)
    while day <= final_day:
        now = end_of_day(day)
        queue = [(d, now) for d in daily_event_dates(day, lookback_days, first_event)]
        newest = min(day - timedelta(days=1), last_event)
        span_days = (newest - first_event).days + 1
        for _ in range(int(rng.poisson(1.5))):  # reruns of arbitrary old partitions
            queue.append((first_event + timedelta(days=int(rng.integers(span_days))), now))
        for _ in range(int(rng.integers(0, 3))):  # backfill ranges, which overlap each other
            lo = int(rng.integers(span_days))
            hi = min(span_days - 1, lo + int(rng.integers(0, 8)))
            queue.extend((first_event + timedelta(days=i), now) for i in range(lo, hi + 1))
        open_dates = [
            d
            for d in (first_event + timedelta(days=i) for i in range(span_days))
            if d + timedelta(days=lookback_days) > day
        ]
        if open_dates and rng.random() < STALE_RERUN_PROBABILITY:
            target = open_dates[int(rng.integers(len(open_dates)))]
            stale_day = target + timedelta(days=int(rng.integers((day - target).days)))
            queue.append((target, end_of_day(stale_day)))
            result.stale_runs += 1
        for index in rng.permutation(len(queue)):
            event_date, load_now = queue[index]
            _attempt_until_success(con, landing, event_date, lookback_days, load_now, rng, result)
        day += timedelta(days=1)

    result.final_hash = table_hash(con)
    clean = connect()
    final_now = end_of_day(final_day)
    for i in range((last_event - first_event).days + 1):
        load_partition(clean, landing, first_event + timedelta(days=i), lookback_days, final_now)
    result.clean_hash = table_hash(clean)
    result.diverged = result.final_hash != result.clean_hash
    con.close()
    clean.close()
    return result


def run_chaos(landing: Path, seeds: int, lookback_days: int, out: Path | None = None) -> dict:
    """Run ``seeds`` schedules (seeds 0..n-1); write the convergence report if ``out`` is set."""
    results = [run_schedule(Path(landing), seed, lookback_days) for seed in range(seeds)]
    summary = {
        "schedules": len(results),
        "lookback_days": lookback_days,
        "loads": sum(r.loads for r in results),
        "injected_failures": sum(r.injected_failures for r in results),
        "retries": sum(r.retries for r in results),
        "stale_runs": sum(r.stale_runs for r in results),
        "atomicity_violations": sum(r.atomicity_violations for r in results),
        "divergences": sum(r.diverged for r in results),
        "seeds": [asdict(r) for r in results],
    }
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
