from __future__ import annotations

import json
from datetime import date

from rerunsafe import chaos
from rerunsafe.chaos import run_chaos, run_schedule
from rerunsafe.landing import end_of_day
from rerunsafe.load import load_partition


def test_twenty_random_schedules_converge_to_a_clean_rebuild(small_landing):
    summary = run_chaos(small_landing, seeds=20, lookback_days=10)
    assert summary["schedules"] == 20
    assert summary["divergences"] == 0
    assert summary["atomicity_violations"] == 0
    assert summary["injected_failures"] > 20 and summary["retries"] == summary["injected_failures"]
    assert all(s["final_hash"] == s["clean_hash"] and s["final_hash"] for s in summary["seeds"])


def test_schedules_differ_by_seed_but_end_in_the_same_table(small_landing):
    a, b = run_schedule(small_landing, 1, 10), run_schedule(small_landing, 2, 10)
    assert (a.loads, a.injected_failures) != (b.loads, b.injected_failures)
    assert a.final_hash == b.final_hash


def test_the_same_seed_replays_the_same_schedule(small_landing):
    a, b = run_schedule(small_landing, 5, 10), run_schedule(small_landing, 5, 10)
    assert (a.loads, a.injected_failures, a.retries) == (b.loads, b.injected_failures, b.retries)


def test_a_short_lookback_still_converges_to_its_own_clean_rebuild(small_landing):
    summary = run_chaos(small_landing, seeds=5, lookback_days=2)
    assert summary["divergences"] == 0


def test_report_is_written(small_landing, tmp_path):
    out = tmp_path / "reports" / "convergence.json"
    run_chaos(small_landing, seeds=2, lookback_days=10, out=out)
    data = json.loads(out.read_text())
    assert data["schedules"] == 2 and data["divergences"] == 0 and len(data["seeds"]) == 2


def test_schedules_include_stale_reruns_and_still_converge(small_landing):
    summary = run_chaos(small_landing, seeds=6, lookback_days=10)
    assert summary["stale_runs"] > 0
    assert summary["divergences"] == 0 and summary["atomicity_violations"] == 0


def test_a_stale_run_of_an_open_partition_is_overwritten_by_a_later_load(con, small_landing):
    target = date(2026, 1, 3)
    full = load_partition(con, small_landing, target, 10, end_of_day(date(2026, 2, 28)))
    stale = load_partition(con, small_landing, target, 10, end_of_day(target))
    assert stale.content_hash != full.content_hash and stale.row_count < full.row_count
    assert load_partition(
        con, small_landing, target, 10, end_of_day(date(2026, 2, 28))
    ).content_hash == (full.content_hash)


def test_the_atomicity_check_catches_a_load_that_is_not_atomic(small_landing, monkeypatch):
    real = chaos.load_partition

    def leaky(con, landing, event_date, lookback_days, now, *, fault=None):
        # deletes the partition outside any transaction, then fails: the damage survives
        con.execute("DELETE FROM installs WHERE event_date = ?", [event_date])
        if fault is not None:
            for stage in ("after_delete", "after_insert", "after_ledger"):
                fault(stage)
        return real(con, landing, event_date, lookback_days, now)

    monkeypatch.setattr(chaos, "load_partition", leaky)
    summary = run_chaos(small_landing, seeds=3, lookback_days=10)
    assert summary["atomicity_violations"] > 0
