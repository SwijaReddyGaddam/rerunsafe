from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
from conftest import START, installs_counts, row, truth_counts, write_landing_file

from rerunsafe.jobs import daily_event_dates, run_backfill, run_daily
from rerunsafe.landing import end_of_day
from rerunsafe.late import reconcile, refresh_late_ledger
from rerunsafe.load import load_partition
from rerunsafe.store import partition_hash, table_hash


def crossing(truth: pl.DataFrame, lookback: int) -> pl.DataFrame:
    return truth.filter(
        pl.col("first_arrival_ts").dt.date() > pl.col("event_date") + pl.duration(days=lookback)
    )


def load_dates(con, landing, truth, lookback, now):
    for day in sorted(truth["event_date"].unique()):
        load_partition(con, landing, day, lookback, now)


def test_late_ledger_holds_exactly_the_truth_rows_that_cross_the_horizon(
    con, small_landing, small_truth, end_now
):
    load_dates(con, small_landing, small_truth, 2, end_now)
    refresh_late_ledger(con, small_landing, 2, end_now)
    expected = crossing(small_truth, 2)
    assert expected.height > 0
    got = {r[0] for r in con.execute("SELECT postback_id FROM late_beyond_horizon").fetchall()}
    assert got == set(expected["postback_id"])
    paid = con.execute("SELECT sum(payout_micros) FROM late_beyond_horizon").fetchone()[0]
    assert paid == expected["payout_micros"].sum()
    in_installs = {r[0] for r in con.execute("SELECT postback_id FROM installs").fetchall()}
    assert not got & in_installs


def test_reconcile_lists_exactly_the_event_dates_with_late_rows(
    con, small_landing, small_truth, end_now
):
    load_dates(con, small_landing, small_truth, 2, end_now)
    refresh_late_ledger(con, small_landing, 2, end_now)
    expected = (
        crossing(small_truth, 2)
        .group_by("event_date")
        .agg(pl.len().alias("n"), pl.col("payout_micros").sum().alias("p"))
    )
    rows = reconcile(con)
    assert [(r.event_date, r.installs_delta, r.payout_delta_micros) for r in rows] == sorted(
        expected.select("event_date", "n", "p").iter_rows()
    )


def test_backfill_with_lookback_ten_restores_exact_truth(con, small_landing, small_truth, end_now):
    load_dates(con, small_landing, small_truth, 2, end_now)
    refresh_late_ledger(con, small_landing, 2, end_now)
    assert installs_counts(con) != truth_counts(small_truth)
    targets = [r.event_date for r in reconcile(con)]
    reloaded = run_backfill(con, small_landing, START, START + timedelta(days=60), 10, end_now)
    assert [r.event_date for r in reloaded] == targets
    assert installs_counts(con) == truth_counts(small_truth)
    assert reconcile(con) == []


def test_backfill_is_limited_to_the_requested_range(con, small_landing, small_truth, end_now):
    load_dates(con, small_landing, small_truth, 2, end_now)
    refresh_late_ledger(con, small_landing, 2, end_now)
    first = reconcile(con)[0].event_date
    assert (
        run_backfill(
            con, small_landing, first + timedelta(days=1), first + timedelta(days=60), 10, end_now
        )
        != []
    )
    remaining = [r.event_date for r in reconcile(con)]
    assert first in remaining


def test_a_redelivery_after_the_horizon_is_not_late_when_the_first_arrival_was_in_time(
    con, tmp_path
):
    install = datetime(2026, 1, 1, 10)
    on_time = datetime(2026, 1, 1, 12)
    redelivered = datetime(2026, 1, 9, 12)
    write_landing_file(tmp_path, on_time, "a.parquet", [row("ok", install, on_time)])
    write_landing_file(tmp_path, redelivered, "b.parquet", [row("ok", install, redelivered)])
    write_landing_file(tmp_path, redelivered, "c.parquet", [row("late", install, redelivered)])
    refresh_late_ledger(con, tmp_path, 2, datetime(2026, 2, 1))
    assert [
        r[0] for r in con.execute("SELECT postback_id FROM late_beyond_horizon").fetchall()
    ] == ["late"]


def test_late_ledger_only_sees_files_landed_by_now(con, tmp_path):
    install = datetime(2026, 1, 1, 10)
    arrival = datetime(2026, 1, 9, 12)
    write_landing_file(tmp_path, arrival, "c.parquet", [row("late", install, arrival)])
    assert refresh_late_ledger(con, tmp_path, 2, datetime(2026, 1, 8)) == 0
    assert refresh_late_ledger(con, tmp_path, 2, datetime(2026, 1, 10)) == 1


def test_daily_dates_run_from_as_of_minus_lookback_to_as_of_minus_one():
    as_of = START + timedelta(days=20)
    dates = daily_event_dates(as_of, 3)
    assert dates == [
        as_of - timedelta(days=3),
        as_of - timedelta(days=2),
        as_of - timedelta(days=1),
    ]
    assert daily_event_dates(START + timedelta(days=2), 10, first_event=START) == [
        START,
        START + timedelta(days=1),
    ]


def test_a_partition_stops_changing_once_its_horizon_closes(con, small_landing, small_data):
    lookback = 4
    target = START + timedelta(days=2)
    closes = target + timedelta(days=lookback)
    for day in range(1, 25):
        run_daily(con, small_landing, START + timedelta(days=day), lookback)
        if START + timedelta(days=day) == closes:
            closed_hash = partition_hash(con, target)
        if START + timedelta(days=day) > closes:
            assert partition_hash(con, target) == closed_hash
    touched_after_close = con.execute(
        "SELECT count(*) FROM _load_ledger WHERE event_date = ? AND as_of_ts > ?",
        [target, end_of_day(closes)],
    ).fetchone()[0]
    assert touched_after_close == 0
    assert (
        load_partition(
            con, small_landing, target, lookback, end_of_day(START + timedelta(days=60))
        ).content_hash
        == closed_hash
    )


def test_daily_runs_over_the_whole_calendar_converge_to_a_clean_rebuild(
    con, small_landing, small_truth, end_now
):
    for day in range(1, 21):
        run_daily(con, small_landing, START + timedelta(days=day), 10)
    clean_hash = None
    from rerunsafe.store import connect

    clean = connect()
    load_dates(clean, small_landing, small_truth, 10, end_of_day(START + timedelta(days=20)))
    clean_hash = table_hash(clean)
    assert table_hash(con) == clean_hash
    assert installs_counts(con) == truth_counts(small_truth)
