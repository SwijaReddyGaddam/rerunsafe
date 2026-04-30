from __future__ import annotations

from datetime import timedelta

import polars as pl
from conftest import START, landed_rows

from rerunsafe.checks import (
    check_completeness_vs_landing,
    check_ledger_hash_matches_table,
    check_unique_postback_id,
)
from rerunsafe.load import load_partition
from rerunsafe.naive import naive_load_day


def load_all(con, landing, truth, now, lookback=10):
    for day in sorted(truth["event_date"].unique()):
        load_partition(con, landing, day, lookback, now)


def naive_all(con, landing, truth):
    for day in sorted(truth["event_date"].unique()):
        naive_load_day(con, landing, day + timedelta(days=1))


def test_redeliveries_and_the_twice_landed_file_add_no_rows(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, end_now)
    landed = landed_rows(small_landing)
    assert landed.height > small_truth.height  # the landing zone really holds extra deliveries
    assert con.execute("SELECT count(*) FROM installs").fetchone()[0] == small_truth.height
    outcome = check_unique_postback_id(con)
    assert outcome.passed and outcome.detail["duplicate_rows"] == 0


def test_naive_fails_unique_check_with_exactly_the_duplicates_inside_its_window(
    con, small_landing, small_truth
):
    naive_all(con, small_landing, small_truth)
    landed = landed_rows(small_landing)
    expected_dupes = 0
    for event_date in small_truth["event_date"].unique():
        window_end = event_date + timedelta(days=1)
        in_window = landed.filter(
            (pl.col("install_ts").dt.date() == event_date)
            & (pl.col("arrival_ts").dt.date() <= window_end)
        )
        first_in_window = small_truth.filter(
            (pl.col("event_date") == event_date)
            & (pl.col("first_arrival_ts").dt.date() <= window_end)
        )
        expected_dupes += in_window.height - first_in_window.height
    assert expected_dupes > 0
    outcome = check_unique_postback_id(con, "installs_naive")
    assert not outcome.passed
    assert outcome.detail["duplicate_rows"] == expected_dupes


def test_naive_count_is_truth_plus_window_redeliveries_minus_late_arrivals(
    con, small_landing, small_truth
):
    naive_all(con, small_landing, small_truth)
    landed = landed_rows(small_landing)
    naive = dict(
        con.execute("SELECT event_date, count(*) FROM installs_naive GROUP BY 1").fetchall()
    )
    differing = 0
    for event_date in sorted(small_truth["event_date"].unique()):
        window_end = event_date + timedelta(days=1)
        truth_day = small_truth.filter(pl.col("event_date") == event_date)
        after_window = truth_day.filter(pl.col("first_arrival_ts").dt.date() > window_end).height
        rows_in_window = landed.filter(
            (pl.col("install_ts").dt.date() == event_date)
            & (pl.col("arrival_ts").dt.date() <= window_end)
        ).height
        redeliveries_in_window = rows_in_window - (truth_day.height - after_window)
        assert naive[event_date] - truth_day.height == redeliveries_in_window - after_window
        differing += naive[event_date] != truth_day.height
    assert differing > 0


def test_naive_never_revisits_and_a_rerun_appends_again(con, small_landing):
    first = naive_load_day(con, small_landing, START + timedelta(days=3))
    second = naive_load_day(con, small_landing, START + timedelta(days=3))
    assert first == second > 0
    assert con.execute("SELECT count(*) FROM installs_naive").fetchone()[0] == 2 * first
    assert naive_load_day(con, small_landing, START - timedelta(days=30)) == 0


def test_ledger_hash_check_passes_on_clean_loads_and_catches_edits(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, end_now)
    assert check_ledger_hash_matches_table(con).passed
    con.execute(
        "UPDATE installs SET payout_micros = payout_micros + 1 WHERE event_date = ?", [START]
    )
    outcome = check_ledger_hash_matches_table(con)
    assert not outcome.passed and outcome.detail["mismatched"] == [str(START)]


def test_ledger_hash_check_flags_rows_with_no_ledger_entry(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, end_now)
    con.execute("DELETE FROM _load_ledger WHERE event_date = ?", [START])
    assert check_ledger_hash_matches_table(con).detail["without_ledger_row"] == [str(START)]


def test_completeness_check_counts_distinct_ids_in_the_landed_window(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, end_now)
    assert check_completeness_vs_landing(con, small_landing).passed
    con.execute(
        "DELETE FROM installs WHERE postback_id ="
        " (SELECT min(postback_id) FROM installs WHERE event_date = ?)",
        [START],
    )
    outcome = check_completeness_vs_landing(con, small_landing)
    assert not outcome.passed
    assert outcome.detail["mismatched"][0]["event_date"] == str(START)
    assert (
        outcome.detail["mismatched"][0]["landing"] - outcome.detail["mismatched"][0]["table"] == 1
    )
