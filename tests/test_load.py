from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta

import pytest
from conftest import START, installs_counts, row, truth_counts, write_landing_file

from rerunsafe.load import FAULT_STAGES, load_partition
from rerunsafe.store import hash_rows, partition_hash, table_hash


def load_all(con, landing, truth, lookback, now):
    for day in sorted(truth["event_date"].unique()):
        load_partition(con, landing, day, lookback, now)


def test_full_lookback_matches_truth_per_event_date_and_network(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, 10, end_now)
    assert installs_counts(con) == truth_counts(small_truth)
    assert con.execute("SELECT count(*) FROM installs").fetchone()[0] == small_truth.height


def test_rerun_keeps_hash_table_and_adds_a_second_equal_ledger_row(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, 10, end_now)
    before = table_hash(con)
    target = START + timedelta(days=4)
    again = load_partition(con, small_landing, target, 10, end_now)
    ledger = con.execute(
        "SELECT run_id, content_hash FROM _load_ledger WHERE event_date = ? ORDER BY seq", [target]
    ).fetchall()
    assert len(ledger) == 2 and ledger[0][1] == ledger[1][1] == again.content_hash
    assert ledger[0][0] != ledger[1][0]
    assert table_hash(con) == before


@pytest.mark.parametrize("stage", FAULT_STAGES)
def test_failure_before_commit_keeps_previous_rows_hash_and_ledger(
    con, small_landing, end_now, stage
):
    target = START + timedelta(days=3)
    # first a partial load, so the partition holds older rows than a rebuild would produce
    partial = load_partition(con, small_landing, target, 10, datetime(2026, 1, 4, 23, 59, 59))
    rows_before = con.execute("SELECT * FROM installs ORDER BY postback_id").fetchall()
    ledger_before = con.execute("SELECT count(*) FROM _load_ledger").fetchone()[0]

    def boom(name: str) -> None:
        if name == stage:
            raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        load_partition(con, small_landing, target, 10, end_now, fault=boom)

    assert con.execute("SELECT * FROM installs ORDER BY postback_id").fetchall() == rows_before
    assert partition_hash(con, target) == partial.content_hash
    assert con.execute("SELECT count(*) FROM _load_ledger").fetchone()[0] == ledger_before
    retry = load_partition(con, small_landing, target, 10, end_now)
    assert retry.row_count > partial.row_count


def test_content_hash_is_sha256_over_rows_sorted_by_postback_id(con, tmp_path):
    install = datetime(2026, 1, 1, 10)
    write_landing_file(
        tmp_path,
        datetime(2026, 1, 1, 12),
        "a.parquet",
        [
            row("pb-b", install, datetime(2026, 1, 1, 12), 2_000_000),
            row("pb-a", install, datetime(2026, 1, 1, 12, 5), 1_500_000),
        ],
    )
    result = load_partition(con, tmp_path, date(2026, 1, 1), 2, datetime(2026, 1, 5))
    expected = hashlib.sha256(
        b"pb-a|NetA|neta-c1|2026-01-01T10:00:00|2026-01-01T12:05:00|1500000\n"
        b"pb-b|NetA|neta-c1|2026-01-01T10:00:00|2026-01-01T12:00:00|2000000\n"
    ).hexdigest()
    assert result.content_hash == expected
    assert result.row_count == 2 and result.max_arrival_ts == datetime(2026, 1, 1, 12, 5)
    assert hash_rows([]) == hashlib.sha256(b"").hexdigest()


def test_dedup_keeps_earliest_arrival_and_breaks_ties_by_file_path(con, tmp_path):
    install = datetime(2026, 1, 1, 10)
    late = datetime(2026, 1, 2, 3)
    write_landing_file(tmp_path, late, "z.parquet", [row("pb-1", install, late, 2_000_000)])
    write_landing_file(tmp_path, late, "b.parquet", [row("pb-1", install, late, 1_000_000)])
    first = datetime(2026, 1, 1, 15)
    write_landing_file(tmp_path, first, "m.parquet", [row("pb-2", install, first, 5_000_000)])
    write_landing_file(tmp_path, late, "a.parquet", [row("pb-2", install, late, 9_000_000)])
    load_partition(con, tmp_path, date(2026, 1, 1), 3, datetime(2026, 1, 10))
    got = dict(con.execute("SELECT postback_id, payout_micros FROM installs").fetchall())
    assert got == {"pb-1": 1_000_000, "pb-2": 5_000_000}  # pb-2 keeps its earlier arrival
    assert (
        con.execute("SELECT arrival_ts FROM installs WHERE postback_id = 'pb-2'").fetchone()[0]
        == first
    )


def test_window_is_bounded_by_lookback_and_by_now(con, tmp_path):
    install = datetime(2026, 1, 1, 10)
    for days, pid in ((0, "d0"), (2, "d2"), (3, "d3")):
        arrival = install + timedelta(days=days, hours=1)
        write_landing_file(tmp_path, arrival, f"{pid}.parquet", [row(pid, install, arrival)])
    far = datetime(2026, 2, 1)
    ids = lambda: {r[0] for r in con.execute("SELECT postback_id FROM installs").fetchall()}  # noqa: E731
    load_partition(con, tmp_path, date(2026, 1, 1), 2, far)
    assert ids() == {"d0", "d2"}  # arrival date 3 is beyond event_date + 2
    load_partition(con, tmp_path, date(2026, 1, 1), 3, datetime(2026, 1, 3, 12))
    assert ids() == {"d0", "d2"}  # d3 had not landed at that time
    load_partition(con, tmp_path, date(2026, 1, 1), 3, far)
    assert ids() == {"d0", "d2", "d3"}


def test_installs_on_other_dates_are_not_pulled_into_a_partition(con, tmp_path):
    arrival = datetime(2026, 1, 2, 1)
    write_landing_file(
        tmp_path,
        arrival,
        "x.parquet",
        [
            row("same-day", datetime(2026, 1, 2, 0, 30), arrival),
            row("prev-day", datetime(2026, 1, 1, 23, 59), arrival),
        ],
    )
    load_partition(con, tmp_path, date(2026, 1, 2), 1, datetime(2026, 1, 5))
    assert [r[0] for r in con.execute("SELECT postback_id FROM installs").fetchall()] == [
        "same-day"
    ]


def test_empty_window_yields_an_empty_partition_and_a_ledger_row(con, tmp_path):
    result = load_partition(con, tmp_path, date(2026, 1, 1), 3, datetime(2026, 1, 9))
    assert result.row_count == 0 and result.max_arrival_ts is None
    assert con.execute("SELECT count(*) FROM _load_ledger").fetchone()[0] == 1


def test_reload_replaces_the_partition_and_leaves_neighbours_alone(
    con, small_landing, small_truth, end_now
):
    load_all(con, small_landing, small_truth, 10, end_now)
    neighbour = START + timedelta(days=2)
    before = partition_hash(con, neighbour)
    load_partition(con, small_landing, START + timedelta(days=3), 10, end_now)
    assert partition_hash(con, neighbour) == before
