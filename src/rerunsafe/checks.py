"""Data checks on ``installs``, as plain functions. The Dagster asset checks wrap these."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from rerunsafe.landing import window_files
from rerunsafe.store import partition_hash


@dataclass(frozen=True)
class CheckOutcome:
    passed: bool
    detail: dict = field(default_factory=dict)


def check_unique_postback_id(
    con: duckdb.DuckDBPyConnection, table: str = "installs"
) -> CheckOutcome:
    """Passes when no ``postback_id`` appears twice; ``duplicate_rows`` counts the surplus rows."""
    total, distinct = con.execute(
        f"SELECT count(*), count(DISTINCT postback_id) FROM {table}"
    ).fetchone()
    return CheckOutcome(total == distinct, {"rows": total, "duplicate_rows": total - distinct})


def _latest_ledger(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    return con.execute(
        """
        SELECT event_date, lookback_days, as_of_ts, row_count, content_hash
        FROM _load_ledger
        QUALIFY row_number() OVER (PARTITION BY event_date ORDER BY seq DESC) = 1
        ORDER BY event_date
        """
    ).fetchall()


def check_ledger_hash_matches_table(con: duckdb.DuckDBPyConnection) -> CheckOutcome:
    """Each partition's latest ledger row must describe exactly the rows now in the table."""
    bad = []
    ledgered = set()
    for event_date, _lookback, _as_of, row_count, content_hash in _latest_ledger(con):
        ledgered.add(event_date)
        actual = con.execute(
            "SELECT count(*) FROM installs WHERE event_date = ?", [event_date]
        ).fetchone()[0]
        if actual != row_count or partition_hash(con, event_date) != content_hash:
            bad.append(str(event_date))
    unledgered = [
        str(r[0])
        for r in con.execute("SELECT DISTINCT event_date FROM installs ORDER BY 1").fetchall()
        if r[0] not in ledgered
    ]
    return CheckOutcome(
        not bad and not unledgered,
        {"partitions_checked": len(ledgered), "mismatched": bad, "without_ledger_row": unledgered},
    )


def check_completeness_vs_landing(con: duckdb.DuckDBPyConnection, landing: Path) -> CheckOutcome:
    """Row count must equal the distinct ``postback_id`` count in the partition's landed files.

    The in-horizon files and the cut-off time come from the partition's latest ledger row, and the
    count is a plain ``count(DISTINCT)`` rather than the loader's windowed dedup, so it is an
    independent reading of the same files.
    """
    bad = []
    rows = _latest_ledger(con)
    for event_date, lookback, as_of, _row_count, _hash in rows:
        files = window_files(Path(landing), event_date, lookback, as_of)
        expected = 0
        if files:
            expected = con.execute(
                "SELECT count(DISTINCT postback_id) FROM read_parquet(?, hive_partitioning = false)"
                " WHERE arrival_ts <= ? AND CAST(install_ts AS DATE) = ?",
                [files, as_of, event_date],
            ).fetchone()[0]
        actual = con.execute(
            "SELECT count(*) FROM installs WHERE event_date = ?", [event_date]
        ).fetchone()[0]
        if actual != expected:
            bad.append({"event_date": str(event_date), "table": actual, "landing": expected})
    return CheckOutcome(not bad, {"partitions_checked": len(rows), "mismatched": bad})
