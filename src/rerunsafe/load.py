"""Event-date partition loader: a pure function of the landed files in the lookback window."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb

from rerunsafe.landing import read_files, window_files
from rerunsafe.store import INSTALL_COLUMNS, hash_rows

# Called with a stage name between the DELETE and the COMMIT; raising aborts the load. The chaos
# harness uses it to inject failures, tests use it to prove that nothing leaks out of a failed run.
Fault = Callable[[str], None]
FAULT_STAGES = ("after_delete", "after_insert", "after_ledger")

_COLS = ", ".join(INSTALL_COLUMNS)


@dataclass(frozen=True)
class LoadResult:
    event_date: date
    run_id: str
    lookback_days: int
    as_of_ts: datetime
    max_arrival_ts: datetime | None
    row_count: int
    content_hash: str


def stage_window(
    con: duckdb.DuckDBPyConnection,
    landing: Path,
    event_date: date,
    lookback_days: int,
    now: datetime,
    table: str = "_stage",
) -> None:
    """Materialise the deduplicated rows of one event date into a temp table.

    Reads every landed file with arrival date in ``[event_date, event_date + lookback_days]``,
    keeps rows that arrived at or before ``now`` and were installed on ``event_date``, and keeps the
    earliest arrival of each ``postback_id`` (ties broken by file path).
    """
    files = window_files(landing, event_date, lookback_days, now)
    con.execute(f"DROP TABLE IF EXISTS {table}")
    if not files:
        con.execute(f"CREATE TEMP TABLE {table} AS SELECT {_COLS} FROM installs WHERE false")
        return
    landed = read_files(files)
    con.register("_landed", landed)
    try:
        con.execute(
            f"""
            CREATE TEMP TABLE {table} AS
            SELECT {_COLS}
            FROM _landed
            WHERE arrival_ts <= ? AND CAST(install_ts AS DATE) = ?
            QUALIFY row_number() OVER (PARTITION BY postback_id ORDER BY arrival_ts, filename) = 1
            """,
            [now, event_date],
        )
    finally:
        con.unregister("_landed")


def load_partition(
    con: duckdb.DuckDBPyConnection,
    landing: Path,
    event_date: date,
    lookback_days: int,
    now: datetime,
    *,
    run_id: str | None = None,
    fault: Fault | None = None,
) -> LoadResult:
    """Rebuild one ``installs`` partition from the landed files and swap it in atomically.

    The DELETE of the old partition, the INSERT of the rebuilt one and the ``_load_ledger`` row all
    happen in one transaction. An exception anywhere (including one raised by ``fault``) rolls all
    three back, so a failed run leaves the previous partition and ledger untouched.
    """
    run_id = run_id or uuid.uuid4().hex[:12]
    stage_window(con, Path(landing), event_date, lookback_days, now)
    try:
        rows = con.execute(f"SELECT {_COLS} FROM _stage ORDER BY postback_id").fetchall()
        content_hash = hash_rows(rows)
        max_arrival = max((r[4] for r in rows), default=None)

        def hook(stage: str) -> None:
            if fault is not None:
                fault(stage)

        con.begin()
        try:
            con.execute("DELETE FROM installs WHERE event_date = ?", [event_date])
            hook("after_delete")
            con.execute(f"INSERT INTO installs SELECT ?::DATE, {_COLS} FROM _stage", [event_date])
            hook("after_insert")
            con.execute(
                "INSERT INTO _load_ledger (event_date, run_id, lookback_days, as_of_ts,"
                " max_arrival_ts, row_count, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [event_date, run_id, lookback_days, now, max_arrival, len(rows), content_hash],
            )
            hook("after_ledger")
            con.commit()
        except BaseException:
            con.rollback()
            raise
    finally:
        con.execute("DROP TABLE IF EXISTS _stage")
    return LoadResult(event_date, run_id, lookback_days, now, max_arrival, len(rows), content_hash)
