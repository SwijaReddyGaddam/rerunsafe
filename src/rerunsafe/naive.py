"""The strategy rerunsafe replaces: append yesterday's arrivals once, never look back."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb

from rerunsafe.landing import end_of_day, files_for_dates, read_files
from rerunsafe.store import INSTALL_COLUMNS

_COLS = ", ".join(INSTALL_COLUMNS)


def naive_load_day(con: duckdb.DuckDBPyConnection, landing: Path, run_date: date) -> int:
    """The naive run for ``run_date``: append event date ``run_date - 1`` into ``installs_naive``.

    Takes every row landed by the end of ``run_date`` whose install date is the previous day, with
    no deduplication and no later revisit, so redeliveries are counted twice and anything arriving
    after ``run_date`` is never loaded. Running it again appends the same rows again.
    """
    event_date = run_date - timedelta(days=1)
    files = files_for_dates(Path(landing), event_date, run_date)
    if not files:
        return 0
    con.register("_landed", read_files(files))
    try:
        added = con.execute(
            f"""
            INSERT INTO installs_naive
            SELECT ?::DATE, {_COLS} FROM _landed
            WHERE arrival_ts <= ? AND CAST(install_ts AS DATE) = ?
            """,
            [event_date, end_of_day(run_date), event_date],
        ).fetchone()[0]
    finally:
        con.unregister("_landed")
    return added
