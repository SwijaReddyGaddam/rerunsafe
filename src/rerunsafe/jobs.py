"""Job-level operations: the daily run, range reloads and the targeted backfill."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb

from rerunsafe.landing import arrival_bounds, end_of_day
from rerunsafe.late import ReconcileRow, reconcile, refresh_late_ledger
from rerunsafe.load import Fault, LoadResult, load_partition


def daily_event_dates(
    as_of: date, lookback_days: int, first_event: date | None = None
) -> list[date]:
    """Event dates with an open horizon on ``as_of``: ``as_of - lookback`` to ``as_of - 1``."""
    start = as_of - timedelta(days=lookback_days)
    if first_event is not None:
        start = max(start, first_event)
    end = as_of - timedelta(days=1)
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def reload_dates(
    con: duckdb.DuckDBPyConnection,
    landing: Path,
    dates: list[date],
    lookback_days: int,
    now: datetime,
    *,
    fault: Fault | None = None,
) -> list[LoadResult]:
    return [load_partition(con, landing, d, lookback_days, now, fault=fault) for d in dates]


def run_daily(
    con: duckdb.DuckDBPyConnection, landing: Path, as_of: date, lookback_days: int
) -> list[LoadResult]:
    """The daily job as of ``as_of``: reload every open partition, then refresh the late ledger.

    Nothing earlier than the first landed arrival date is loaded, and the run sees everything that
    landed up to the end of ``as_of``.
    """
    bounds = arrival_bounds(landing)
    first = bounds[0] if bounds else None
    now = end_of_day(as_of)
    results = reload_dates(
        con, landing, daily_event_dates(as_of, lookback_days, first), lookback_days, now
    )
    refresh_late_ledger(con, landing, lookback_days, now)
    return results


def backfill_targets(con: duckdb.DuckDBPyConnection, start: date, end: date) -> list[ReconcileRow]:
    """The reconcile rows whose event date lies in ``[start, end]``."""
    return [r for r in reconcile(con) if start <= r.event_date <= end]


def run_backfill(
    con: duckdb.DuckDBPyConnection,
    landing: Path,
    start: date,
    end: date,
    lookback_days: int,
    now: datetime,
) -> list[LoadResult]:
    """Reload exactly the closed partitions in ``[start, end]`` that the ledger says are short."""
    targets = [r.event_date for r in backfill_targets(con, start, end)]
    return reload_dates(con, landing, targets, lookback_days, now)
