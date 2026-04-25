"""The beyond-horizon ledger: postbacks that landed after their event date's horizon closed."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import duckdb

from rerunsafe.landing import all_files, read_files

_COLS = "event_date, postback_id, network, campaign_id, install_ts, arrival_ts, payout_micros"


@dataclass(frozen=True)
class ReconcileRow:
    event_date: date
    installs_delta: int
    payout_delta_micros: int
    installs_loaded: int


def refresh_late_ledger(
    con: duckdb.DuckDBPyConnection, landing: Path, lookback_days: int, now: datetime
) -> int:
    """Rebuild ``late_beyond_horizon`` from the files landed by ``now``; returns its row count.

    A postback is late when its *earliest* arrival is after ``event_date + lookback_days``. A
    redelivery after the horizon of a postback that already arrived inside it is not late. The
    table is a pure function of the landed files, so it is replaced wholesale in one transaction.
    """
    files = all_files(landing, now)
    con.execute("DROP TABLE IF EXISTS _first_arrivals")
    if files:
        con.register("_landed", read_files(files))
        try:
            con.execute(
                """
                CREATE TEMP TABLE _first_arrivals AS
                SELECT CAST(install_ts AS DATE) AS event_date, postback_id, network, campaign_id,
                       install_ts, arrival_ts, payout_micros
                FROM _landed
                WHERE arrival_ts <= ?
                QUALIFY row_number() OVER (
                    PARTITION BY postback_id ORDER BY arrival_ts, filename
                ) = 1
                """,
                [now],
            )
        finally:
            con.unregister("_landed")
    else:
        con.execute(
            f"CREATE TEMP TABLE _first_arrivals AS"
            f" SELECT {_COLS} FROM late_beyond_horizon WHERE false"
        )
    try:
        con.begin()
        try:
            con.execute("DELETE FROM late_beyond_horizon")
            con.execute(
                f"""
                INSERT INTO late_beyond_horizon
                SELECT {_COLS}, ?::INTEGER, ?::TIMESTAMP FROM _first_arrivals
                WHERE CAST(arrival_ts AS DATE) > event_date + ?::INTEGER
                """,
                [lookback_days, now, lookback_days],
            )
            con.commit()
        except BaseException:
            con.rollback()
            raise
    finally:
        con.execute("DROP TABLE IF EXISTS _first_arrivals")
    return con.execute("SELECT count(*) FROM late_beyond_horizon").fetchone()[0]


def reconcile(con: duckdb.DuckDBPyConnection) -> list[ReconcileRow]:
    """Closed event dates that still miss postbacks recorded in ``late_beyond_horizon``.

    Rows that a backfill has since loaded into ``installs`` no longer count, so the list shrinks to
    nothing once every partition has been reloaded with a long enough lookback.
    """
    rows = con.execute(
        """
        SELECT l.event_date, count(*), sum(l.payout_micros)::BIGINT,
               (SELECT count(*) FROM installs i WHERE i.event_date = l.event_date)
        FROM late_beyond_horizon l
        WHERE l.postback_id NOT IN (SELECT postback_id FROM installs)
        GROUP BY l.event_date
        ORDER BY l.event_date
        """
    ).fetchall()
    return [ReconcileRow(*r) for r in rows]
