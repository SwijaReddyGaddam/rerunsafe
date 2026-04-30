"""DuckDB schema and the canonical hashes used to compare tables across runs."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import duckdb

INSTALL_COLUMNS = (
    "postback_id",
    "network",
    "campaign_id",
    "install_ts",
    "arrival_ts",
    "payout_micros",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS installs (
    event_date DATE NOT NULL,
    postback_id VARCHAR NOT NULL,
    network VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    install_ts TIMESTAMP NOT NULL,
    arrival_ts TIMESTAMP NOT NULL,
    payout_micros BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS installs_naive (
    event_date DATE NOT NULL,
    postback_id VARCHAR NOT NULL,
    network VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    install_ts TIMESTAMP NOT NULL,
    arrival_ts TIMESTAMP NOT NULL,
    payout_micros BIGINT NOT NULL
);
CREATE SEQUENCE IF NOT EXISTS ledger_seq;
CREATE TABLE IF NOT EXISTS _load_ledger (
    seq BIGINT DEFAULT nextval('ledger_seq'),
    event_date DATE NOT NULL,
    run_id VARCHAR NOT NULL,
    lookback_days INTEGER NOT NULL,
    as_of_ts TIMESTAMP NOT NULL,
    max_arrival_ts TIMESTAMP,
    row_count BIGINT NOT NULL,
    content_hash VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS late_beyond_horizon (
    event_date DATE NOT NULL,
    postback_id VARCHAR NOT NULL,
    network VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    install_ts TIMESTAMP NOT NULL,
    arrival_ts TIMESTAMP NOT NULL,
    payout_micros BIGINT NOT NULL,
    lookback_days INTEGER NOT NULL,
    as_of_ts TIMESTAMP NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_network_spend (
    event_date DATE NOT NULL,
    network VARCHAR NOT NULL,
    installs BIGINT NOT NULL,
    payout_micros BIGINT NOT NULL
);
"""


def _open_with_lock_retry(path: str, lock_timeout: float) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB file, waiting while another process holds its write lock."""
    deadline = time.monotonic() + lock_timeout
    delay = 0.05
    while True:
        try:
            return duckdb.connect(path)
        except duckdb.IOException as exc:
            if "lock" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 1.0)


def connect(
    path: str | Path = ":memory:", threads: int = 1, lock_timeout: float = 30.0
) -> duckdb.DuckDBPyConnection:
    """Open a warehouse connection and make sure every table exists.

    The loads here are a few thousand rows each, where DuckDB's parallel scheduling costs more than
    it saves, so a connection is single-threaded by default. A DuckDB file has one writing process,
    so a file that another process has open is retried for up to ``lock_timeout`` seconds before
    the lock error is raised; that is what lets parallel Dagster runs share one warehouse file.
    """
    if str(path) == ":memory:":
        con = duckdb.connect(":memory:")
    else:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        con = _open_with_lock_retry(str(path), lock_timeout)
    con.execute(f"SET threads = {int(threads)}")
    con.execute(_SCHEMA)
    return con


@contextmanager
def open_warehouse(path: str | Path = ":memory:"):
    con = connect(path)
    try:
        yield con
    finally:
        con.close()


def _text(value: object) -> str:
    return value.isoformat() if isinstance(value, (date, datetime)) else str(value)


def hash_rows(rows: Iterable[tuple]) -> str:
    """sha256 over rows already sorted by ``postback_id``; one canonical line per row."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(("|".join(map(_text, row)) + "\n").encode())
    return digest.hexdigest()


def partition_hash(
    con: duckdb.DuckDBPyConnection, event_date: date, table: str = "installs"
) -> str:
    """The ``content_hash`` of one event-date partition as it stands in the table."""
    cols = ", ".join(INSTALL_COLUMNS)
    rows = con.execute(
        f"SELECT {cols} FROM {table} WHERE event_date = ? ORDER BY postback_id", [event_date]
    ).fetchall()
    return hash_rows(rows)


def table_hash(con: duckdb.DuckDBPyConnection, table: str = "installs") -> str:
    """sha256 over every row of a table in a canonical order."""
    cols = ", ".join(("event_date", *INSTALL_COLUMNS))
    rows = con.execute(f"SELECT {cols} FROM {table} ORDER BY event_date, postback_id").fetchall()
    return hash_rows(rows)
