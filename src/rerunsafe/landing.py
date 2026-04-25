"""Layout of the landing zone: ``landing/arrival_date=YYYY-MM-DD/hour=HH/<file>.parquet``."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PARTITION_PREFIX = "arrival_date="


def parse_now(value: str) -> datetime:
    """Parse an ISO timestamp into the naive UTC datetime used everywhere in the landing zone.

    A timestamp with an offset (``+05:30``, ``Z``) is converted to UTC first, so two spellings of
    one instant select the same files.
    """
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def end_of_day(day: date) -> datetime:
    """The last instant of ``day``; a job that runs "as of" a day has seen everything up to here."""
    return datetime.combine(day, time(23, 59, 59, 999_999))


def _dated_dirs(landing: Path) -> dict[date, Path]:
    found: dict[date, Path] = {}
    if not landing.is_dir():
        return found
    with os.scandir(landing) as entries:
        for entry in entries:
            if entry.is_dir() and entry.name.startswith(PARTITION_PREFIX):
                found[date.fromisoformat(entry.name[len(PARTITION_PREFIX) :])] = Path(entry.path)
    return found


@lru_cache(maxsize=8192)
def _hour_files(folder: str, mtime_ns: int) -> tuple[str, ...]:
    # keyed by the folder's mtime, which changes whenever a file lands in it
    with os.scandir(folder) as entries:
        return tuple(e.path for e in entries if e.name.endswith(".parquet"))


def files_for_dates(landing: Path, first: date, last: date) -> list[str]:
    """Every landed file with arrival date in ``[first, last]``, sorted by path."""
    paths: list[str] = []
    for arrival_date, folder in _dated_dirs(Path(landing)).items():
        if first <= arrival_date <= last:
            with os.scandir(folder) as hours:
                for hour in hours:
                    if hour.is_dir() and hour.name.startswith("hour="):
                        paths.extend(_hour_files(hour.path, hour.stat().st_mtime_ns))
    return sorted(paths)


def window_files(landing: Path, event_date: date, lookback_days: int, now: datetime) -> list[str]:
    """Files with arrival date in ``[event_date, event_date + lookback_days]``, none after now."""
    last = min(event_date + timedelta(days=lookback_days), now.date())
    return files_for_dates(landing, event_date, last)


def all_files(landing: Path, now: datetime | None = None) -> list[str]:
    dirs = _dated_dirs(Path(landing))
    if not dirs:
        return []
    last = now.date() if now is not None else max(dirs)
    return files_for_dates(landing, min(dirs), last)


def arrival_bounds(landing: Path) -> tuple[date, date] | None:
    """First and last arrival date present in the landing zone, or None when it is empty."""
    dirs = _dated_dirs(Path(landing))
    if not dirs:
        return None
    return min(dirs), max(dirs)


@lru_cache(maxsize=4096)
def _read_one(path: str, mtime_ns: int, size: int) -> pa.Table:
    # mtime and size are part of the key, so a rewritten file is never served from the cache
    table = pq.read_table(path)
    return table.append_column("filename", pa.array([path] * table.num_rows, pa.string()))


def read_files(paths: list[str]) -> pa.Table:
    """The rows of the given landed files, plus a ``filename`` column.

    Landed files are immutable, so each is read once per process and then served from a bounded
    cache. That keeps a schedule of hundreds of overlapping loads from re-parsing the same files.
    """
    tables = []
    for path in paths:
        stat = os.stat(path)
        tables.append(_read_one(path, stat.st_mtime_ns, stat.st_size))
    return pa.concat_tables(tables)


def event_date_range(landing: Path) -> tuple[date, date] | None:
    """First and last install date found in the landing zone, or None when it is empty."""
    files = all_files(landing)
    if not files:
        return None
    table = read_files(files).select(["install_ts"])
    lo, hi = pc.min_max(table["install_ts"]).as_py().values()
    return lo.date(), hi.date()
