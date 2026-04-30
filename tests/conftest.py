from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rerunsafe.landing import end_of_day
from rerunsafe.store import connect
from rerunsafe.synth import LANDING_SCHEMA, SynthConfig, generate

START = date(2026, 1, 1)


@pytest.fixture(scope="session")
def small_data(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("small")
    generate(out, SynthConfig.small())
    return out


@pytest.fixture(scope="session")
def full_data(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("full")
    generate(out, SynthConfig())
    return out


@pytest.fixture
def small_landing(small_data) -> Path:
    return small_data / "landing"


@pytest.fixture
def small_truth(small_data) -> pl.DataFrame:
    return pl.read_parquet(small_data / "truth.parquet")


@pytest.fixture
def con():
    connection = connect()
    yield connection
    connection.close()


@pytest.fixture
def end_now() -> datetime:
    """A time after every file of the small and full datasets has landed."""
    return end_of_day(START + timedelta(days=60))


def landed_rows(landing: Path) -> pl.DataFrame:
    """Every landed row, the file that held it included, read without the loader's code."""
    return pl.read_parquet(
        str(landing / "**" / "*.parquet"), hive_partitioning=False, include_file_paths="path"
    )


def write_landing_file(landing: Path, arrival: datetime, name: str, rows: list[dict]) -> Path:
    """Write a hand-built landing file into the arrival-hour folder of ``arrival``."""
    folder = landing / f"arrival_date={arrival.date().isoformat()}" / f"hour={arrival.hour:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    columns = {name_: [r[name_] for r in rows] for name_ in LANDING_SCHEMA}
    schema = pa.schema(
        [
            ("postback_id", pa.string()),
            ("network", pa.string()),
            ("campaign_id", pa.string()),
            ("install_ts", pa.timestamp("us")),
            ("arrival_ts", pa.timestamp("us")),
            ("payout_micros", pa.int64()),
        ]
    )
    path = folder / name
    pq.write_table(pa.table(columns, schema=schema), path)
    return path


def row(pid: str, install: datetime, arrival: datetime, payout: int = 1_000_000, net: str = "NetA"):
    return {
        "postback_id": pid,
        "network": net,
        "campaign_id": f"{net.lower()}-c1",
        "install_ts": install,
        "arrival_ts": arrival,
        "payout_micros": payout,
    }


def truth_counts(truth: pl.DataFrame) -> dict[tuple[date, str], tuple[int, int]]:
    grouped = truth.group_by("event_date", "network").agg(
        pl.len().alias("n"), pl.col("payout_micros").sum().alias("payout")
    )
    return {(r[0], r[1]): (r[2], r[3]) for r in grouped.iter_rows()}


def installs_counts(con) -> dict[tuple[date, str], tuple[int, int]]:
    rows = con.execute(
        "SELECT event_date, network, count(*), sum(payout_micros)::BIGINT"
        " FROM installs GROUP BY 1, 2"
    ).fetchall()
    return {(r[0], r[1]): (r[2], r[3]) for r in rows}
