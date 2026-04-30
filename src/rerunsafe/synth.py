"""Seeded generator for synthetic ad-install postbacks.

Three networks report attributed installs with very different delivery behaviour:

* ``NetA``  postbacks arrive with a lognormal delay (median two hours).
* ``NetB``  delivers one batch a day at 02:00 UTC, so every arrival is in hour 02.
* ``NetC``  has a heavy (truncated Pareto) tail, about 3% of postbacks beyond three days.

Injected patterns: redeliveries of the same postback in a later file, one hour file that landed
twice under two names, and a small share of NetA/NetC postbacks arriving six to nine days late.
No first-arrival delay exceeds nine days, so a lookback of ten days is complete.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

NETWORKS: tuple[tuple[str, float], ...] = (("NetA", 0.4), ("NetB", 0.3), ("NetC", 0.3))
SECONDS_PER_DAY = 86_400
MAX_DELAY_SECONDS = 9 * SECONDS_PER_DAY
LANDING_SCHEMA = {
    "postback_id": pl.String,
    "network": pl.String,
    "campaign_id": pl.String,
    "install_ts": pl.Datetime("us"),
    "arrival_ts": pl.Datetime("us"),
    "payout_micros": pl.Int64,
}

# NetC delay model: Pareto with a 4 hour scale, truncated at nine days.
_PARETO_XM_HOURS = 4.0
_PARETO_ALPHA = 1.1
_PARETO_XMAX_HOURS = 216.0
# Payout per install, in micro-dollars, by network (low, high).
_PAYOUT_RANGE = {
    "NetA": (900_000, 2_400_000),
    "NetB": (1_500_000, 3_600_000),
    "NetC": (600_000, 1_800_000),
}
_CAMPAIGNS_PER_NETWORK = 6


@dataclass(frozen=True)
class SynthConfig:
    seed: int = 7
    start: date = date(2026, 1, 1)
    install_days: int = 30
    installs_per_day: int = 400
    arrival_tail_days: int = 10
    redelivery_rate: float = 0.03
    late_rate: float = 0.005
    dup_file_day: int = 17
    dup_file_hour: int = 14

    @classmethod
    def small(cls, seed: int = 7) -> SynthConfig:
        """The tests-size configuration: 10 install days of about 100 installs."""
        return cls(seed=seed, install_days=10, installs_per_day=100, dup_file_day=7)

    @property
    def last_install_date(self) -> date:
        return self.start + timedelta(days=self.install_days - 1)

    @property
    def last_arrival_date(self) -> date:
        return self.last_install_date + timedelta(days=self.arrival_tail_days)


def _first_delays(rng: np.random.Generator, network: str, install_ts: np.ndarray, late_rate: float):
    """Return the first-arrival timestamp (datetime64[s]) of each postback of one network."""
    n = len(install_ts)
    if network == "NetA":
        hours = np.minimum(np.exp(rng.normal(np.log(2.0), 1.0, n)), 143.0)
        arrival = install_ts + np.maximum(np.rint(hours * 3600), 1).astype("timedelta64[s]")
    elif network == "NetB":
        # next 02:00 batch after the install; one install in ten waits for the following batch
        days = install_ts.astype("datetime64[D]")
        batch = days.astype("datetime64[s]") + np.timedelta64(2, "h")
        batch = np.where(batch <= install_ts, batch + np.timedelta64(1, "D"), batch)
        skipped = rng.random(n) < 0.10
        batch = batch + skipped.astype("int64") * np.timedelta64(1, "D")
        arrival = batch + rng.integers(0, 3600, n).astype("timedelta64[s]")
    else:
        u = rng.random(n)
        tail = 1.0 - (_PARETO_XM_HOURS / _PARETO_XMAX_HOURS) ** _PARETO_ALPHA
        hours = _PARETO_XM_HOURS * (1.0 - u * tail) ** (-1.0 / _PARETO_ALPHA)
        arrival = install_ts + np.maximum(np.rint(hours * 3600), 1).astype("timedelta64[s]")
    if network != "NetB":
        late = rng.random(n) < late_rate
        late_delay = rng.integers(6 * SECONDS_PER_DAY, MAX_DELAY_SECONDS + 1, n)
        arrival = np.where(late, install_ts + late_delay.astype("timedelta64[s]"), arrival)
    return arrival


def generate_postbacks(config: SynthConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return ``(truth, deliveries)``.

    ``truth`` has one row per unique postback with its first-arrival delay. ``deliveries`` has one
    row per landed delivery, redeliveries included, and the landing columns only.
    """
    rng = np.random.default_rng(config.seed)
    start = np.datetime64(config.start.isoformat(), "s")
    frames = []
    for day in range(config.install_days):
        for network, share in NETWORKS:
            n = int(rng.poisson(config.installs_per_day * share))
            offsets = rng.integers(0, SECONDS_PER_DAY, n).astype("timedelta64[s]")
            install_ts = start + np.timedelta64(day, "D") + offsets
            arrival = _first_delays(rng, network, install_ts, config.late_rate)
            low, high = _PAYOUT_RANGE[network]
            payout = rng.integers(low // 1000, high // 1000, n) * 1000
            campaign = rng.integers(1, _CAMPAIGNS_PER_NETWORK + 1, n)
            frames.append(
                pl.DataFrame(
                    {
                        "network": [network] * n,
                        "campaign_id": [f"{network.lower()}-c{c}" for c in campaign],
                        "install_ts": install_ts.astype("datetime64[us]"),
                        "arrival_ts": arrival.astype("datetime64[us]"),
                        "payout_micros": payout.astype("int64"),
                    }
                )
            )
    truth = pl.concat(frames).with_row_index("i")
    truth = truth.with_columns(
        pl.format("pb-{}", pl.col("i").cast(pl.String).str.zfill(6)).alias("postback_id")
    )
    truth = truth.rename({"arrival_ts": "first_arrival_ts"})

    first = truth.select(
        "postback_id",
        "network",
        "campaign_id",
        "install_ts",
        pl.col("first_arrival_ts").alias("arrival_ts"),
        "payout_micros",
    )
    redeliveries = _redeliveries(rng, truth, config.redelivery_rate)
    deliveries = pl.concat([first, redeliveries]).sort("arrival_ts", "postback_id")
    truth = truth.with_columns(
        pl.col("install_ts").dt.date().alias("event_date"),
        (pl.col("first_arrival_ts") - pl.col("install_ts"))
        .dt.total_seconds()
        .alias("delay_seconds"),
    ).select(
        "postback_id",
        "network",
        "campaign_id",
        "event_date",
        "install_ts",
        "first_arrival_ts",
        "delay_seconds",
        "payout_micros",
    )
    return truth.sort("postback_id"), deliveries


def _redeliveries(rng: np.random.Generator, truth: pl.DataFrame, rate: float) -> pl.DataFrame:
    """Same postback and payload delivered again in a later file, never later than nine days."""
    n = truth.height
    chosen = rng.random(n) < rate
    extra = rng.integers(3600, 36 * 3600 + 1, n)
    batch_jitter = rng.integers(0, 3600, n)
    sub = truth.filter(pl.Series(chosen))
    extra_s = pl.Series(extra[chosen])
    jitter_s = pl.Series(batch_jitter[chosen])
    is_b = sub["network"] == "NetB"
    general = sub["first_arrival_ts"] + pl.duration(seconds=extra_s)
    next_batch = sub["first_arrival_ts"].dt.truncate("1d") + pl.duration(
        days=1, hours=2, seconds=jitter_s
    )
    arrival = pl.select(pl.when(is_b).then(next_batch).otherwise(general).alias("a")).to_series()
    out = sub.with_columns(arrival.alias("arrival_ts")).select(
        "postback_id", "network", "campaign_id", "install_ts", "arrival_ts", "payout_micros"
    )
    limit = pl.col("install_ts") + pl.duration(seconds=MAX_DELAY_SECONDS)
    return out.filter(pl.col("arrival_ts") <= limit)


def write_landing(deliveries: pl.DataFrame, landing: Path, config: SynthConfig) -> tuple[int, int]:
    """Write deliveries as Parquet files by arrival hour.

    Returns ``(files written, rows in the file that landed twice)``.
    """
    landing = Path(landing)
    with_keys = deliveries.with_columns(
        pl.col("arrival_ts").dt.date().alias("_d"), pl.col("arrival_ts").dt.hour().alias("_h")
    )
    dup_day = config.start + timedelta(days=config.dup_file_day)
    files = 0
    dup_rows = 0
    for (arrival_date, hour), group in with_keys.partition_by(["_d", "_h"], as_dict=True).items():
        folder = landing / f"arrival_date={arrival_date.isoformat()}" / f"hour={hour:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        body = group.select(list(LANDING_SCHEMA)).sort("arrival_ts", "postback_id")
        name = f"postbacks-{arrival_date.isoformat()}-{hour:02d}"
        body.write_parquet(folder / f"{name}.parquet")
        files += 1
        if arrival_date == dup_day and hour == config.dup_file_hour:
            body.write_parquet(folder / f"{name}-retry.parquet")
            files += 1
            dup_rows = body.height
    if not dup_rows:
        raise ValueError("the configured duplicate-file hour holds no postbacks; pick another")
    return files, dup_rows


def generate(out: Path, config: SynthConfig) -> dict:
    """Write ``landing/`` and ``truth.parquet`` under ``out`` and return a summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    truth, deliveries = generate_postbacks(config)
    files, dup_rows = write_landing(deliveries, out / "landing", config)
    truth.write_parquet(out / "truth.parquet")
    summary = {
        "config": {k: str(v) for k, v in asdict(config).items()},
        "unique_postbacks": truth.height,
        "landed_rows": deliveries.height + dup_rows,
        "redelivered_rows": deliveries.height - truth.height,
        "duplicate_file_rows": dup_rows,
        "landing_files": files,
        "first_arrival_date": str(deliveries["arrival_ts"].min().date()),
        "last_arrival_date": str(deliveries["arrival_ts"].max().date()),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value)
