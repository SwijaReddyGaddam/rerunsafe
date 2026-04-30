"""Lateness profiler: how late do postbacks arrive, and how long a lookback is enough."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from rerunsafe.landing import all_files, read_files

QUANTILES = (("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("p99.9", 0.999))
MAX_LOOKBACK = 10
DEFAULT_TARGET = 0.999


@dataclass(frozen=True)
class DelayProfile:
    network: str
    postbacks: int
    quantile_hours: dict[str, float]
    hour_histogram: list[int]
    completeness: list[float]  # index L = share of postbacks with delay <= L days


@dataclass(frozen=True)
class LatenessProfile:
    networks: list[DelayProfile]
    pooled: DelayProfile
    target: float
    recommended_lookback: int | None


def first_arrivals(landing: Path, now: datetime | None = None) -> pl.DataFrame:
    """One row per postback: its earliest landed arrival and the delay behind it, in seconds."""
    files = all_files(landing, now)
    if not files:
        return pl.DataFrame(
            schema={
                "postback_id": pl.String,
                "network": pl.String,
                "arrival_hour": pl.Int8,
                "delay_seconds": pl.Float64,
            }
        )
    frame = pl.from_arrow(read_files(files))
    if now is not None:
        frame = frame.filter(pl.col("arrival_ts") <= now)
    return (
        frame.sort("arrival_ts", "filename")
        .unique(subset="postback_id", keep="first", maintain_order=True)
        .select(
            "postback_id",
            "network",
            pl.col("arrival_ts").dt.hour().cast(pl.Int8).alias("arrival_hour"),
            (pl.col("arrival_ts") - pl.col("install_ts")).dt.total_seconds().alias("delay_seconds"),
        )
    )


def _profile(network: str, frame: pl.DataFrame) -> DelayProfile:
    delays = frame["delay_seconds"].to_numpy()
    hours = frame["arrival_hour"].to_numpy()
    n = len(delays)
    quantiles = {
        name: float(np.quantile(delays, q) / 3600.0) if n else float("nan") for name, q in QUANTILES
    }
    histogram = [int((hours == h).sum()) for h in range(24)]
    completeness = [
        float((delays <= days * 86_400).sum() / n) if n else 0.0 for days in range(MAX_LOOKBACK + 1)
    ]
    return DelayProfile(network, n, quantiles, histogram, completeness)


def recommend_lookback(completeness: list[float], target: float) -> int | None:
    """The smallest L with C(L) >= target, or None if even the longest lookback falls short."""
    for days, share in enumerate(completeness):
        if share >= target:
            return days
    return None


def profile_landing(
    landing: Path, target: float = DEFAULT_TARGET, now: datetime | None = None
) -> LatenessProfile:
    frame = first_arrivals(landing, now)
    networks = [
        _profile(name, frame.filter(pl.col("network") == name))
        for name in sorted(frame["network"].unique().to_list())
    ]
    pooled = _profile("all", frame)
    return LatenessProfile(
        networks, pooled, target, recommend_lookback(pooled.completeness, target)
    )


def _fmt_hours(hours: float) -> str:
    if hours != hours:
        return "n/a"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} d"


def render_markdown(profile: LatenessProfile) -> str:
    rec = profile.recommended_lookback
    lines = ["# Postback lateness", ""]
    lines.append(
        f"Recommended lookback at completeness target {profile.target:.3f}: "
        + (f"**{rec} days**." if rec is not None else f"none within {MAX_LOOKBACK} days.")
    )
    lines += ["", "## Delay quantiles (arrival minus install, first arrival of each postback)", ""]
    header = ["network", "postbacks", *(name for name, _ in QUANTILES)]
    header.append("completeness at recommended lookback")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for p in [*profile.networks, profile.pooled]:
        at_rec = f"{p.completeness[rec]:.4f}" if rec is not None else "n/a"
        cells = [
            p.network,
            str(p.postbacks),
            *(_fmt_hours(p.quantile_hours[n]) for n, _ in QUANTILES),
        ]
        lines.append("| " + " | ".join([*cells, at_rec]) + " |")
    lines += ["", "## Completeness curve C(L): share of postbacks with delay <= L days", ""]
    names = [p.network for p in profile.networks] + [profile.pooled.network]
    lines.append("| L (days) | " + " | ".join(names) + " |")
    lines.append("|---|" + "|".join(["---"] * len(names)) + "|")
    for days in range(MAX_LOOKBACK + 1):
        values = [p.completeness[days] for p in [*profile.networks, profile.pooled]]
        lines.append(f"| {days} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines += ["", "## Arrival-hour histogram (UTC hour of first arrival)", ""]
    lines.append("| hour | " + " | ".join(names) + " |")
    lines.append("|---|" + "|".join(["---"] * len(names)) + "|")
    for hour in range(24):
        values = [p.hour_histogram[hour] for p in [*profile.networks, profile.pooled]]
        lines.append(f"| {hour:02d} | " + " | ".join(str(v) for v in values) + " |")
    return "\n".join(lines) + "\n"
