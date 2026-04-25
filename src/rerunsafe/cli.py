"""Command line interface: generate, profile, load, daily, backfill, reconcile, chaos."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path

import duckdb
import polars as pl
import typer

from rerunsafe import chaos as chaos_mod
from rerunsafe import jobs
from rerunsafe.landing import arrival_bounds, end_of_day, event_date_range, parse_now
from rerunsafe.late import reconcile as reconcile_ledger
from rerunsafe.late import refresh_late_ledger
from rerunsafe.load import load_partition
from rerunsafe.naive import naive_load_day
from rerunsafe.profile import DEFAULT_TARGET, profile_landing, render_markdown
from rerunsafe.store import open_warehouse
from rerunsafe.synth import SynthConfig, generate

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

LandingOpt = typer.Option(Path("data/landing"), "--landing", help="Landing zone directory.")
DbOpt = typer.Option(Path("data/warehouse.duckdb"), "--db", help="DuckDB warehouse file.")
LookbackOpt = typer.Option(10, "--lookback", min=0, help="Lookback window in days.")


class Strategy(StrEnum):
    rerunsafe = "rerunsafe"
    naive = "naive"


def _day(value: str) -> date:
    return date.fromisoformat(value)


def _latest_landed(landing: Path) -> datetime:
    """Default ``--now``: the end of the last day that has landed files."""
    bounds = arrival_bounds(landing)
    if bounds is None:
        raise typer.BadParameter(f"no landed files under {landing}")
    return end_of_day(bounds[1])


@app.command("generate")
def generate_data(
    out: Path = typer.Option(Path("data"), "--out", help="Writes <out>/landing and truth.parquet."),
    seed: int = typer.Option(7, "--seed"),
    small: bool = typer.Option(False, "--small", help="Tests-size data: 10 days x 100 installs."),
) -> None:
    """Generate the synthetic landing zone and its ground truth."""
    config = SynthConfig.small(seed) if small else SynthConfig(seed=seed)
    summary = generate(out, config)
    for key in ("unique_postbacks", "landed_rows", "redelivered_rows", "duplicate_file_rows"):
        typer.echo(f"{key}: {summary[key]}")
    typer.echo(f"landing_files: {summary['landing_files']} under {out / 'landing'}")


@app.command()
def profile(
    landing: Path = LandingOpt,
    target: float = typer.Option(DEFAULT_TARGET, "--target", min=0.0, max=1.0),
    out: Path = typer.Option(Path("reports/lateness.md"), "--out"),
) -> None:
    """Profile postback lateness and recommend a lookback."""
    result = profile_landing(landing, target)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(result))
    for p in result.networks:
        q = p.quantile_hours
        typer.echo(
            f"{p.network}: n={p.postbacks} p50={q['p50']:.1f}h p90={q['p90']:.1f}h "
            f"p99={q['p99']:.1f}h p99.9={q['p99.9']:.1f}h"
        )
    rec = result.recommended_lookback
    typer.echo(
        f"recommended lookback at target {target}: {rec if rec is not None else 'none <= 10'}"
    )
    typer.echo(f"wrote {out}")


@app.command()
def load(
    from_: str = typer.Option(..., "--from", help="First event date, YYYY-MM-DD."),
    to: str = typer.Option(..., "--to", help="Last event date, YYYY-MM-DD."),
    lookback: int = LookbackOpt,
    strategy: Strategy = typer.Option(Strategy.rerunsafe, "--strategy"),
    now: str | None = typer.Option(
        None, "--now", help="ISO time; default: end of the last landed day."
    ),
    landing: Path = LandingOpt,
    db: Path = DbOpt,
) -> None:
    """Load event dates [--from, --to]. The naive strategy runs on day D+1 for each date D."""
    start, end = _day(from_), _day(to)
    cutoff = parse_now(now) if now else _latest_landed(landing)
    with open_warehouse(db) as con:
        for i in range((end - start).days + 1):
            event_date = start + timedelta(days=i)
            if strategy is Strategy.naive:
                added = naive_load_day(con, landing, event_date + timedelta(days=1))
                typer.echo(f"{event_date} naive appended {added} rows")
            else:
                r = load_partition(con, landing, event_date, lookback, cutoff)
                typer.echo(f"{event_date} rows={r.row_count} hash={r.content_hash[:12]}")
        if strategy is Strategy.rerunsafe:
            late = refresh_late_ledger(con, landing, lookback, cutoff)
            typer.echo(f"late_beyond_horizon rows: {late}")


@app.command()
def daily(
    as_of: str = typer.Option(..., "--as-of", help="Run date, YYYY-MM-DD."),
    lookback: int = LookbackOpt,
    landing: Path = LandingOpt,
    db: Path = DbOpt,
) -> None:
    """Reload every event date whose horizon is open: as-of minus lookback through as-of minus 1."""
    with open_warehouse(db) as con:
        results = jobs.run_daily(con, landing, _day(as_of), lookback)
    typer.echo(f"reloaded {len(results)} partitions as of {as_of}")
    for r in results:
        typer.echo(f"{r.event_date} rows={r.row_count} hash={r.content_hash[:12]}")


@app.command()
def reconcile(
    db: Path = DbOpt,
    truth: Path | None = typer.Option(None, "--truth", help="truth.parquet, for a strategy table."),
    last: int = typer.Option(7, "--last", help="Event dates in the strategy table."),
) -> None:
    """List closed event dates that miss beyond-horizon postbacks; optionally compare strategies."""
    with open_warehouse(db) as con:
        rows = reconcile_ledger(con)
        if not rows:
            typer.echo("no closed event date is missing postbacks")
        else:
            typer.echo("event_date  installs_delta  payout_delta_usd  installs_loaded")
            for r in rows:
                typer.echo(
                    f"{r.event_date}  {r.installs_delta:14d}  {r.payout_delta_micros / 1e6:16.2f}"
                    f"  {r.installs_loaded:15d}"
                )
        if truth is not None:
            _strategy_table(con, truth, last)


def _strategy_table(con: duckdb.DuckDBPyConnection, truth: Path, last: int) -> None:
    frame = pl.read_parquet(truth)
    dates = sorted(frame["event_date"].unique().to_list())[-last:]
    expected = frame.filter(pl.col("event_date").is_in(dates)).group_by("network").len()
    typer.echo("")
    typer.echo(f"installs per network, event dates {dates[0]} to {dates[-1]}")
    typer.echo("network  naive  rerunsafe  truth")
    for network, truth_count in sorted(expected.iter_rows()):
        counts = []
        for table in ("installs_naive", "installs"):
            counts.append(
                con.execute(
                    f"SELECT count(*) FROM {table}"
                    " WHERE network = ? AND event_date BETWEEN ? AND ?",
                    [network, dates[0], dates[-1]],
                ).fetchone()[0]
            )
        typer.echo(f"{network}  {counts[0]}  {counts[1]}  {truth_count}")


@app.command()
def backfill(
    from_: str = typer.Option(..., "--from"),
    to: str = typer.Option(..., "--to"),
    lookback: int = LookbackOpt,
    now: str | None = typer.Option(None, "--now"),
    landing: Path = LandingOpt,
    db: Path = DbOpt,
) -> None:
    """Reload exactly the partitions in [--from, --to] that reconcile lists as short."""
    cutoff = parse_now(now) if now else _latest_landed(landing)
    with open_warehouse(db) as con:
        results = jobs.run_backfill(con, landing, _day(from_), _day(to), lookback, cutoff)
    typer.echo(f"backfilled {len(results)} partitions with lookback {lookback}")
    for r in results:
        typer.echo(f"{r.event_date} rows={r.row_count} hash={r.content_hash[:12]}")


@app.command()
def chaos(
    seeds: int = typer.Option(50, "--seeds", min=1),
    lookback: int = LookbackOpt,
    landing: Path = LandingOpt,
    out: Path = typer.Option(Path("reports/convergence.json"), "--out"),
) -> None:
    """Run random schedules of loads, reruns, backfills and failures; compare to a clean rebuild."""
    if event_date_range(landing) is None:
        raise typer.BadParameter(f"no landed files under {landing}")
    summary = chaos_mod.run_chaos(landing, seeds, lookback, out)
    typer.echo(f"schedules: {summary['schedules']}")
    typer.echo(f"successful loads: {summary['loads']}")
    typer.echo(f"injected failures: {summary['injected_failures']}")
    typer.echo(f"retries: {summary['retries']}")
    typer.echo(f"stale reruns: {summary['stale_runs']}")
    typer.echo(f"atomicity violations: {summary['atomicity_violations']}")
    typer.echo(f"divergences: {summary['divergences']}")
    typer.echo(f"wrote {out}")
    if summary["divergences"] or summary["atomicity_violations"]:
        raise typer.Exit(1)
