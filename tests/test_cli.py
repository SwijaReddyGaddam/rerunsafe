from __future__ import annotations

import json

from typer.testing import CliRunner

from rerunsafe.cli import app

runner = CliRunner()


def invoke(*args):
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_end_to_end_with_a_short_lookback(tmp_path):
    data, db = tmp_path / "data", tmp_path / "w.duckdb"
    invoke("generate", "--small", "--out", data)
    landing = data / "landing"
    out = invoke(
        "load",
        "--from",
        "2026-01-01",
        "--to",
        "2026-01-10",
        "--lookback",
        2,
        "--landing",
        landing,
        "--db",
        db,
    )
    assert "late_beyond_horizon rows:" in out
    listing = invoke("reconcile", "--db", db)
    assert "installs_delta" in listing
    late_dates = [line.split()[0] for line in listing.splitlines()[1:] if line.strip()]
    assert late_dates
    fixed = invoke(
        "backfill",
        "--from",
        "2026-01-01",
        "--to",
        "2026-01-31",
        "--lookback",
        10,
        "--landing",
        landing,
        "--db",
        db,
    )
    assert f"backfilled {len(late_dates)} partitions" in fixed
    assert "no closed event date" in invoke("reconcile", "--db", db)


def test_strategy_table_compares_naive_rerunsafe_and_truth(tmp_path):
    data, db = tmp_path / "data", tmp_path / "w.duckdb"
    invoke("generate", "--small", "--out", data)
    args = ["--from", "2026-01-01", "--to", "2026-01-10", "--landing", data / "landing", "--db", db]
    invoke("load", *args, "--strategy", "naive")
    invoke("load", *args, "--lookback", 10)
    table = invoke("reconcile", "--db", db, "--truth", data / "truth.parquet", "--last", 7)
    rows = [line.split() for line in table.splitlines() if line.startswith("Net")]
    assert len(rows) == 3
    assert all(r[2] == r[3] for r in rows)  # rerunsafe equals truth
    assert any(r[1] != r[3] for r in rows)  # naive does not


def test_daily_profile_and_chaos_commands(tmp_path):
    data, db = tmp_path / "data", tmp_path / "w.duckdb"
    invoke("generate", "--small", "--out", data)
    out = invoke(
        "daily", "--as-of", "2026-01-06", "--lookback", 3, "--landing", data / "landing", "--db", db
    )
    assert "reloaded 3 partitions" in out
    report = tmp_path / "lateness.md"
    text = invoke("profile", "--landing", data / "landing", "--out", report)
    assert "recommended lookback" in text and report.read_text().startswith("# Postback lateness")
    convergence = tmp_path / "convergence.json"
    summary = invoke("chaos", "--seeds", 2, "--landing", data / "landing", "--out", convergence)
    assert "divergences: 0" in summary
    assert json.loads(convergence.read_text())["schedules"] == 2


def test_now_with_an_offset_selects_the_same_files_as_the_utc_spelling(tmp_path):
    data = tmp_path / "data"
    invoke("generate", "--small", "--out", data)
    hashes = []
    for name, now in (("a", "2026-01-03T12:00:00"), ("b", "2026-01-03T17:30:00+05:30")):
        out = invoke(
            "load",
            "--from",
            "2026-01-01",
            "--to",
            "2026-01-01",
            "--lookback",
            10,
            "--now",
            now,
            "--landing",
            data / "landing",
            "--db",
            tmp_path / f"{name}.duckdb",
        )
        hashes.append(out.splitlines()[0])
    assert hashes[0] == hashes[1]
