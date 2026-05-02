from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from datetime import datetime

import dagster as dg
import duckdb
import pytest

from rerunsafe import defs as D
from rerunsafe.landing import parse_now
from rerunsafe.store import connect

HOLDER = textwrap.dedent(
    """
    import sys, time, duckdb
    con = duckdb.connect(sys.argv[1])
    print("ready", flush=True)
    time.sleep(float(sys.argv[2]))
    con.close()
    """
)

MATERIALIZE = textwrap.dedent(
    """
    import sys
    import dagster as dg
    from rerunsafe import defs as D
    result = dg.materialize(
        [D.installs, D.daily_network_spend],
        partition_key=sys.argv[3],
        resources={
            "duckdb": D.DuckDBResource(path=sys.argv[1]),
            "landing": D.LandingResource(path=sys.argv[2]),
        },
        run_config={"ops": {"installs": {"config": {"as_of": "2026-03-01T00:00:00"}}}},
        raise_on_error=False,
    )
    sys.exit(0 if result.success else 1)
    """
)


def start_holder(path, seconds):
    proc = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path), str(seconds)], stdout=subprocess.PIPE, text=True
    )
    assert proc.stdout.readline().strip() == "ready"
    return proc


def finish(proc):
    code = proc.wait(timeout=60)
    errors = proc.stderr.read() if proc.stderr else ""
    for stream in (proc.stdout, proc.stderr):
        if stream:
            stream.close()
    return code, errors


def test_connect_waits_for_a_lock_held_by_another_process(tmp_path):
    path = tmp_path / "w.duckdb"
    holder = start_holder(path, 1.5)
    started = time.monotonic()
    con = connect(path)
    waited = time.monotonic() - started
    con.close()
    assert finish(holder)[0] == 0
    assert waited >= 0.8


def test_connect_gives_up_with_the_lock_error_after_the_timeout(tmp_path):
    path = tmp_path / "w.duckdb"
    holder = start_holder(path, 2.0)
    try:
        with pytest.raises(duckdb.IOException, match="lock"):
            connect(path, lock_timeout=0.3)
    finally:
        finish(holder)


def test_parallel_runs_of_different_partitions_share_one_warehouse_file(tmp_path, small_landing):
    path = tmp_path / "w.duckdb"
    connect(path).close()
    partitions = ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", MATERIALIZE, str(path), str(small_landing), key],
            stderr=subprocess.PIPE,
            text=True,
        )
        for key in partitions
    ]
    outputs = [finish(p) for p in procs]
    assert [code for code, _ in outputs] == [0] * len(partitions), outputs
    con = connect(path)
    loaded = {r[0] for r in con.execute("SELECT DISTINCT event_date FROM _load_ledger").fetchall()}
    assert {d.isoformat() for d in loaded} == set(partitions)
    spend_dates = con.execute(
        "SELECT count(DISTINCT event_date) FROM daily_network_spend"
    ).fetchone()
    assert spend_dates[0] == len(partitions)


def test_definitions_run_steps_in_process_and_share_a_warehouse_pool():
    assert D.defs.executor is dg.in_process_executor
    for asset in (D.installs, D.daily_network_spend):
        assert {spec.key: spec for spec in asset.specs}  # asset is defined
        assert asset.op.pool == D.WAREHOUSE_POOL


def test_parse_now_converts_offsets_to_naive_utc():
    assert parse_now("2026-03-01T05:30:00+05:30") == datetime(2026, 3, 1, 0, 0)
    assert parse_now("2026-03-01T00:00:00Z") == datetime(2026, 3, 1, 0, 0)
    assert parse_now("2026-03-01T00:00:00") == datetime(2026, 3, 1, 0, 0)
    assert parse_now("2026-02-28T20:00:00-04:00") == datetime(2026, 3, 1, 0, 0)
