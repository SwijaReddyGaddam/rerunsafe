from __future__ import annotations

from datetime import datetime

import dagster as dg

from rerunsafe import defs as D
from rerunsafe.load import load_partition
from rerunsafe.store import connect

PARTITION = "2026-01-04"
AS_OF = "2026-03-01T00:00:00"


def resources(tmp_path, landing):
    return {
        "duckdb": D.DuckDBResource(path=str(tmp_path / "warehouse.duckdb")),
        "landing": D.LandingResource(path=str(landing)),
    }


def run_config(lookback=10):
    return {"ops": {"installs": {"config": {"lookback_days": lookback, "as_of": AS_OF}}}}


def test_definitions_load_and_attach_three_checks_to_installs():
    defs = D.defs
    keys = set(defs.resolve_asset_graph().asset_check_keys)
    names = {k.name for k in keys}
    assert names == {"unique_postback_id", "ledger_hash_matches_table", "completeness_vs_landing"}
    assert all(k.asset_key == dg.AssetKey("installs") for k in keys)
    assert {dg.AssetKey("installs"), dg.AssetKey("daily_network_spend")} <= set(
        defs.resolve_asset_graph().get_all_asset_keys()
    )


def test_installs_is_daily_partitioned_and_read_across_the_lookback_inside_the_asset():
    assert isinstance(D.installs.partitions_def, dg.DailyPartitionsDefinition)
    assert D.installs.partitions_def.get_partition_keys()[0] == D.PARTITIONS_START
    spend_deps = D.daily_network_spend.asset_deps
    assert list(spend_deps[dg.AssetKey("daily_network_spend")]) == [dg.AssetKey("installs")]


def test_materialize_passes_all_checks_and_matches_a_direct_load(tmp_path, small_landing):
    result = dg.materialize(
        [D.installs, D.daily_network_spend, *D.ASSET_CHECKS],
        partition_key=PARTITION,
        resources=resources(tmp_path, small_landing),
        run_config=run_config(),
    )
    assert result.success
    evaluations = result.get_asset_check_evaluations()
    assert {e.check_name for e in evaluations} == {
        "unique_postback_id",
        "ledger_hash_matches_table",
        "completeness_vs_landing",
    }
    assert all(e.passed for e in evaluations)

    materialization = result.get_asset_materialization_events()[0].materialization
    dagster_hash = materialization.metadata["content_hash"].value

    direct = connect()
    expected = load_partition(
        direct, small_landing, datetime(2026, 1, 4).date(), 10, datetime.fromisoformat(AS_OF)
    )
    assert dagster_hash == expected.content_hash

    warehouse = connect(tmp_path / "warehouse.duckdb")
    ledger = warehouse.execute("SELECT content_hash, lookback_days FROM _load_ledger").fetchall()
    spend = warehouse.execute("SELECT sum(installs) FROM daily_network_spend").fetchone()[0]
    assert ledger == [(expected.content_hash, 10)]
    assert spend == expected.row_count


def test_rematerializing_a_partition_is_idempotent(tmp_path, small_landing):
    for _ in range(2):
        assert dg.materialize(
            [D.installs, D.daily_network_spend, *D.ASSET_CHECKS],
            partition_key=PARTITION,
            resources=resources(tmp_path, small_landing),
            run_config=run_config(),
        ).success
    warehouse = connect(tmp_path / "warehouse.duckdb")
    hashes = {r[0] for r in warehouse.execute("SELECT content_hash FROM _load_ledger").fetchall()}
    assert len(hashes) == 1
    assert warehouse.execute("SELECT count(*) FROM _load_ledger").fetchone()[0] == 2
    assert warehouse.execute("SELECT count(*) FROM daily_network_spend").fetchone()[0] == 3


def test_a_failing_check_blocks_the_run(tmp_path, small_landing):
    res = resources(tmp_path, small_landing)
    dg.materialize([D.installs], partition_key=PARTITION, resources=res, run_config=run_config())
    warehouse = connect(tmp_path / "warehouse.duckdb")
    warehouse.execute("UPDATE installs SET payout_micros = 1")
    warehouse.close()
    result = dg.materialize(
        [D.installs, D.daily_network_spend, *D.ASSET_CHECKS],
        partition_key="2026-01-05",
        resources=res,
        run_config=run_config(),
        raise_on_error=False,
    )
    failed = {e.check_name for e in result.get_asset_check_evaluations() if not e.passed}
    assert failed == {"ledger_hash_matches_table"}
    assert not result.success


def test_as_of_with_an_offset_loads_the_same_partition_as_its_utc_spelling(tmp_path, small_landing):
    hashes = []
    for name, as_of in (("utc", "2026-01-03T12:00:00"), ("offset", "2026-01-03T17:30:00+05:30")):
        result = dg.materialize(
            [D.installs],
            partition_key="2026-01-01",
            resources={
                "duckdb": D.DuckDBResource(path=str(tmp_path / f"{name}.duckdb")),
                "landing": D.LandingResource(path=str(small_landing)),
            },
            run_config={"ops": {"installs": {"config": {"lookback_days": 10, "as_of": as_of}}}},
        )
        hashes.append(
            result.get_asset_materialization_events()[0]
            .materialization.metadata["content_hash"]
            .value
        )
    assert hashes[0] == hashes[1]
