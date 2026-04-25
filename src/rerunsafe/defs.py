"""Dagster definitions: the partitioned ``installs`` asset, its spend rollup and three checks."""

import os
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import dagster as dg

from rerunsafe import checks
from rerunsafe.landing import parse_now
from rerunsafe.load import load_partition
from rerunsafe.store import connect

PARTITIONS_START = "2026-01-01"
DEFAULT_LOOKBACK_DAYS = 10

daily_partitions = dg.DailyPartitionsDefinition(start_date=PARTITIONS_START)

# One warehouse file has one writing process. A backfill launches one run per partition, possibly
# in parallel processes, so the assets share a pool (set its limit to 1 on the instance with
# ``dagster instance concurrency set duckdb_warehouse 1``), runs execute their steps in-process,
# and ``store.connect`` waits for a lock held by another run instead of failing.
WAREHOUSE_POOL = "duckdb_warehouse"


class DuckDBResource(dg.ConfigurableResource):
    """The warehouse file; every use opens and closes its own connection."""

    path: str = "data/warehouse.duckdb"

    @contextmanager
    def connection(self):
        con = connect(self.path)
        try:
            yield con
        finally:
            con.close()


class LandingResource(dg.ConfigurableResource):
    """Root of the landing zone of Parquet files by arrival hour."""

    path: str = "data/landing"

    @property
    def root(self) -> Path:
        return Path(self.path)


class InstallsConfig(dg.Config):
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    # ISO timestamp the run treats as "now"; unset means the wall clock (UTC)
    as_of: str | None = None


def _now(config: InstallsConfig) -> datetime:
    if config.as_of:
        return parse_now(config.as_of)
    return datetime.now(UTC).replace(tzinfo=None)


@dg.asset(partitions_def=daily_partitions, group_name="installs", pool=WAREHOUSE_POOL)
def installs(
    context: dg.AssetExecutionContext,
    config: InstallsConfig,
    duckdb: DuckDBResource,
    landing: LandingResource,
) -> dg.MaterializeResult:
    """One event date of installs, rebuilt from every landed file inside its lookback window."""
    event_date = date.fromisoformat(context.partition_key)
    with duckdb.connection() as con:
        result = load_partition(
            con,
            landing.root,
            event_date,
            config.lookback_days,
            _now(config),
            run_id=context.run.run_id,
        )
    return dg.MaterializeResult(
        metadata={
            "content_hash": result.content_hash,
            "row_count": result.row_count,
            "lookback_days": result.lookback_days,
            "max_arrival_ts": str(result.max_arrival_ts),
        }
    )


@dg.asset(
    partitions_def=daily_partitions, deps=[installs], group_name="installs", pool=WAREHOUSE_POOL
)
def daily_network_spend(context: dg.AssetExecutionContext, duckdb: DuckDBResource) -> None:
    """Installs and payout by event date and network, replaced for this partition atomically."""
    event_date = date.fromisoformat(context.partition_key)
    with duckdb.connection() as con:
        con.begin()
        try:
            con.execute("DELETE FROM daily_network_spend WHERE event_date = ?", [event_date])
            con.execute(
                """
                INSERT INTO daily_network_spend
                SELECT event_date, network, count(*), sum(payout_micros)::BIGINT
                FROM installs WHERE event_date = ? GROUP BY event_date, network
                """,
                [event_date],
            )
            con.commit()
        except BaseException:
            con.rollback()
            raise


def _result(outcome: checks.CheckOutcome) -> dg.AssetCheckResult:
    return dg.AssetCheckResult(passed=outcome.passed, metadata=outcome.detail)


@dg.asset_check(asset=installs, blocking=True)
def unique_postback_id(duckdb: DuckDBResource) -> dg.AssetCheckResult:
    with duckdb.connection() as con:
        return _result(checks.check_unique_postback_id(con))


@dg.asset_check(asset=installs, blocking=True)
def ledger_hash_matches_table(duckdb: DuckDBResource) -> dg.AssetCheckResult:
    with duckdb.connection() as con:
        return _result(checks.check_ledger_hash_matches_table(con))


@dg.asset_check(asset=installs, blocking=True)
def completeness_vs_landing(
    duckdb: DuckDBResource, landing: LandingResource
) -> dg.AssetCheckResult:
    with duckdb.connection() as con:
        return _result(checks.check_completeness_vs_landing(con, landing.root))


ASSET_CHECKS = [unique_postback_id, ledger_hash_matches_table, completeness_vs_landing]

defs = dg.Definitions(
    assets=[installs, daily_network_spend],
    asset_checks=ASSET_CHECKS,
    executor=dg.in_process_executor,
    resources={
        "duckdb": DuckDBResource(path=os.environ.get("RERUNSAFE_DB", "data/warehouse.duckdb")),
        "landing": LandingResource(path=os.environ.get("RERUNSAFE_LANDING", "data/landing")),
    },
)
