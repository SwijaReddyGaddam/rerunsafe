# rerunsafe

[![CI](https://github.com/SwijaReddyGaddam/rerunsafe/actions/workflows/ci.yml/badge.svg)](https://github.com/SwijaReddyGaddam/rerunsafe/actions/workflows/ci.yml)

![rerunsafe](assets/hero.png)

rerunsafe is a daily load of ad-install postbacks, built on Dagster and DuckDB, in which any mix of reruns, overlapping backfills and failed runs ends in the same table as a clean rebuild. Each event-date partition is rebuilt from every landed file inside its lookback window, deduplicated by `postback_id`, and swapped in with one delete and insert inside a single transaction. The lookback is not a guess: a lateness profiler sizes it from the measured postback delays, and postbacks that still arrive after a partition's horizon closed are recorded in a ledger that drives a targeted backfill. The data is synthetic and generated from a seed.

## The problem

A mobile app publisher pays ad networks per attributed install, and finance reconciles network invoices against the warehouse table of installs by network and day. Attribution postbacks arrive hours to days after the install: daily batch deliveries, retries and privacy-delayed postbacks. A job that loads "yesterday's arrivals" once therefore undercounts recent days. The usual fixes, append-mode reruns and ad-hoc backfills, double-count redelivered postbacks or replace a partition with a partial one, and after a few incidents nobody can say whether a rerun made the numbers better or worse.

## How it works

```mermaid
flowchart LR
    G["Synthetic generator<br/>3 networks, redeliveries,<br/>a file landed twice"] --> L[("Landing Parquet<br/>by arrival hour")]
    L --> P["Lateness profiler<br/>delay quantiles, C(L)"]
    P -->|"recommended lookback"| W
    subgraph W ["Event-date partition loader"]
        direction TB
        R["Read arrival dates<br/>D to D + lookback"] --> DD["Dedup by postback_id<br/>earliest arrival"]
        DD --> SW["DELETE + INSERT + ledger row<br/>one transaction"]
    end
    L --> R
    SW --> I[("installs")]
    SW --> LG[("_load_ledger")]
    I --> S["daily_network_spend"]
    I --> C["Asset checks<br/>unique id, ledger hash,<br/>completeness vs landing"]
    L --> LB[("late_beyond_horizon")]
    LB --> RC["reconcile"]
    RC -->|"closed dates still short"| BF["backfill, longer lookback"]
    BF --> W
```

The unit of work is one event date. `load_partition(con, landing, event_date, lookback_days, now)` reads every landed file whose arrival date is in `[event_date, event_date + lookback_days]` and whose arrival time is at or before `now`, keeps the rows installed on `event_date`, keeps the earliest arrival of each `postback_id` (ties broken by file path), and replaces the partition. The same transaction writes a `_load_ledger` row holding the run id, the lookback, the row count and a sha256 over the partition's rows sorted by `postback_id`. An exception anywhere before the commit rolls back the delete, the insert and the ledger row together.

Because a partition depends only on the landed files in its window, order does not matter. The daily run as of day D reloads event dates D-1 back to D-lookback; once D passes `event_date + lookback_days` nothing in the window can change, so the partition stops changing. Postbacks whose first arrival falls after that horizon go to `late_beyond_horizon`; `reconcile` lists the closed event dates still missing them and `backfill` reloads exactly those partitions with a longer lookback.

## Quick start

```bash
uv venv --python 3.14 .venv   # any Python 3.11+ works
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

rerunsafe generate                       # data/landing/... and data/truth.parquet
rerunsafe profile                        # reports/lateness.md and a recommended lookback
rerunsafe load --from 2026-01-01 --to 2026-01-30 --lookback 10
rerunsafe load --from 2026-01-01 --to 2026-01-30 --strategy naive
rerunsafe reconcile --truth data/truth.parquet --last 7
rerunsafe daily --as-of 2026-01-20 --db data/daily.duckdb
rerunsafe chaos --seeds 50               # reports/convergence.json

# beyond-horizon postbacks: load with a short lookback, then repair
rerunsafe load --from 2026-01-01 --to 2026-01-30 --lookback 2 --db data/short.duckdb
rerunsafe reconcile --db data/short.duckdb
rerunsafe backfill --from 2026-01-01 --to 2026-01-30 --lookback 10 --db data/short.duckdb

pytest -q
```

`--landing` (default `data/landing`) and `--db` (default `data/warehouse.duckdb`) apply to every command that touches data. `--now` defaults to the end of the last landed day. For the naive strategy, `--from` and `--to` are event dates and the run for date D executes on day D+1.

To run the Dagster definitions, point `RERUNSAFE_LANDING` and `RERUNSAFE_DB` at the landing zone and warehouse and start `dagster dev -m rerunsafe.defs`. Run configuration for `installs` takes `lookback_days` (default 10) and an optional `as_of` timestamp; a timestamp with an offset is converted to UTC.

Backfills must be serialised. A DuckDB file has one writing process, and Dagster launches one run per partition of a backfill, possibly in parallel processes. The definitions help in three ways: both assets share the pool `duckdb_warehouse`, steps run with the in-process executor, and the warehouse connection waits up to 30 seconds for a lock held by another run instead of failing. For a large backfill, also cap the pool so runs queue instead of waiting on the lock: `dagster instance concurrency set duckdb_warehouse 1`. The suite starts four runs in parallel against one file to check this.

## Example output

All of this comes from running the commands above on the seeded data (seed 7: 12,128 unique postbacks, 312 redeliveries, about 2.6% against a 3% target rate, and a 14-row hour file that landed twice).

Lateness profile, from `rerunsafe profile` (`reports/lateness.md` has the full curve and the arrival-hour histogram):

| network | postbacks | p50 | p99 | p99.9 | completeness at recommended lookback (9 days) |
|---|---|---|---|---|---|
| NetA | 4854 | 2.0 h | 27.0 h | 8.3 d | 1.0000 |
| NetB | 3664 | 14.0 h | 45.6 h | 2.0 d | 1.0000 |
| NetC | 3610 | 7.4 h | 6.6 d | 8.7 d | 1.0000 |
| all | 12128 | 5.7 h | 3.7 d | 8.5 d | 1.0000 |

All 3,664 NetB arrivals are in hour 02. The pooled completeness is 0.9979 at 8 days and 1.0000 at 9, so 9 is the smallest lookback that meets the 0.999 target.

Installs per network for the last seven event dates (2026-01-24 to 2026-01-30), from `rerunsafe reconcile --truth data/truth.parquet --last 7`:

| network | naive | rerunsafe | truth |
|---|---|---|---|
| NetA | 1089 | 1075 | 1075 |
| NetB | 759 | 826 | 826 |
| NetC | 791 | 856 | 856 |

The naive strategy over-counts NetA, where redeliveries land inside its one-day window, and under-counts NetB and NetC, whose postbacks arrive after it.

A lookback of 2 leaves postbacks beyond the horizon. After `load --lookback 2` the ledger holds 197 of them, and `reconcile` starts like this:

```
event_date  installs_delta  payout_delta_usd  installs_loaded
2026-01-01               6              7.18              397
2026-01-02               6              6.90              421
2026-01-03               6              8.10              370
2026-01-04               8             12.64              396
```

`backfill --lookback 10` reloads the 30 listed partitions, after which `reconcile` prints `no closed event date is missing postbacks` and the table equals truth.

Chaos harness, from `rerunsafe chaos --seeds 50` (per-seed hashes are in `reports/convergence.json`):

```
schedules: 50
successful loads: 28122
injected failures: 6963
retries: 6963
stale reruns: 760
atomicity violations: 0
divergences: 0
```

## Design decisions

**Rebuild a partition from its window instead of patching it.** Every load re-reads the whole lookback window and replaces the partition, so a rerun cannot double-count and a partial run cannot leave a partial partition behind. The price is that each load costs in proportion to the lookback, not to the new data, and the daily run reloads `lookback` partitions to pick up a handful of late rows. At this volume that is a few milliseconds per partition; at much larger volume it would need an incremental path that preserves the same function.

**Size the lookback from the measured delay distribution.** The profiler reports C(L), the share of postbacks with delay at most L days, and recommends the smallest L that reaches a target (0.999 by default). A calendar-date window is at least as wide as a delay of L days, so C(L) is a lower bound on what the loader reads. The cost of a longer window is a longer open horizon, so finance sees recent days change for longer. The target accepts that a small share can still be late, which the next decision covers.

**Record what the horizon misses instead of dropping it.** `late_beyond_horizon` holds postbacks whose earliest arrival came after their event date's horizon closed. A redelivery after the horizon of a postback that already arrived in time does not count. `reconcile` anti-joins the ledger against `installs`, so a date leaves the list as soon as a backfill has loaded its rows, and the backfill takes a lookback argument because the right window for repair is the maximum measured delay, not the daily one. The ledger is rebuilt from the landing files by the load and daily commands rather than maintained incrementally, which keeps it a pure function of the files at the cost of scanning the landing zone each time.

**Keep uniqueness out of the table definition.** `installs` has no primary key. Deduplication happens in the loader, and `unique_postback_id` verifies it, which is also the check the naive strategy fails. The checks are table-wide rather than per partition, and `_load_ledger` carries an extra `as_of_ts` column so `completeness_vs_landing` can recount the same window the load saw. The checks are blocking, so a failing check stops `daily_network_spend` from running.

**Earliest arrival wins, ties go to the file path.** A redelivery carries the same payload, so any copy would produce the same row; choosing the earliest arrival and then the path makes the choice deterministic when two files hold the same arrival time, as with the file that landed twice. A redelivery that corrected a payout would be ignored. Nothing here models corrections.

**Test the convergence claim, not the mechanism.** The chaos harness drives `load_partition` directly with a seeded schedule of daily loads, reruns, overlapping backfills in shuffled order and stale reruns and failures injected after the delete, after the insert and after the ledger write. Failed loads are retried, and after each failure the harness checks that the partition and ledger are unchanged. Convergence at the end of a schedule leans partly on structure: the daily job reloads every partition on the day its horizon closes, so the harness mainly shows that nothing done in between can damage other partitions or outlive that closing load. A stale run, one whose `now` is earlier than data already loaded, is therefore only aimed at partitions that are still open; a stale run against a closed partition is not repaired by the daily job and needs a rerun or backfill with the current time. After each injected failure the harness compares the whole `installs` table and the ledger row count with their state before the attempt. The harness is sequential. DuckDB allows one writer per file, so concurrent runs are serialised by the warehouse lock (see Quick start) rather than by the loader.

## Testing

```bash
pytest -q
```

The suite generates the tests-size dataset (10 install days of about 100 installs) once per session and runs offline. It covers the generator's injected patterns, loading against `truth.parquet`, rerun hashes and ledger rows, rollback at each injected failure point, dedup and tie-breaking on hand-built files, the naive strategy's exact error, the beyond-horizon ledger with lookback 2 and the backfill that repairs it, the profiler's guarantees, 20 chaos seeds (plus a check that the atomicity test fails a deliberately non-atomic load), an in-process Dagster `materialize` that must match a direct `load_partition` hash, four parallel Dagster runs against one warehouse file, and the CLI end to end. Dagster's own preview and deprecation warnings are filtered in `pyproject.toml`; everything else is an error.

## Project layout

```
src/rerunsafe/
  synth.py     seeded generator: landing Parquet and truth.parquet
  landing.py   landing-zone layout, file listing, cached file reads
  store.py     DuckDB schema, canonical row and table hashes
  load.py      load_partition: window read, dedup, atomic swap, ledger row
  jobs.py      daily run, range reload, targeted backfill
  late.py      late_beyond_horizon and reconcile
  naive.py     the append-only strategy kept for comparison
  checks.py    the three data checks as plain functions
  profile.py   lateness profiler and lookback recommendation
  chaos.py     failure-injecting schedule harness
  defs.py      Dagster assets, resources and asset checks
  cli.py       Typer CLI
tests/         pytest suite
reports/       sample lateness profile and chaos convergence report
```

## License

MIT. See `LICENSE`.

## Maintainer

Maintained by **Swija Reddy Gaddam**, Business & Data Analyst, with a focus on data quality, analytics, and reliable data workflows.

- GitHub: [SwijaReddyGaddam](https://github.com/SwijaReddyGaddam)
- Email: [swijareddy21@gmail.com](mailto:swijareddy21@gmail.com)