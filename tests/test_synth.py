from __future__ import annotations

import polars as pl
from conftest import landed_rows

from rerunsafe.synth import LANDING_SCHEMA, SynthConfig, generate, generate_postbacks


def test_generator_is_deterministic():
    a_truth, a_deliveries = generate_postbacks(SynthConfig.small(seed=3))
    b_truth, b_deliveries = generate_postbacks(SynthConfig.small(seed=3))
    c_truth, _ = generate_postbacks(SynthConfig.small(seed=4))
    assert a_truth.equals(b_truth) and a_deliveries.equals(b_deliveries)
    assert not a_truth.equals(c_truth)


def test_full_size_is_about_twelve_thousand_postbacks(full_data):
    truth = pl.read_parquet(full_data / "truth.parquet")
    assert 11_500 <= truth.height <= 12_600
    assert sorted(truth["network"].unique()) == ["NetA", "NetB", "NetC"]
    assert truth["event_date"].n_unique() == 30
    assert truth["postback_id"].n_unique() == truth.height


def test_landing_layout_columns_and_integer_payouts(small_landing):
    files = sorted(small_landing.glob("arrival_date=*/hour=*/*.parquet"))
    assert files
    first = files[0]
    assert first.parent.name.startswith("hour=") and first.parent.parent.name.startswith(
        "arrival_date="
    )
    frame = pl.read_parquet(first, hive_partitioning=False)
    assert dict(frame.schema) == dict(LANDING_SCHEMA)
    assert frame.schema["payout_micros"] == pl.Int64


def test_every_row_sits_in_the_folder_of_its_arrival_hour(small_landing):
    frame = landed_rows(small_landing)
    for path, arrival in frame.select("path", "arrival_ts").unique("path").iter_rows():
        assert f"arrival_date={arrival.date().isoformat()}/hour={arrival.hour:02d}/" in path


def test_netb_arrives_in_one_batch_hour_and_nothing_exceeds_nine_days(full_data):
    truth = pl.read_parquet(full_data / "truth.parquet")
    landed = landed_rows(full_data / "landing")
    assert set(landed.filter(pl.col("network") == "NetB")["arrival_ts"].dt.hour()) == {2}
    assert truth["delay_seconds"].max() <= 9 * 86_400
    assert (
        landed.select((pl.col("arrival_ts") - pl.col("install_ts")).dt.total_seconds().max()).item()
        <= 9 * 86_400
    )
    late = truth.filter(pl.col("delay_seconds") >= 6 * 86_400)
    assert 0 < late.height < 0.02 * truth.height
    assert set(late["network"]) <= {"NetA", "NetC"}


def test_redeliveries_repeat_the_payload_later_in_a_different_file(full_data):
    truth = pl.read_parquet(full_data / "truth.parquet")
    landed = landed_rows(full_data / "landing")
    by_id = landed.group_by("postback_id").agg(
        pl.col("arrival_ts").n_unique().alias("arrivals"),
        pl.col("path").n_unique().alias("files"),
        pl.col("payout_micros").n_unique().alias("payloads"),
        pl.col("arrival_ts").min().alias("first"),
        pl.col("arrival_ts").max().alias("last"),
    )
    redelivered = by_id.filter(pl.col("arrivals") > 1)
    assert 0.02 * truth.height < redelivered.height < 0.04 * truth.height
    assert redelivered["payloads"].max() == 1
    assert redelivered["files"].min() >= 2
    assert (redelivered["last"] > redelivered["first"]).all()


def test_one_hour_file_landed_twice_under_two_names(full_data):
    folder = full_data / "landing" / "arrival_date=2026-01-18" / "hour=14"
    files = sorted(folder.glob("*.parquet"))
    assert len(files) == 2 and files[0].name != files[1].name
    a, b = (pl.read_parquet(f, hive_partitioning=False) for f in files)
    assert a.height > 0 and a.equals(b)


def test_generate_writes_truth_and_manifest(tmp_path):
    summary = generate(tmp_path, SynthConfig.small())
    assert (tmp_path / "truth.parquet").exists() and (tmp_path / "manifest.json").exists()
    assert summary["landed_rows"] == (
        summary["unique_postbacks"] + summary["redelivered_rows"] + summary["duplicate_file_rows"]
    )
