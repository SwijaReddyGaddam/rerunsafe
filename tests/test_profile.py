from __future__ import annotations

import polars as pl

from rerunsafe.profile import (
    MAX_LOOKBACK,
    first_arrivals,
    profile_landing,
    recommend_lookback,
    render_markdown,
)


def test_netb_arrives_only_in_hour_two_and_netc_has_a_heavy_tail(full_data):
    profile = profile_landing(full_data / "landing")
    by_name = {p.network: p for p in profile.networks}
    netb = by_name["NetB"]
    assert netb.hour_histogram[2] == netb.postbacks  # 100% of NetB arrivals in hour 02
    assert sum(by_name["NetA"].hour_histogram) == by_name["NetA"].postbacks
    assert by_name["NetC"].quantile_hours["p99"] > 3 * 24
    assert by_name["NetA"].quantile_hours["p50"] < 3  # lognormal with a 2 hour median
    assert by_name["NetA"].quantile_hours["p50"] > 1.2


def test_delay_quantiles_match_the_truth_file(full_data):
    truth = pl.read_parquet(full_data / "truth.parquet")
    profile = profile_landing(full_data / "landing")
    for p in profile.networks:
        delays = truth.filter(pl.col("network") == p.network)["delay_seconds"].to_numpy()
        assert p.postbacks == len(delays)
        assert abs(p.quantile_hours["p90"] - float(pl.Series(delays).quantile(0.9)) / 3600) < 0.01


def test_completeness_curve_is_non_decreasing_and_reaches_one(full_data):
    profile = profile_landing(full_data / "landing")
    for p in [*profile.networks, profile.pooled]:
        curve = p.completeness
        assert len(curve) == MAX_LOOKBACK + 1
        assert all(a <= b for a, b in zip(curve, curve[1:], strict=False))
        assert curve[-1] == 1.0  # no delay exceeds nine days


def test_recommended_lookback_is_the_smallest_meeting_the_target(full_data):
    landing = full_data / "landing"
    for target in (0.9, 0.99, 0.999, 0.9999):
        profile = profile_landing(landing, target)
        curve = profile.pooled.completeness
        rec = profile.recommended_lookback
        assert curve[rec] >= target
        assert rec == 0 or curve[rec - 1] < target
    assert profile_landing(landing).recommended_lookback in range(6, 10)


def test_recommend_lookback_handles_unreachable_targets():
    assert recommend_lookback([0.1, 0.5, 0.97], 0.95) == 2
    assert recommend_lookback([0.1, 0.5, 0.97], 0.999) is None


def test_profile_ignores_redeliveries(full_data):
    truth = pl.read_parquet(full_data / "truth.parquet")
    assert first_arrivals(full_data / "landing").height == truth.height


def test_markdown_report_lists_every_section(full_data):
    text = render_markdown(profile_landing(full_data / "landing"))
    assert "Recommended lookback" in text and "| NetC |" in text
    assert "Completeness curve" in text and "Arrival-hour histogram" in text
    assert text.count("\n| 02 |") == 1
