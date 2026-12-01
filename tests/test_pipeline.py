import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attnfactor import backtest, features, models  # noqa: E402
from attnfactor.data import search_index, synthetic  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return synthetic.simulate(n_names=12, start="2019-01-01", end="2024-12-31", beta=0.006, seed=1)


@pytest.fixture(scope="module")
def panel(sim):
    return features.build_panel(*sim)


def test_no_lookahead(sim, panel):
    """Scrambling everything after a cutoff must not change any signal or control dated at or before it."""
    attention, prices = sim
    cutoff = pd.Timestamp("2022-06-03")  # a Friday
    rng = np.random.default_rng(99)
    a2, p2 = attention.copy(), prices.copy()
    # Attention after Thursday 2022-06-02 (UTC) is not observable at the 2022-06-03 close.
    late_a = a2["date"] > cutoff - pd.Timedelta(days=1)
    a2.loc[late_a, "views"] *= rng.lognormal(0, 2, late_a.sum())
    late_p = p2["date"] > cutoff
    p2.loc[late_p, "close"] *= rng.lognormal(0, 0.5, late_p.sum())
    panel2 = features.build_panel(a2, p2)

    cols = ["attn", "ret_1w", "ret_4w", "vol_12w", "log_dvol"]
    before = panel.loc[panel.index.get_level_values("date") <= cutoff, cols]
    before2 = panel2.loc[panel2.index.get_level_values("date") <= cutoff, cols]
    pd.testing.assert_frame_equal(before, before2)


def test_signal_dated_on_fridays(panel):
    assert (panel.index.get_level_values("date").weekday == 4).all()


def test_fama_macbeth_recovers_planted_effect(panel):
    fm = models.fama_macbeth(panel, "fwd_1w")
    assert fm.coef["attn"] > 0
    assert fm.tstat["attn"] > 2


def test_no_effect_when_none_planted():
    att, px = synthetic.simulate(n_names=12, start="2019-01-01", end="2024-12-31", beta=0.0, seed=2)
    fm = models.fama_macbeth(features.build_panel(att, px), "fwd_1w")
    assert abs(fm.tstat["attn"]) < 2.5


def test_nw_tstat_matches_ols_with_zero_lags():
    x = pd.Series(np.random.default_rng(0).normal(0.1, 1, 500))
    t_plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert models._nw_tstat(x, 0) == pytest.approx(t_plain)


def test_backtest_is_dollar_neutral_and_costed(panel):
    bt = backtest.long_short(panel, costs={"commission_slippage_bps": 10})
    assert np.allclose(bt.weights.sum(axis=1), 0)
    assert np.allclose(bt.weights.clip(lower=0).sum(axis=1), 1)
    assert (bt.returns["cost"] > 0).all()
    assert (bt.returns["net"] <= bt.returns["gross"]).all()


def test_hk_names_pay_stamp_duty():
    costs = {"commission_slippage_bps": 10, "hk_stamp_duty_bps": 10}
    assert backtest._one_way_cost_bps("9992.HK", costs) == 20
    assert backtest._one_way_cost_bps("CHA", costs) == 10


def test_stitch_windows_recovers_scale():
    idx = pd.date_range("2024-01-01", periods=200, freq="D")
    true = pd.Series(np.exp(np.sin(np.arange(200) / 20)) * 50 + 10, index=idx)
    w1 = true.iloc[:120] / true.iloc[:120].max() * 100
    w2 = true.iloc[90:] / true.iloc[90:].max() * 100
    stitched = search_index.stitch_windows([w1, w2])
    expected = true / true.max() * 100
    pd.testing.assert_series_equal(stitched, expected, check_names=False, atol=1e-8)


def test_weekly_manual_source_is_kept():
    thursdays = pd.date_range("2024-01-04", periods=20, freq="W-THU")
    manual = pd.DataFrame({"date": thursdays, "ticker": "9992.HK", "source": "rednote", "views": range(1, 21)})
    wk = features.weekly_attention(manual)["rednote"]
    assert wk["9992.HK"].notna().sum() == 20
    assert (wk.index.weekday == 4).all()


RULES = {"ipo_seasoning_weeks": 13, "min_median_dollar_volume_usd": 1_000_000,
         "dollar_volume_window_weeks": 13, "min_price_local": 1.0}


def test_eligibility_seasoning_and_liquidity(sim):
    _, prices = sim
    p = prices.copy()
    tickers = sorted(p["ticker"].unique())
    late, illiquid = tickers[0], tickers[1]
    ipo = pd.Timestamp("2021-01-04")
    p = p[~((p["ticker"] == late) & (p["date"] < ipo))]          # "IPO" in 2021
    p.loc[p["ticker"] == illiquid, "volume"] = 10                 # never tradable
    mask = features.eligible(p, RULES, {"USD": 1.0})
    first_ok = mask[late][mask[late]].index.min()
    assert first_ok >= ipo + pd.Timedelta(weeks=13)
    assert first_ok <= ipo + pd.Timedelta(weeks=14)
    assert not mask[illiquid].any()


def test_build_panel_applies_eligibility(sim):
    attention, prices = sim
    p = prices.copy()
    bad = sorted(p["ticker"].unique())[1]
    p.loc[p["ticker"] == bad, "volume"] = 10
    panel = features.build_panel(attention, p, rules=RULES, fx_to_usd={"USD": 1.0})
    assert bad not in panel.index.get_level_values("ticker")
