import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attnfactor import backtest, features  # noqa: E402
from attnfactor.data import synthetic  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    att, px = synthetic.simulate(n_names=12, start="2019-01-01", end="2023-12-31", beta=0.006, seed=7)
    panel = features.build_panel(att, px, fx_to_usd={"USD": 1.0})
    tickers = sorted(panel.index.get_level_values("ticker").unique())
    sectors = {t: f"S{i % 3}" for i, t in enumerate(tickers)}  # 3 sectors x 4 names
    return panel, sectors, tickers


def test_desk_book_is_sector_and_dollar_neutral(setup):
    panel, sectors, _ = setup
    bt = backtest.desk_long_short(panel, "attn", sectors, band=0.0)
    W = bt.weights
    by_sector = W.T.groupby(pd.Series(sectors)).sum().T
    assert np.allclose(by_sector.to_numpy(), 0, atol=1e-10)
    assert np.allclose(W.abs().sum(axis=1), 2)
    assert np.isfinite(bt.stats["capacity_usd_median"]) and bt.stats["capacity_usd_median"] > 0


def test_band_cuts_turnover(setup):
    panel, sectors, _ = setup
    loose = backtest.desk_long_short(panel, "attn", sectors, band=0.0)
    tight = backtest.desk_long_short(panel, "attn", sectors, band=0.5)
    assert tight.returns["turnover"].mean() < loose.returns["turnover"].mean()


def test_unshortable_names_never_short(setup):
    panel, sectors, tickers = setup
    shortable = set(tickers[:6])
    bt = backtest.desk_long_short(panel, "attn", sectors, shortable=shortable)
    assert (bt.weights[[t for t in tickers if t not in shortable]] >= 0).all().all()


def test_desk_weights_ignore_future_returns(setup):
    panel, sectors, _ = setup
    cutoff = panel.index.get_level_values("date")[len(panel) // 2]
    p2 = panel.copy()
    late = p2.index.get_level_values("date") > cutoff
    p2.loc[late, ["fwd_1w", "ret_1w"]] *= 3.0
    p2.loc[p2.index.get_level_values("date") == cutoff, "fwd_1w"] *= 3.0  # outcome of the last kept week
    a = backtest.desk_long_short(panel, "attn", sectors).weights.loc[:cutoff]
    b = backtest.desk_long_short(p2, "attn", sectors).weights.loc[:cutoff]
    pd.testing.assert_frame_equal(a, b)


def test_long_only_is_fully_invested_and_active(setup):
    panel, sectors, _ = setup
    bt = backtest.long_only_tilt(panel, "attn", sectors)
    assert np.allclose(bt.weights.sum(axis=1), 1)
    assert (bt.weights >= 0).all().all()


def test_monthly_rebalance_trades_only_every_fourth_week(setup):
    panel, sectors, _ = setup
    bt = backtest.desk_long_short(panel, "attn", sectors, band=0.0, rebalance_every=4)
    traded = (bt.returns["turnover"] > 0).to_numpy()
    assert traded[0] and not traded[1:4].any() and traded[4]
    weekly = backtest.desk_long_short(panel, "attn", sectors, band=0.0)
    assert bt.returns["turnover"].mean() < 0.6 * weekly.returns["turnover"].mean()
