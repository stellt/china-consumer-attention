import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attnfactor import features, models  # noqa: E402
from attnfactor.data import gdelt, southbound, synthetic, wiki_titles  # noqa: E402


def test_parse_gdelt_timeline():
    payload = json.loads((ROOT / "tests" / "fixtures" / "gdelt_timelinevolraw.json").read_text())
    df = gdelt.parse_timeline(payload)
    assert list(df["date"]) == list(pd.date_range("2025-01-01", periods=3))
    assert list(df["value"]) == [12, 30, 0]
    assert gdelt.parse_timeline({}).empty


def test_hk_code_normalisation():
    assert southbound.hk_code_to_ticker("09992") == "9992.HK"
    assert southbound.hk_code_to_ticker("00325.HK") == "0325.HK"
    assert southbound.hk_code_to_ticker("300") == "0300.HK"


def test_tushare_frame_keeps_only_southbound():
    raw = pd.DataFrame({
        "code": ["09992", "600519"], "trade_date": ["20250103", "20250103"],
        "vol": [1e8, 5e7], "ratio": [8.5, 7.1], "exchange": ["HK", "SH"],
    })
    out = southbound.from_tushare_frame(raw)
    assert list(out["ticker"]) == ["9992.HK"]
    assert out["pct_of_issued"].iloc[0] == 8.5


def test_southbound_enters_panel_with_one_week_lag():
    att, px = synthetic.simulate(n_names=12, start="2020-01-01", end="2022-12-31", seed=3)
    tickers = sorted(px["ticker"].unique())
    days = pd.bdate_range("2020-01-01", "2022-12-31")
    rng = np.random.default_rng(0)
    h = pd.DataFrame({"date": np.repeat(days, len(tickers)), "ticker": np.tile(tickers, len(days)),
                      "shares": 1.0, "pct_of_issued": rng.uniform(0, 30, len(days) * len(tickers))})
    wk = southbound.weekly_holdings(h)
    panel = features.build_panel(att, px, southbound=wk)
    t = tickers[0]
    d = panel.xs(t, level="ticker").index[10]
    prev_friday = wk.index[wk.index.get_loc(d) - 1]
    assert panel.loc[(d, t), "sb_pct"] == wk.loc[prev_friday, t]


def test_wikidata_candidate_prefers_companies():
    hits = [{"id": "Q1", "description": "species of plant"},
            {"id": "Q2", "description": "Chinese toy company"}]
    assert wiki_titles.pick_candidate(hits) == "Q2"
    assert wiki_titles.pick_candidate([{"id": "Q3", "description": "village"}]) is None
    ent = {"sitelinks": {"enwiki": {"title": "Pop Mart"}, "zhwiki": {"title": "泡泡玛特"}}}
    assert wiki_titles.sitelinks_to_titles(ent) == {"en": ["Pop_Mart"], "zh": ["泡泡玛特"]}


def test_flow_signal_and_orthogonalisation():
    att, px = synthetic.simulate(n_names=12, start="2019-01-01", end="2023-12-31", seed=4)
    wk = southbound.weekly_holdings(synthetic.simulate_southbound(att, px, seed=4))
    panel = features.build_panel(att, px, southbound=wk)
    assert {"flow", "attn_perp"} <= set(panel.columns)
    d = panel[["attn", "flow", "attn_perp"]].dropna()
    # simulated flows chase attention, so the raw signals are correlated...
    assert d["attn"].corr(d["flow"]) > 0.05
    # ...and the residual is uncorrelated with flow within every week
    by_week = d.groupby(level="date").apply(lambda g: np.corrcoef(g["attn_perp"], g["flow"])[0, 1])
    assert by_week.abs().max() < 1e-8


def test_earnings_flag_covers_holding_week():
    idx = pd.MultiIndex.from_product([pd.date_range("2024-03-01", periods=6, freq="W-FRI"), ["A.HK"]],
                                     names=["date", "ticker"])
    panel = pd.DataFrame({"attn": 0.0}, index=idx)
    dates = pd.DataFrame({"ticker": ["A.HK"], "date": [pd.Timestamp("2024-03-20")]})  # a Wednesday
    out = features.add_earnings_flag(panel, dates)
    flagged = out.index[out["earn_next"]].get_level_values("date")
    assert list(flagged) == [pd.Timestamp("2024-03-15")]   # holding week Mar 15 -> Mar 22


def test_statutory_windows_and_coverage():
    from attnfactor.data import earnings
    w = earnings.statutory_windows(["A.HK", "B"], {"A.HK": 12}, "2024-01-01", "2024-12-31")
    assert set(w["ticker"]) == {"A.HK"}                      # US names get no HK windows
    annual = w[w["period_end"] == pd.Timestamp("2023-12-31")].iloc[0]
    assert annual["win_end"] == pd.Timestamp("2024-03-31")
    dates = pd.DataFrame({"ticker": ["A.HK"], "date": [pd.Timestamp("2024-03-22")]})
    rep = earnings.coverage_report(w, dates)
    assert rep.loc["A.HK", "missing"] == rep.loc["A.HK", "periods"] - 1


def test_event_study_measures_planted_jump():
    att, px = synthetic.simulate(n_names=12, start="2019-01-01", end="2023-12-31", seed=5)
    events = synthetic.simulate_earnings(px)
    px = px.copy()
    # plant a +8% abnormal jump on day 0 for every event of one ticker
    t = sorted(px["ticker"].unique())[0]
    days = pd.DatetimeIndex(sorted(px["date"].unique()))
    for d in events.loc[events["ticker"] == t, "date"]:
        d0 = days[days.searchsorted(d)]
        m = (px["ticker"] == t) & (px["date"] >= d0)
        px.loc[m, "close"] *= 1.08
    panel = features.build_panel(att, px)
    ev, res = models.event_study(events, px, panel)
    jumped = ev[ev["ticker"] == t]["car"]
    others = ev[ev["ticker"] != t]["car"]
    assert len(jumped) >= 5
    assert jumped.mean() > 0.06            # ~8% minus 1/12 of it leaking into the benchmark
    assert abs(others.mean()) < 0.02


def test_http_helper_identifies_and_backs_off(monkeypatch):
    from attnfactor.data import _http

    calls, sleeps = [], []

    class Resp:
        def __init__(self, code, headers=None):
            self.status_code, self.headers = code, headers or {}

    class Sess:
        def get(self, url, params=None, headers=None, timeout=None):
            calls.append(headers["User-Agent"])
            return Resp(429, {"Retry-After": "3"}) if len(calls) == 1 else Resp(200)

    monkeypatch.setattr(_http.time, "sleep", lambda s: sleeps.append(s))
    r = _http.get(Sess(), "https://example.org")
    assert r.status_code == 200 and sleeps == [3.0]
    assert _http.REPO_URL in calls[0] and "@" not in calls[0]


def test_gdelt_whole_span_is_one_request(monkeypatch):
    payload = json.loads((ROOT / "tests" / "fixtures" / "gdelt_timelinevolraw.json").read_text())
    n = []
    monkeypatch.setattr(gdelt, "_request", lambda s, q, a, b: (n.append(1), gdelt.parse_timeline(payload))[1])
    monkeypatch.setattr(gdelt.time, "sleep", lambda s: None)
    df = gdelt.fetch_query('"Pop Mart"', "2017-01-01", "2026-11-27")
    assert len(n) == 1 and len(df) == 3
