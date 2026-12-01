"""Search-volume indices (Google Trends, Baidu Index) and other manual sources.

Google Trends and Baidu Index return *relative* series: each request is
rescaled to 0-100 within its own window, and Google re-samples the underlying
data on every pull. Two consequences we handle explicitly:

1. Long daily histories must be stitched from overlapping windows. We chain
   windows by the median ratio on their overlap (``stitch_windows``).
2. A single pull is noisy. Average several independent pulls before stitching
   (``average_pulls``); the across-pull dispersion is a useful noise estimate.

Data access: the official Google Trends API is in alpha with limited access
(https://developers.google.com/search/apis/trends). Until then, CSVs exported
by hand from trends.google.com / index.baidu.com go in ``data/manual/`` and are
read by ``load_manual``. The same loader takes any hand-collected series, e.g.
weekly RedNote note counts for a keyword, without automated collection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def average_pulls(pulls: list[pd.Series]) -> tuple[pd.Series, pd.Series]:
    """Mean and cross-pull standard deviation of repeated pulls of one window."""
    df = pd.concat(pulls, axis=1)
    return df.mean(axis=1), df.std(axis=1, ddof=1)


def stitch_windows(windows: list[pd.Series], min_overlap: int = 14) -> pd.Series:
    """Chain overlapping 0-100 windows into one consistently scaled series.

    Windows must be in chronological order. Each new window is rescaled so its
    median ratio to the running series over the overlap is 1. Overlap days where
    either side is zero are ignored (Trends rounds small values to 0).
    """
    if not windows:
        raise ValueError("no windows to stitch")
    out = windows[0].astype("float64").copy()
    for w in windows[1:]:
        w = w.astype("float64")
        common = out.index.intersection(w.index)
        a, b = out.loc[common], w.loc[common]
        mask = (a > 0) & (b > 0)
        if mask.sum() < min_overlap:
            raise ValueError(f"overlap of {int(mask.sum())} usable days < {min_overlap}")
        scale = float(np.median(a[mask] / b[mask]))
        new = w.loc[w.index > out.index.max()] * scale
        out = pd.concat([out, new])
    return out / out.max() * 100


def load_manual(directory: Path) -> pd.DataFrame:
    """Load every CSV in ``directory`` with columns [date, ticker, source, views]."""
    frames = [pd.read_csv(p, parse_dates=["date"]) for p in sorted(Path(directory).glob("*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "source", "views"])
    df = pd.concat(frames, ignore_index=True)
    missing = {"date", "ticker", "source", "views"} - set(df.columns)
    if missing:
        raise ValueError(f"manual CSVs missing columns: {sorted(missing)}")
    return df
