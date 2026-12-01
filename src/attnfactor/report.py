"""Figures for the README (static PNGs, light theme)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1-2 (validated pair)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def plot_cumulative(bt_returns: pd.DataFrame, split: pd.Timestamp, path: Path, suffix: str = "") -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    eq_g = (1 + bt_returns["gross"]).cumprod()
    eq_n = (1 + bt_returns["net"]).cumprod()
    ax.plot(eq_g.index, eq_g, color=BLUE, lw=2, label="Gross")
    ax.plot(eq_n.index, eq_n, color=ORANGE, lw=2, label="Net of costs")
    ax.axvline(split, color=INK2, lw=1, ls="--")
    ax.text(split, ax.get_ylim()[1], "  held-out sample →", color=INK2, va="top", fontsize=9)
    ax.text(eq_g.index[-1], eq_g.iloc[-1], " Gross", color=INK, va="center", fontsize=9)
    ax.text(eq_n.index[-1], eq_n.iloc[-1], " Net", color=INK, va="center", fontsize=9)
    ax.legend(frameon=False, loc="upper left")
    _style(ax, "Consumer-attention desk long-short, growth of $1" + suffix, "Growth of $1")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_horizon(coefs: pd.DataFrame, path: Path, suffix: str = "") -> None:
    """FM attention coefficient (bp per 1 s.d.) by horizon with ±2 NW s.e. bars."""
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    x = range(len(coefs))
    se = coefs["coef"] / coefs["t"]
    ax.bar(x, coefs["coef"] * 1e4, color=BLUE, width=0.55)
    ax.errorbar(x, coefs["coef"] * 1e4, yerr=2 * se.abs() * 1e4, fmt="none", ecolor=INK2, capsize=4, lw=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(list(x), [f"{h}w" for h in coefs.index])
    _style(ax, "Attention coefficient by holding horizon" + suffix, "bp per 1 s.d. of attention")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
