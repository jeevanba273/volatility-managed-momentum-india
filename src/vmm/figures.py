"""Paper figures (vector PDF) built from the saved results.

Colour is a secondary cue: every series also has its own line style or a direct label, so the figures read in
grey-scale print. The unmanaged benchmark is neutral grey; managed strategies take blue, orange and aqua.
"""
from __future__ import annotations

from pathlib import Path

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # colour, line style, label
    "unmanaged": ("#8a8a8a", "-", "Unmanaged WML"),
    "bsc_rv126": ("#257de0", "-", "Barroso–Santa-Clara (126 days)"),
    "dm_rt": ("#f47230", "--", "Daniel–Moskowitz (real time)"),
    "cowy": ("#00b894", ":", "Cederburg et al. combination"),
    "static_matched": ("#7b5ea7", "-.", "Constant exposure, volatility-matched"),
}
LINES = ["unmanaged", "bsc_rv126", "dm_rt", "cowy"]
FUTURES_LINES = ["unmanaged", "static_matched", "bsc_rv126", "cowy"]
FC_SHORT = {"rv21": "RV21", "rv63": "RV63", "rv126": "RV126", "ewma1": "EWMA1", "ewma3": "EWMA3", "ewma6": "EWMA6",
            "gjr": "GJR", "har": "HAR", "shar": "SHAR", "lgbm": "LightGBM", "chronos2": "Chronos-2"}


LABEL_OFFSET = {"har": (-20, 4), "shar": (6, 2), "ewma3": (5, -9), "rv126": (4, 3)}  # keep close labels apart


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _label(s: str, unmanaged_label: str | None) -> tuple[str, str, str]:
    c, ls, lab = STYLE[s]
    return c, ls, (unmanaged_label if s == "unmanaged" and unmanaged_label else lab)


def _log_tick_label(v: float, _pos=None) -> str:
    """Label a log-axis tick only at 1, 2 and 5 times a power of ten (0.5, 1, 2 rather than 5 x 10^-1), so that
    neighbouring minor ticks such as 0.9 and 1 do not collide."""
    if v <= 0:
        return ""
    lead = v / 10 ** math.floor(math.log10(v) + 1e-12)
    return f"{v:g}" if any(abs(lead - k) < 1e-6 for k in (1, 2, 5)) else ""


def growth(ret: pd.DataFrame, window: tuple[str, str], path: Path, lines: list[str] = LINES,
           unmanaged_label: str | None = None) -> Path:
    """Growth of one rupee invested in each strategy (net excess returns), log scale."""
    _style()
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    win = ret.loc[window[0]:window[1]]
    for s in [s for s in lines if f"{s}|net" in win]:
        x = win[f"{s}|net"].dropna()
        wealth = (1 + x).cumprod()
        c, ls, lab = _label(s, unmanaged_label)
        ax.plot(wealth.index, wealth.to_numpy(), color=c, ls=ls, label=lab, lw=1.6 if s == "bsc_rv126" else 1.2)
    ax.set_yscale("log")
    plain = matplotlib.ticker.FuncFormatter(_log_tick_label)
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.set_ylabel("Wealth, log scale (start = 1)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return _save(fig, path)


def weights_vol(ret: pd.DataFrame, fc_var: pd.Series, rv: pd.Series, window: tuple[str, str], path: Path) -> Path:
    """Two panels on one time axis: forecast and realised WML volatility; the resulting BSC exposure."""
    _style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 3.8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    s0, s1 = window
    real = np.sqrt(12 * rv.loc[s0:s1])
    fc = np.sqrt(12 * fc_var.loc[s0:s1])
    a1.plot(real.index, 100 * real.to_numpy(), color="#8a8a8a", lw=0.9, label="Realised in the month")
    a1.plot(fc.index, 100 * fc.to_numpy(), color="#257de0", lw=1.4, label="Forecast (126-day)")
    a1.set_ylabel("WML volatility, % a year")
    a1.legend(loc="upper right", ncols=2)
    w = ret.loc[s0:s1, "bsc_rv126|w"]
    a2.plot(w.index, w.to_numpy(), color="#257de0", lw=1.4)
    a2.axhline(1.0, color=AXIS, lw=0.8)
    a2.set_ylabel("Exposure $w_t$")
    a2.set_ylim(0, max(2.1, float(w.max()) * 1.05))
    return _save(fig, path)


def drawdowns(ret: pd.DataFrame, window: tuple[str, str], path: Path, lines: list[str] = LINES,
              unmanaged_label: str | None = None) -> Path:
    """Drawdown from the running peak of net wealth."""
    _style()
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    win = ret.loc[window[0]:window[1]]
    for s in [s for s in lines if f"{s}|net" in win]:
        x = win[f"{s}|net"].dropna()
        w = (1 + x).cumprod()
        dd = w / np.maximum(w.cummax(), 1.0) - 1
        c, ls, lab = _label(s, unmanaged_label)
        ax.plot(dd.index, 100 * dd.to_numpy(), color=c, ls=ls, label=lab, lw=1.6 if s == "bsc_rv126" else 1.2)
    ax.set_ylabel("Drawdown, %")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return _save(fig, path)


def episodes(loss: pd.DataFrame, path: Path) -> Path:
    """Loss-phase return of each strategy in each WML drawdown episode; missing bars mean no return yet."""
    _style()
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    n = len(loss)
    width = 0.2
    x = np.arange(n)
    for j, s in enumerate(LINES):
        c, _, lab = STYLE[s]
        v = 100 * loss[s].to_numpy(dtype=float)
        hatch = None if s in ("unmanaged", "bsc_rv126") else ("////" if s == "dm_rt" else "....")
        ax.bar(x + (j - 1.5) * width, np.nan_to_num(v, nan=0.0) * ~np.isnan(v), width=width, color=c,
               edgecolor="white", linewidth=0.6, hatch=hatch, label=lab)
    labels = [f"{pd.Timestamp(a):%Y-%m}\n{pd.Timestamp(b):%Y-%m}" for a, b in zip(loss["start"], loss["trough"])]
    ax.set_xticks(x, labels, fontsize=7)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_ylabel("Return from peak to trough, %")
    ax.set_xlabel("WML peak and trough month")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return _save(fig, path)


def accuracy_value(acc: pd.DataFrame, perf: pd.DataFrame, path: Path) -> Path:
    """Forecast accuracy (QLIKE relative to the 126-day forecast) against the net certainty-equivalent gain."""
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ce_u = perf.loc[("unmanaged", "net"), "ce_ann"]
    pts = [(k, float(acc.loc[k, "qlike_ratio"]), 100 * float(perf.loc[(f"bsc_{k}", "net"), "ce_ann"] - ce_u))
           for k in acc.index if (f"bsc_{k}", "net") in perf.index]
    xs, ys = [p[1] for p in pts], [p[2] for p in pts]
    ax.scatter(xs, ys, s=22, color="#257de0", edgecolor="white", linewidth=0.8, zorder=3)
    for k, xv, yv in pts:
        ax.annotate(FC_SHORT.get(k, k), (xv, yv), textcoords="offset points", xytext=LABEL_OFFSET.get(k, (4, 3)),
                    fontsize=7, color=INK)
    ax.axvline(1.0, color=AXIS, lw=0.8)
    ax.set_xlabel("QLIKE loss relative to RV126 (lower is more accurate)")
    ax.set_ylabel("Certainty-equivalent gain, % a year")
    return _save(fig, path)


def build_all(res: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    ret, win = res["returns"]["tier1"], res["eval_window"]
    return [growth(ret, win, out_dir / "growth.pdf"),
            weights_vol(ret, res["forecasts"]["rv126"], res["realised_variance"], win, out_dir / "weights_vol.pdf"),
            drawdowns(ret, win, out_dir / "drawdowns.pdf"),
            episodes(res["episodes_loss"], out_dir / "episodes.pdf"),
            accuracy_value(res["accuracy"], res["perf"]["tier1"], out_dir / "accuracy_value.pdf"),
            growth(res["returns"]["F"], res["eval_window_stock"], out_dir / "growth_futures.pdf", FUTURES_LINES,
                   "Unmanaged tier F"),
            drawdowns(res["returns"]["F"], res["eval_window_stock"], out_dir / "drawdowns_futures.pdf", FUTURES_LINES,
                      "Unmanaged tier F")]
