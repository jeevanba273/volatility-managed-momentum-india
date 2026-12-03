"""Publication tables (LaTeX, booktabs, threeparttable) built from the saved results.

Every table is a function of the results dictionary assembled by scripts/13_tables_figures.py, so each number in
the paper can be traced to a file in results/.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from vmm import portfolio as P
from vmm.evaluate.perf import perf_table
from vmm.pipeline import common_months

STRAT_LABEL = {
    "unmanaged": "Unmanaged", "bsc_rv21": "RV, 21 days", "bsc_rv63": "RV, 63 days", "bsc_rv126": "RV, 126 days",
    "bsc_ewma1": "EWMA, half-life 1 month", "bsc_ewma3": "EWMA, half-life 3 months",
    "bsc_ewma6": "EWMA, half-life 6 months", "bsc_gjr": "GJR-GARCH(1,1)", "bsc_har": "HAR",
    "bsc_shar": "Semivariance HAR", "bsc_lgbm": "LightGBM", "bsc_chronos2": "Chronos-2 (zero-shot)",
    "mm_rt": "Moreira--Muir", "wang_yan": "Wang--Yan downside volatility", "semivol": "Semi-volatility targeting",
    "dm_rt": "Daniel--Moskowitz dynamic", "cowy": "Cederburg et al.\\ combination",
    "mm_full": "Moreira--Muir, full sample", "dm_full": "Daniel--Moskowitz, full sample",
    "cowy_uopt": "Unmanaged, real-time optimal leverage", "bsc_vix": "VIX forecast",
    "vix_conditional": "VIX-conditional scaling", "managed": "Volatility-managed index",
    "static_matched": "Constant exposure, volatility-matched", "singh": "Singh et al.\\ rule",
}
SHORT = {"unmanaged": "Unmanaged", "bsc_rv126": "BSC", "bsc_ewma1": "BSC-EWMA1", "bsc_har": "BSC-HAR",
         "wang_yan": "WY", "semivol": "Semi", "dm_rt": "DM", "mm_rt": "MM", "cowy": "COWY", "bsc_gjr": "BSC-GJR",
         "bsc_shar": "BSC-SHAR", "managed": "Managed"}
FC_LABEL = {k[4:]: v for k, v in STRAT_LABEL.items() if k.startswith("bsc_")} | {"vix": "VIX forecast"}
CODE = {"bsc_rv21": "BSC-RV21", "bsc_rv63": "BSC-RV63", "bsc_rv126": "BSC-RV126", "bsc_ewma1": "BSC-EWMA1",
        "bsc_ewma3": "BSC-EWMA3", "bsc_ewma6": "BSC-EWMA6", "bsc_gjr": "BSC-GJR", "bsc_har": "BSC-HAR",
        "bsc_shar": "BSC-SHAR", "bsc_lgbm": "BSC-LightGBM", "bsc_chronos2": "BSC-Chronos-2", "mm_rt": "MM",
        "wang_yan": "WY", "semivol": "Semi", "dm_rt": "DM", "cowy": "COWY"}
TIER_LABEL = {"tier1": "Tier 1: WML, long--short, all sizes", "tier2": "Tier 2: big winners minus big losers",
              "tier3_long": "Tier 3: big winners, long only", "tier3_hedged": "Tier 3: big winners, beta-hedged"}
TIER_LABEL |= {"F": "Tier F: stock futures, winners minus losers",
               "FL": "Tier FL: futures universe, winners, long only (cash)",
               "FH": "Tier FH: futures universe, winners, beta-hedged (cash)"}
TIER_SHORT = {"tier1": "Tier 1", "tier2": "Tier 2", "tier3_long": "Tier 3 long", "tier3_hedged": "Tier 3 hedged",
              "F": "Tier F", "FL": "Tier FL", "FH": "Tier FH"}
IIMA_TIERS = ("tier1", "tier2", "tier3_long", "tier3_hedged")
STOCK_TIERS = ("F", "FL", "FH")
TIERS = IIMA_TIERS + STOCK_TIERS


def window(res: dict, tier: str) -> tuple[str, str]:
    """Evaluation window of a tier: the stock-level tiers start later (data from November 2001)."""
    return res["eval_window_stock"] if tier in STOCK_TIERS else res["eval_window"]
BSC_KEYS = ["bsc_rv21", "bsc_rv63", "bsc_rv126", "bsc_ewma1", "bsc_ewma3", "bsc_ewma6", "bsc_gjr", "bsc_har",
            "bsc_shar", "bsc_lgbm", "bsc_chronos2"]
OTHER_KEYS = ["mm_rt", "wang_yan", "semivol", "dm_rt", "cowy"]
MAIN = ["bsc_rv126", "dm_rt", "cowy"]


# ---------------------------------------------------------------- number formatting

def _missing(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and math.isnan(x))


def num(x, nd: int = 2) -> str:
    """A number for a table cell: '--' if missing, thousands as 1{,}548, a math minus for negatives."""
    if _missing(x):
        return "--"
    x = float(x)
    if math.isinf(x):
        return "$\\infty$" if x > 0 else "$-\\infty$"
    s = f"{abs(x):,.0f}".replace(",", "{,}") if abs(x) >= 100 else f"{abs(x):.{nd}f}"
    neg = x < 0 and float(s.replace("{,}", "")) != 0
    return f"$-${s}" if neg else s


def pct(x, nd: int = 1) -> str:
    """A decimal as a percentage without the % sign, decimals kept below 1,000: 0.0469 -> 4.7, 1.17 -> 117.0."""
    if _missing(x):
        return "--"
    v = 100.0 * float(x)
    if abs(v) >= 1000 or math.isinf(v):
        return num(v, nd)
    s = f"{abs(v):.{nd}f}"
    return f"$-${s}" if v < 0 and float(s) != 0 else s


def pval(p) -> str:
    return "--" if _missing(p) else f"{float(p):.3f}"


def stars(p) -> str:
    if _missing(p):
        return ""
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.10 else ""


def tstat(t) -> str:
    return "--" if _missing(t) else f"({num(t, 2)})"


def month(d) -> str:
    return "--" if d is None or pd.isna(d) else pd.Timestamp(d).strftime("%Y-%m")


def wrap(rows: list[str], header: str, colspec: str, caption: str, label: str, note: str,
         sideways: bool = False, compact: bool = False) -> str:
    """A table with notes; `compact` sets a smaller font and narrower column gaps for wide tables."""
    env = "sidewaystable" if sideways else "table"
    size, sep = ("\\footnotesize", "3pt") if compact else ("\\small", "4pt")
    lines = [f"\\begin{{{env}}}[htbp]\\centering{size}\\setlength{{\\tabcolsep}}{{{sep}}}",
             f"\\caption{{{caption}}}\\label{{tab:{label}}}", "\\begin{threeparttable}",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header, "\\midrule", *rows, "\\bottomrule",
             "\\end{tabular}", "\\begin{tablenotes}\\footnotesize", f"\\item {note}", "\\end{tablenotes}",
             "\\end{threeparttable}", f"\\end{{{env}}}"]
    return "\n".join(lines) + "\n"


def _row(cells: list[str]) -> str:
    return " & ".join(cells) + " \\\\"


def _panel(title: str, ncols: int) -> str:
    return f"\\multicolumn{{{ncols}}}{{l}}{{\\emph{{{title}}}}} \\\\"


def _ncols(colspec: str) -> int:
    return sum(ch in "lcr" for ch in colspec)


# ---------------------------------------------------------------- main tables

def descriptives(res: dict) -> str:
    colspec = "llrrrrrrrr"
    rows = []
    for t in TIERS:
        s0, s1 = window(res, t)
        base = res["returns"][t]["unmanaged|gross"].dropna()
        common = common_months(res["returns"][t].loc[s0:s1]).index  # the months every strategy is compared on
        for label, x in ((f"{month(base.index[0])} to {month(base.index[-1])}", base),
                         (f"{s0} to {s1}", base.reindex(common))):
            p = perf_table(x)
            rows.append(_row([TIER_SHORT[t], label, pct(p["mean_ann"]), pct(p["vol_ann"]), num(p["sharpe"]),
                              num(p["skew"]), num(p["kurt"]), pct(p["worst_month"]), pct(p["mdd"]), num(p["n"], 0)]))
    header = _row(["Series", "Months", "Mean", "Vol.", "Sharpe", "Skew.", "Ex.\\ kurt.", "Worst", "MDD", "$N$"])
    note = ("Monthly excess returns of the unmanaged momentum series, before costs. Mean, volatility, worst month and "
            "maximum drawdown (MDD) in per cent; mean and volatility annualised; the Sharpe ratio is annualised. "
            "Tier 1 is the IIMA WML factor; tiers 2 and 3 are built from the IIMA big-stock momentum portfolios "
            "(months with a missing leg day are excluded). Tiers F, FL and FH are built from NSE files: the stocks "
            "with single-stock futures at each month-end, top and bottom 30\\% by past return, equal-weighted; "
            "tier F holds them in futures, FL holds the winners in cash, FH hedges FL with Nifty futures. The second "
            "row of each tier covers the evaluation months in which every strategy has a return, the sample of all "
            "later comparisons.")
    return wrap(rows, header, colspec, "Unmanaged momentum in India: summary statistics", "descriptives", note)


def crash_months(res: dict) -> str:
    cm = res["crash_months"]
    w = res["returns"]["tier1"]["bsc_rv126|w"]
    cols = ["bsc_rv126", "wang_yan", "semivol", "dm_rt", "cowy"]
    rows = [_row([month(d), *[pct(cm.loc[d, c]) for c in ("wml", "winners", "losers", "unmanaged")],
                  num(w.get(d, np.nan)), *[pct(cm.loc[d, c]) for c in cols]]) for d in cm.index]
    header = _row(["Month", "WML", "Winners", "Losers", "Unm.", "BSC $w$", "BSC", "WY", "Semi", "DM", "COWY"])
    note = ("The worst 2\\% of months of the IIMA WML factor as published since 1993, returns in per cent. Winners "
            "and losers are the average return of the big and small winner portfolios and minus the average of the "
            "two loser portfolios; WML is their sum day by day, but monthly returns are compounded separately, so "
            "the monthly figures do not add up exactly. Unm.: the tier 1 series (portfolios held for the month), "
            "after costs; BSC $w$: the Barroso--Santa-Clara exposure set at the end of the previous month. Managed "
            "strategies are tier 1, after costs: BSC is the Barroso--Santa-Clara scaling with the 126-day "
            "forecast; WY, Wang--Yan; Semi, semi-volatility targeting; DM, real-time Daniel--Moskowitz; COWY, the "
            "Cederburg et al.\\ combination. -- means the strategy has no return yet in that month.")
    return wrap(rows, header, "lrrrrrrrrrr", "Momentum crash months", "crash_months", note)


def crash_months_futures(res: dict) -> str:
    cm = res["crash_months_futures"]
    rows = [_row([month(d), pct(cm.loc[d, "F"]), pct(cm.loc[d, "winners"]), pct(cm.loc[d, "losers"]),
                  num(cm.loc[d, "w_bsc"]), pct(cm.loc[d, "unmanaged"]), pct(cm.loc[d, "bsc_rv126"]),
                  pct(cm.loc[d, "cowy"])]) for d in cm.index]
    header = _row(["Month", "Tier F", "Winners", "Losers", "BSC $w$", "Unmanaged", "BSC", "COWY"])
    s0, s1 = res["eval_window_stock"]
    note = (f"The worst 4\\% of months of tier F (stock-futures momentum, gross), {s0} to {s1}, returns in per cent. "
            "Winners: return of the long leg; Losers: minus the return of the short leg, so the two add up to tier F. "
            "BSC $w$: the Barroso--Santa-Clara exposure set at the end of the previous month (average over all "
            "evaluation months in the text). Unmanaged, BSC and COWY: net returns after costs in the middle "
            "scenario.")
    return wrap(rows, header, "lrrrrrrr", "Crash months of the tradable futures tier", "crash_months_futures", note)


def replication(res: dict) -> str:
    rep = res["replication"]
    label = {"unmanaged": "WML (unmanaged)", "bsc_uncapped": "Barroso--Santa-Clara", "mm_full": "Moreira--Muir, full sample",
             "dm_full": "Daniel--Moskowitz, full sample"}
    rows = []
    for period in rep.index.get_level_values("period").unique():
        rows.append(_panel(f"{period}", 11))
        for s in [k for k in label if (k, period) in rep.index]:
            r = rep.loc[(s, period)]
            rows.append(_row([label[s], num(r["sharpe"]), pct(r["mean_ann"]), pct(r["vol_ann"]), num(r["skew"]),
                              num(r["kurt"]), pct(r["worst_month"]), pct(r["mdd"]), num(r["w_min"]), num(r["w_max"]),
                              num(r["n"], 0)]))
    header = _row(["Strategy", "SR", "Mean", "Vol.", "Skew.", "Kurt.", "Worst", "MDD", "Min $w$",
                   "Max $w$", "$N$"])
    note = ("Original-form replication on the IIMA WML factor as published (daily long--short returns compounded "
            "within the month), before costs, without leverage caps: "
            "Barroso and Santa-Clara (2015), 126-day realised variance and a 12\\% target; Moreira and Muir (2017), "
            "$c/\\mathrm{RV}_{t-1}$ with $c$ set on the full sample; Daniel and Moskowitz (2016), the full-sample "
            "dynamic strategy at a 19\\% target. SR: annualised Sharpe ratio; Kurt.: excess kurtosis. Mean, "
            "volatility, worst month and MDD in per cent. Each strategy is reported from its first available month.")
    return wrap(rows, header, "lrrrrrrrrrr", "Replication of the published recipes in their original form",
                "replication", note)


def _vs_unmanaged(res: dict, tier: str, s: str, tn) -> tuple[str, str, str]:
    """p(SR), alpha and t(alpha) of strategy s against the unmanaged series on the same months. For the
    combination these come from the further-inference stage, because its own tests use the Cederburg et al.
    benchmark (the unmanaged series at real-time optimal leverage)."""
    ex = res.get("inference_extra", {}).get(tier, {}).get(s)
    if s == "cowy":  # its own tests use another benchmark, so only the like-for-like result may be shown
        if ex is None:
            return "--", "--", "--"
        return pval(ex["p_vs_unmanaged"]), pct(ex["alpha_vs_unmanaged"]), tstat(ex["t_alpha_vs_unmanaged"])
    if tn is None:
        return "--", "--", "--"
    return pval(tn["sr_diff_boot_p"]), pct(tn["span_alpha_ann"]), tstat(tn["span_t"])


def _interval(lo, hi, f=num) -> str:
    return "--" if _missing(lo) or _missing(hi) else f"[{f(lo)}, {f(hi)}]"


def headline(res: dict) -> str:
    rows = []
    for t in TIERS:
        perf, tests = res["perf"][t], res["tests"][t]
        rows.append(_panel(TIER_LABEL[t], 9))
        for s in ["unmanaged", "static_matched", *MAIN]:
            if (s, "net") not in perf.index:
                continue
            pg, pn = perf.loc[(s, "gross")], perf.loc[(s, "net")]
            tn = tests.loc[(s, "net")] if (s, "net") in tests.index else None
            ce_u = perf.loc[("unmanaged", "net"), "ce_ann"]
            p_, _, _ = _vs_unmanaged(res, t, s, tn) if s != "unmanaged" else ("--", "--", "--")
            ex = res.get("inference_extra", {}).get(t, {}).get(s, {})
            rows.append(_row([STRAT_LABEL[s] if s != "bsc_rv126" else "Barroso--Santa-Clara",
                              num(pg["sharpe"]), num(pn["sharpe"]),
                              pct(pn["ce_ann"] - ce_u) if s != "unmanaged" else "--",
                              pct(pn.get("ce_opt_gain", np.nan)) if s != "unmanaged" else "--",
                              pct(pn["worst_month"]), pct(pn["mdd"]), p_,
                              pval(ex.get("p_one_sided", np.nan)) if s != "unmanaged" else "--"]))
    header = _row(["Strategy", "SR gross", "SR net", "$\\Delta$CE", "$\\Delta$CE$^{*}$", "Worst", "MDD", "$p$(SR)",
                   "$p_1$"])
    s0, s1 = res["eval_window"]
    f0, f1 = res["eval_window_stock"]
    note = (f"Out of sample, {s0} to {s1} for tiers 1 to 3 and {f0} to {f1} for tiers F, FL and FH. Constant exposure: "
            "the unmanaged series scaled, each month, by the ratio of the Barroso--Santa-Clara strategy's past "
            "volatility to its own (real time), which removes leverage on average without timing. The real-time "
            "Daniel--Moskowitz rule needs about eight years of a tier's own history and is reported for the stock "
            "tiers in Table~\\ref{tab:rob_stock}; the combination needs five years and is not available for tier FH. "
            "Barroso--Santa-Clara is the headline specification (126-day variance "
            "forecast, 12\\% target, leverage cap of 2); Daniel--Moskowitz and the Cederburg et al.\\ combination are "
            "estimated in real time. SR: annualised Sharpe ratio before (gross) and after (net) trading costs "
            "in the middle cost scenario. $\\Delta$CE: difference in annualised mean-variance certainty equivalent "
            "($\\gamma=5$) from the unmanaged series, each held at the exposure shown, after costs, in per cent; "
            "$\\Delta$CE$^{*}$: the same difference when each series is held at its own optimal leverage, "
            "$(\\mathrm{SR}_m^2-\\mathrm{SR}_u^2)/(2\\gamma)$, which depends on timing alone (intervals in "
            "Table~\\ref{tab:inference}). Worst month and maximum "
            "drawdown (MDD) after costs, per cent. $p$(SR): two-sided studentised circular block bootstrap $p$-value "
            "(block length 6, 10{,}000 resamples) for equal net Sharpe ratios against the unmanaged series, for "
            "every strategy including the combination; $p_1$: the one-sided version of the same test, for a higher "
            "Sharpe ratio than the unmanaged series (Section~\\ref{sec:results} discusses which of the two is reliable "
            "here). Alphas against the unmanaged series are in Tables~\\ref{tab:family} and~\\ref{tab:family_futures}.")
    return wrap(rows, header, "lrrrrrrrr", "Headline results by tradability tier", "headline", note,
                compact=True)


def _p_from_t(t) -> float:
    from scipy.stats import norm
    return np.nan if _missing(t) else float(2 * norm.sf(abs(t)))


def family(res: dict, tier: str = "tier1", label: str = "family") -> str:
    perf, tests, be = res["perf"][tier], res["tests"][tier], res["breakeven"][tier]
    fam = res["snooping"][tier]["family_sharpe"].get("p_individual", {})
    ce_u = perf.loc[("unmanaged", "net"), "ce_ann"]
    groups = {"": ["unmanaged"], "Barroso--Santa-Clara scaling, by variance forecaster": BSC_KEYS,
              "Other real-time recipes": OTHER_KEYS,
              "Upper bounds with look-ahead (not in the family)": ["mm_full", "dm_full"]}
    rows = []
    for g, keys in groups.items():
        keys = [k for k in keys if (k, "net") in perf.index]
        if not keys:
            continue
        rows += [_panel(g, 10)] if g else []
        for s in keys:
            p = perf.loc[(s, "net")]
            tn = tests.loc[(s, "net")] if (s, "net") in tests.index else None
            p_, a_, t_ = _vs_unmanaged(res, tier, s, tn) if s != "unmanaged" else ("--", "--", "--")
            rows.append(_row([STRAT_LABEL[s], num(p["sharpe"]), pct(p["ce_ann"] - ce_u) if s != "unmanaged" else "--",
                              pct(p["mdd"]), num(p.get("mean_w", np.nan)), p_, pval(fam.get(s, np.nan)), a_, t_,
                              pct(be.get(s, np.nan), 2) if s not in ("unmanaged", "cowy") else "--"]))
    header = _row(["Strategy", "SR", "$\\Delta$CE", "MDD", "Mean $w$", "$p$(SR)", "$p_1$", "$\\alpha$",
                   "$t(\\alpha)$", "Break-even"])
    s0, s1 = window(res, tier)
    note = (f"{TIER_LABEL[tier]}, after costs in the middle scenario, out of sample, {s0} to {s1}. "
            "$p$(SR): two-sided bootstrap $p$-value "
            "for equal Sharpe ratios against the unmanaged series; $p_1$: one-sided bootstrap $p$-value for a higher "
            "Sharpe ratio than the unmanaged series, from the resamples of the family-wise test "
            "(Table~\\ref{tab:snooping}), not adjusted for multiple testing. Break-even: one-way cost per unit "
            "traded, in per cent, at which the managed and unmanaged net Sharpe ratios are equal. Mean $w$: average "
            "exposure. Other columns as in Table~\\ref{tab:headline}. The strategies above the last panel form "
            "the pre-specified family (16 rules; rules not yet estimable in real time when the evaluation starts are "
            "left out, see Table~\\ref{tab:snooping}).")
    return wrap(rows, header, "lrrrrrrrrr", f"The strategy family: {TIER_SHORT[tier].replace('Tier', 'tier')} after costs", label,
                note)


def snooping(res: dict) -> str:
    rows = []
    for t in TIERS:
        sn = res["snooping"].get(t)
        if sn is None:
            continue
        fs, dsr = sn["family_sharpe"], sn["dsr_difference"]
        mcs = sn["mcs"] if isinstance(sn["mcs"], list) else sn["mcs"].get("members", [])
        late = ", ".join(CODE.get(k, k) for k in sn.get("late_rules", [])) or "--"
        rows.append(_row([TIER_SHORT[t], CODE.get(fs["best"], fs["best"]), num(fs.get("t_max", np.nan)),
                          pval(fs["p_familywise"]), pval(fs.get("p_stepdown", {}).get(fs["best"], np.nan)),
                          CODE.get(dsr["best"], dsr["best"]), num(dsr["dsr"], 3),
                          f"{len(mcs)} of {len(sn['family']) + 1}", "yes" if "unmanaged" in mcs else "no", late]))
    header = _row(["Tier", "Largest $t$", "$t_{\\max}$", "$p_{\\mathrm{FW}}$", "$p_{\\mathrm{RW}}$",
                   "Best diff.", "DSR", "MCS", "Unm.\\ in", "Left out"])
    note = ("Data-snooping checks on the 16-strategy family after costs, out of sample. $t_{\\max}$ and "
            "$p_{\\mathrm{FW}}$: largest studentised Sharpe-ratio difference against the unmanaged series and its "
            "family-wise $p$-value from a circular block bootstrap of the maximum (block length 6, 10{,}000 "
            "resamples), the null being that no strategy beats the unmanaged series. $p_{\\mathrm{RW}}$: Romano--Wolf "
            "stepdown $p$-value of that strategy, adjusted for the whole family. DSR: deflated Sharpe ratio (Bailey "
            "and L\\'opez de Prado, 2014) of the managed-minus-unmanaged return of the strategy with the largest "
            "such Sharpe ratio, the probability that its true Sharpe ratio is above zero after allowing for the "
            "family's trials, non-normal returns and sample length. "
            "MCS: number of series in the 90\\% model confidence set on monthly mean-variance utility losses "
            "($\\gamma=5$) of the 16 strategies and the unmanaged series; Unm.\\ in: whether the unmanaged series is "
            "in that set. Left out: rules that cannot yet be estimated in real time when the tier's evaluation "
            "starts (Section~\\ref{sec:method}); the family has 16 strategies less these. "
            "Codes: BSC, Barroso--Santa-Clara scaling "
            "with the named variance forecast; WY, Wang--Yan; Semi, semi-volatility targeting; MM, Moreira--Muir; "
            "DM, Daniel--Moskowitz; COWY, Cederburg et al.\\ combination.")
    return wrap(rows, header, "lllrlrrrrl", "Data snooping: family-wise tests", "snooping", note, compact=True)


def forecast_accuracy(res: dict, tier: str = "tier1") -> str:
    acc, perf = res["accuracy"], res["perf"][tier]
    ce_u = perf.loc[("unmanaged", "net"), "ce_ann"]
    rows = []
    for k in acc.index:
        a = acc.loc[k]
        s = f"bsc_{k}"
        ce = perf.loc[(s, "net"), "ce_ann"] - ce_u if (s, "net") in perf.index else np.nan
        sr = perf.loc[(s, "net"), "sharpe"] if (s, "net") in perf.index else np.nan
        rows.append(_row([FC_LABEL.get(k, k), num(a["qlike_ratio"], 3), pval(a["dm_p"]) if k != "rv126" else "--",
                          num(a["mz_alpha"] * 1e3, 2), num(a["mz_beta"]), "yes" if bool(a["in_mcs"]) else "no",
                          num(sr), pct(ce)]))
    lk = res["link"]
    header = _row(["Forecaster", "QLIKE ratio", "$p$(DM)", "MZ $a\\times 10^3$", "MZ $b$", "In MCS", "SR",
                   "$\\Delta$CE"])
    note = ("Forecasts of next-month realised variance of WML, out of sample. QLIKE ratio: average QLIKE loss "
            "relative to the 126-day rolling realised variance (below 1 is more accurate); $p$(DM): two-sided "
            "Diebold--Mariano $p$-value with the Harvey--Leybourne--Newbold correction against the same benchmark; "
            "MZ: Mincer--Zarnowitz regression of realised on forecast variance; In MCS: inside the 90\\% model "
            "confidence set on QLIKE. SR and $\\Delta$CE: net Sharpe ratio and certainty-equivalent gain (per cent) "
            "of Barroso--Santa-Clara scaling with that forecast. Spearman rank correlation between the QLIKE ratio "
            f"and $\\Delta$CE across the {lk['n']} forecasters: {num(lk['spearman_rho'])} ($p={pval(lk['p'])}$).")
    return wrap(rows, header, "lrrrrrrr", "Forecast accuracy and economic value", "forecast_accuracy", note)


def _multipliers(res: dict, tier: str, s: str) -> tuple[float, float]:
    s0, s1 = window(res, tier)
    w = common_months(res["returns"][tier].loc[s0:s1])
    if f"{s}|net" not in w:
        return np.nan, np.nan
    return (P.cost_multiplier_zero(w[f"{s}|gross"], w[f"{s}|net"]),
            P.cost_multiplier_breakeven(w[f"{s}|gross"], w[f"{s}|net"], w["unmanaged|gross"], w["unmanaged|net"]))


def costs(res: dict) -> str:
    rows = []
    for t in TIERS:
        cells = [TIER_SHORT[t]]
        for s in ("unmanaged", "bsc_rv126", "cowy"):
            k0, ku = _multipliers(res, t, s)
            cells += [num(k0)] if s == "unmanaged" else [num(k0), num(ku)]
        cells.append(pct(res["breakeven"][t].get("bsc_rv126", np.nan), 2))
        rows.append(_row(cells))
    header = _row(["Tier", "Unm.\\ $k_0$", "BSC $k_0$", "BSC $k_u$", "COWY $k_0$", "COWY $k_u$", "BSC one-cost"])
    note = ("How much trading costs could rise before the result disappears. $k_0$: the factor by which every cost a "
            "strategy pays in the middle scenario (trades, futures rolls, hedge) can be multiplied before its net "
            "Sharpe ratio reaches zero; $k_u$: the factor at which the managed and unmanaged net Sharpe ratios are "
            "equal ($\\infty$: the managed strategy stays ahead at any cost up to 50 times). Middle-scenario one-way "
            "costs are 0.30\\% (tier 1), 0.10\\% (tiers 2 and 3, cash delivery, and tier F, single-stock futures, "
            "with rolls at 0.02\\%), each floored by the statutory charges in force in that month. BSC one-cost: "
            "the single one-way cost per unit traded, rolls included, at which the managed and unmanaged net Sharpe "
            "ratios are equal, in per cent, a conservative measure for the futures tiers because it prices rolls as "
            "full trades. Out of sample, each tier's evaluation months.")
    return wrap(rows, header, "lrrrrrr", "Break-even trading costs", "costs", note)


def episodes(res: dict) -> str:
    ep, loss, rec = res["episodes"], res["episodes_loss"], res["episodes_recovery"]
    w = res["returns"]["tier1"]["bsc_rv126|w"]
    keys = ["unmanaged", "bsc_rv126", "wang_yan", "dm_rt", "cowy"]
    rows = []
    for i in ep.index:
        e = ep.loc[i]
        w_loss = (np.nan if pd.isna(loss.loc[i, "bsc_rv126"])
                  else w.loc[(w.index > e["start"]) & (w.index <= e["trough"])].mean())
        rows.append(_row([month(e["start"]), month(e["trough"]), month(e["end"]) if not pd.isna(e["end"]) else "open",
                          pct(e["depth"]), *[pct(loss.loc[i, k]) for k in keys], num(w_loss),
                          *[pct(rec.loc[i, k]) for k in keys[:3]]]))
    header = ("& & & & \\multicolumn{6}{c}{Loss phase} & \\multicolumn{3}{c}{Recovery phase} \\\\ "
              "\\cmidrule(lr){5-10}\\cmidrule(lr){11-13}\n"
              + _row(["Peak", "Trough", "End", "Depth", "Unm.", "BSC", "WY", "DM", "COWY", "BSC $w$", "Unm.", "BSC",
                      "WY"]))
    note = ("Drawdowns of the IIMA WML factor as published deeper than 20\\%. Depth: peak-to-trough loss of WML. "
            "Loss phase: cumulative return from the month after the peak to the trough; recovery phase: from the "
            "month after the trough to the month WML regains its peak (open: not regained by December 2025). "
            "Returns in per cent, tier 1, before costs; BSC $w$: average Barroso--Santa-Clara exposure over the loss "
            "phase. -- means the strategy has no return for part of the window.")
    return wrap(rows, header, "lllrrrrrrrrrr", "Momentum drawdown episodes", "episodes", note)


def option_regression(res: dict) -> str:
    label = {"wml": "WML", "winners": "Winners", "losers": "Losers", "F": "Tier F"}
    coefs = ["a0", "a_B", "b0", "b_B", "b_BU"]
    rows = []
    panels = [("Tier 1: IIMA WML, October 1993 to December 2025", res["option_regressions"])]
    if res.get("option_regressions_futures") is not None:
        panels.append(("Tier F: stock-futures momentum, January 2003 to December 2025", res["option_regressions_futures"]))
    for title, o in panels:
        rows.append(_panel(title, 7))
        for k in o.index:
            r = o.loc[k]
            rows.append(_row([label.get(k, k), *[pct(r[c], 2) if c.startswith("a") else num(r[c]) for c in coefs],
                              num(r["n"], 0)]))
            rows.append(_row(["", *[tstat(r[f"t_{c}"]) for c in coefs], ""]))
    header = _row(["Series", "$\\alpha_0$", "$\\alpha_B$", "$\\beta_0$", "$\\beta_B$", "$\\beta_{B,U}$", "$N$"])
    note = ("Daniel and Moskowitz (2016) regression $R_t = (\\alpha_0 + \\alpha_B I_{B,t-1}) + (\\beta_0 + I_{B,t-1}"
            "(\\beta_B + I_{U,t}\\beta_{B,U}))R_{m,t} + \\varepsilon_t$, monthly to December 2025: $R_{m}$ is the "
            "IIMA market excess return, $I_B$ flags a negative cumulative market return over the past 24 months "
            "and $I_U$ a positive market excess return in month $t$. Winners and losers as in "
            "Tables~\\ref{tab:crash_months} and~\\ref{tab:crash_months_futures}. $\\alpha$ in per cent a month. "
            "Newey--West $t$-statistics (6 lags) in parentheses.")
    return wrap(rows, header, "lrrrrrr", "Option-like behaviour of momentum in bear markets", "option_regression",
                note)


def vix(res: dict) -> str:
    perf, tests, acc = res["vix_perf"], res["vix_tests"], res["vix_accuracy"]
    rows = []
    ce_u = perf.loc["unmanaged", "ce_ann"]
    for s in perf.index:
        p = perf.loc[s]
        t = tests.loc[s] if s in tests.index else None
        rows.append(_row([STRAT_LABEL.get(s, s) if s != "bsc_rv126" else "RV, 126 days", num(p["sharpe"]),
                          pct(p["ce_ann"] - ce_u) if s != "unmanaged" else "--", pct(p["worst_month"]), pct(p["mdd"]),
                          pval(t["sr_diff_boot_p"]) if t is not None else "--",
                          (pct(t["span_alpha_ann"]) + stars(_p_from_t(t["span_t"]))) if t is not None else "--",
                          tstat(t["span_t"]) if t is not None else "--"]))
    header = _row(["Strategy", "SR", "$\\Delta$CE", "Worst", "MDD", "$p$(SR)", "$\\alpha$", "$t(\\alpha)$"])
    qa = acc["qlike_ratio"]
    lc = acc["log_corr"] if "log_corr" in acc else pd.Series(dtype=float)
    note = ("Tier 1 after costs, 2010 to 2025, the period with enough India VIX history for real-time fits. VIX "
            "forecast: Barroso--Santa-Clara scaling with a forecast of next-month WML variance from a regression of "
            "log realised variance on the log of the squared India VIX at the end of the previous month, refitted "
            "each January. VIX-conditional: the 126-day scaling applied only in months after India VIX closed "
            "above its expanding 80th percentile, full exposure otherwise. QLIKE ratio "
            f"against the 126-day forecast: VIX forecast {num(qa.get('vix', np.nan), 3)}, HAR "
            f"{num(qa.get('har', np.nan), 3)}. Correlation of the log forecast with log realised variance: VIX "
            f"forecast {num(lc.get('vix', np.nan))}, 126-day {num(lc.get('rv126', np.nan))}, HAR "
            f"{num(lc.get('har', np.nan))}. Columns as in Table~\\ref{{tab:headline}}.")
    return wrap(rows, header, "lrrrrrrr", "India VIX as a volatility signal", "vix", note)


# ---------------------------------------------------------------- robustness (supplement)

def _hm_cells(r) -> list[str]:
    return [num(r.sharpe), num(r.sharpe_unmanaged), pct(r.ce_gain), pct(r.mdd), pval(r.p_boot), num(r.n, 0)]


HM_HEAD = ["SR", "SR unm.", "$\\Delta$CE", "MDD", "$p$(SR)", "$N$"]
HM_NOTE = ("SR: net Sharpe ratio of the strategy; SR unm.: of the unmanaged series over the same months; "
           "$\\Delta$CE: certainty-equivalent gain in per cent; MDD: maximum drawdown of the strategy in per cent; "
           "$p$(SR): two-sided bootstrap $p$-value for equal Sharpe ratios.")


def rob_target_cap(res: dict) -> str:
    d = res["robust"]["target_cap"]
    d = d[d.strategy == "bsc_rv126"]
    rows = [_row([pct(r.target_ann, 0), num(r.cap, 1), *_hm_cells(r), num(r.w_mean), pct(r.share_capped, 0)])
            for r in d.itertuples()]
    header = _row(["Target", "Cap", *HM_HEAD, "Mean $w$", "Capped"])
    note = ("Barroso--Santa-Clara scaling with the 126-day forecast, tier 1, after costs, out of sample, for "
            "annual volatility targets (per cent) and leverage caps ($\\infty$: no cap). Capped: share of months at "
            "the cap, per cent. " + HM_NOTE)
    return wrap(rows, header, "rr" + "r" * 8, "Volatility target and leverage cap", "rob_target_cap", note)


def rob_rebalance_refit(res: dict) -> str:
    d = res["robust"]["rebalance_refit"]
    rows = []
    for check, title in (("rebalance", "Rebalancing of the exposure"), ("refit", "Refitting of forecast parameters")):
        sub = d[d.check == check]
        if sub.empty:
            continue
        rows.append(_panel(title, 8))
        rows += [_row([STRAT_LABEL.get(r.strategy, r.strategy), r.variant, *_hm_cells(r)]) for r in sub.itertuples()]
    header = _row(["Strategy", "Variant", *HM_HEAD])
    note = ("Tier 1, after costs, out of sample. Quarterly: exposure set in January, April, July and October and "
            "held for three months. Monthly refit: GJR-GARCH and HAR parameters re-estimated every month instead of "
            "every January. " + HM_NOTE)
    return wrap(rows, header, "llrrrrrr", "Rebalancing frequency and refitting", "rob_rebalance_refit", note)


def rob_costs_turnover(res: dict) -> str:
    d = res["robust"]["costs_turnover"]
    d = d[d.strategy == "bsc_rv126"]
    grid = sorted(d.turnover.unique())
    rows = []
    for t in [t for t in TIERS if t in set(d.tier)]:
        rows.append(_panel(TIER_LABEL[t], 2 + len(grid) * 2))
        for scen in ("low", "mid", "high"):
            sub = d[(d.tier == t) & (d.scenario == scen)].set_index("turnover")
            if sub.empty:
                continue
            cells = []
            for g in grid:
                cells += [num(sub.loc[g, "sharpe"]), num(sub.loc[g, "sharpe_unmanaged"])]
            rows.append(_row(["", scen, *cells]))
    header = ("& & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Turnover {pct(g, 0)}\\%}}" for g in grid) + " \\\\ "
              + "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(grid))) + "\n"
              + _row(["", "Costs", *(["BSC", "Unm."] * len(grid))]))
    note = ("Net Sharpe ratios of Barroso--Santa-Clara scaling (BSC, 126-day forecast) and of the unmanaged series, "
            "out of sample, by cost scenario and one-way monthly turnover of each momentum leg (18\\% measured on "
            "Nifty 500 stocks). One-way costs per unit traded: tier 1 0.15\\%, 0.30\\%, 0.50\\%; tiers 2 and 3 "
            "0.05\\%, 0.10\\%, 0.20\\% (low, mid, high), each floored by the statutory charges.")
    return wrap(rows, header, "ll" + "rr" * len(grid), "Trading costs and turnover", "rob_costs_turnover", note)


def rob_subperiods(res: dict) -> str:
    d = res["robust"]["subperiods"]
    rows = []
    for t in [t for t in TIERS if t in set(d.tier)]:
        rows.append(_panel(TIER_LABEL[t], 8))
        sub = d[d.tier == t]
        rows += [_row([r.period, SHORT.get(r.strategy, r.strategy), *_hm_cells(r)]) for r in sub.itertuples()]
    header = _row(["Period", "Strategy", *HM_HEAD])
    note = ("After costs. 1994 to 2003 precedes the main evaluation window; only the parameter-free "
            "Barroso--Santa-Clara scaling is reported there. For the stock-level tiers, the two halves of their "
            "evaluation window and the window without the 2009 rebound. " + HM_NOTE)
    return wrap(rows, header, "llrrrrrr", "Sub-periods", "rob_subperiods", note)


def rob_data(res: dict) -> str:
    rb = res["robust"]
    rows = [_panel("Panel A: agreement of the 2025-09 and 2025-12 releases, daily returns", 7)]
    for k, v in rb["drift"].items():
        if k == "legs":
            continue
        rows.append(_row([k, num(v["corr_daily"], 4), num(v["corr_monthly"], 4), pct(v["mean_diff_ann"], 2),
                          pct(v["te_ann"], 2), num(v["n_days"], 0), ""]))
    rows.append(_panel("Panel B: headline strategy under alternative data", 7))
    rows.append(_row(["Data", "Strategy", "SR", "SR unm.", "$\\Delta$CE", "MDD", "$p$(SR)"]))
    for r in rb["drift_headline"].itertuples():
        rows.append(_row([f"Release {r.release}", SHORT.get(r.strategy, r.strategy), num(r.sharpe),
                          num(r.sharpe_unmanaged), pct(r.ce_gain), pct(r.mdd), pval(r.p_boot)]))
    for r in rb["no_survivorship"].itertuples():
        lab = "Survivorship-adjusted" if r.survivorship_adjusted else "Unadjusted files"
        rows.append(_row([lab, SHORT.get(r.strategy, r.strategy), num(r.sharpe), num(r.sharpe_unmanaged),
                          pct(r.ce_gain), pct(r.mdd), pval(r.p_boot)]))
    for r in rb.get("first_run", pd.DataFrame()).itertuples():
        rows.append(_row(["Rebalanced daily", SHORT.get(r.strategy, r.strategy), num(r.sharpe), num(r.sharpe_unmanaged),
                          pct(r.ce_gain), pct(r.mdd), pval(r.p_boot)]))
    header = _row(["Factor", "Corr.\\ daily", "Corr.\\ monthly", "Mean diff.", "Track. err.", "Days", ""])
    win = rb["drift_headline"]["window"].iloc[0] if "window" in rb["drift_headline"] else ""
    note = ("Panel A: correlation, annualised mean difference and tracking error (per cent) of the factor returns "
            "in the two releases on their common days. Panel B: tier 1 after costs; the release comparison uses "
            f"the common window {win.replace('..', ' to ')}, the survivorship comparison the main window. "
            "Rebalanced daily: the construction of the first run, with monthly returns compounded from the factor's "
            "daily long--short returns as the library publishes them and without the costs of resetting drifted "
            "legs. " + HM_NOTE)
    return wrap(rows, header, "lrrrrrr", "Data vintage and survivorship adjustment", "rob_data", note)


def rob_index(res: dict) -> str:
    rb = res["robust"]
    rows = [_panel("Panel A: Nifty200 Momentum 30 total-return index, the IIMA big-winner leg and the Nifty 50", 8)]
    lab = {"index": "Momentum 30 index", "winners_leg": "IIMA big winners", "nifty50": "Nifty 50"}
    for period, v in rb["momentum_index"].items():
        for k in ("index", "winners_leg", "nifty50"):
            rows.append(_row([_period_label(period), lab[k], pct(v["mean_ann"][k]), pct(v["vol_ann"][k]),
                              num(v["sharpe"][k]), num(v["corr_index_winners"]) if k == "winners_leg" else "--",
                              num(v["beta_index_on_nifty50"]) if k == "index" else "--", num(v["n"], 0)]))
    rows.append(_panel("Panel B: volatility management of the investable index, after costs", 8))
    rows.append(_row(["Period", "Costs", "SR", "SR index", "$\\Delta$CE", "MDD", "MDD index", "$p$(SR)"]))
    for r in rb["index_managed"].itertuples():
        rows.append(_row([_period_label(r.period), f"{r.scenario} ({pct(r.one_way_cost, 2)}\\%)", num(r.sharpe),
                          num(r.sharpe_unmanaged), pct(r.ce_gain), pct(r.mdd), pct(r.mdd_unmanaged), pval(r.p_boot)]))
    header = _row(["Period", "Series", "Mean", "Vol.", "SR", "Corr.", "Beta", "$N$"])
    note = ("Monthly excess returns. Panel A: annualised mean and volatility in per cent; Corr.: correlation of the "
            "index with the IIMA big-winner leg; Beta: of the index on the Nifty 50. The index was launched in "
            "August 2020; earlier values are the index provider's back-calculation from April 2005. Panel B: "
            "the index held through a fund and scaled by Barroso--Santa-Clara with the 126-day forecast (12\\% "
            "target, cap 2), paying the one-way cost on changes of exposure and a 1\\% financing spread above "
            "full investment; fund fees are not deducted from either series. " + HM_NOTE)
    return wrap(rows, header, "llrrrrrr", "An investable momentum index", "rob_index", note)


def _period_label(p: str) -> str:
    return {"live_2020-09_2025-12": "2020-09 to 2025-12 (live)", "2005-05_2025-12": "2005-05 to 2025-12",
            "2006-01_2025-12": "2006-01 to 2025-12"}.get(p, p)


def inference(res: dict) -> str:
    """Panel A: tests of equal Sharpe ratios for the headline rule against the unmanaged series. Panel B: the
    managed strategy's own Sharpe ratio, the value of timing at optimal leverage, and the timing checks."""
    ann = math.sqrt(12.0)
    rows = [_panel("Panel A: tests of equal Sharpe ratios, Barroso--Santa-Clara against the unmanaged series", 10)]
    for t in TIERS:
        sn, tn = res["snooping"][t], res["tests"][t].loc[("bsc_rv126", "net")]
        b, lo = sn.get("block_sensitivity", {}), sn.get("leave_2008_09_out", {})
        ex = res.get("inference_extra", {}).get(t, {}).get("bsc_rv126", {})
        rows.append(_row([TIER_SHORT[t], *[pval(b.get(f"circular_{k}", np.nan)) for k in (3, 6, 12, 24)],
                          pval(ex.get("p_one_sided", np.nan)), pval(ex.get("p_basic", np.nan)),
                          pval(tn.get("jk_p", np.nan)), pval(lo.get("sr_diff_boot_p", np.nan)),
                          _interval(tn["sr_diff_ci_lo"] * ann, tn["sr_diff_ci_hi"] * ann)]))
    rows.append(_panel("Panel B: the managed strategy, the value of timing and the timing checks", 10))
    rows.append(_row(["", "SR", "90\\% interval", "$p$(SR$=0$)", "$\\Delta$CE$^{*}$", "90\\% interval",
                      "vs constant", "Placebo", "", ""]))
    for t in TIERS:
        tn = res["tests"][t].loc[("bsc_rv126", "net")]
        ex = res.get("inference_extra", {}).get(t, {}).get("bsc_rv126", {})
        rows.append(_row([TIER_SHORT[t], num(ex.get("sharpe", np.nan)), _interval(ex.get("sharpe_lo"), ex.get("sharpe_hi")),
                          pval(ex.get("p_zero", np.nan)), pct(ex.get("ce_opt", np.nan)),
                          _interval(ex.get("ce_opt_lo"), ex.get("ce_opt_hi"), pct),
                          pval(tn.get("static_boot_p", np.nan)), pval(tn.get("placebo_p", np.nan)), "", ""]))
    header = _row(["Tier", "$b=3$", "$b=6$", "$b=12$", "$b=24$", "One-sided", "Basic", "JK", "No 08--09",
                   "90\\% interval"])
    note = ("Barroso--Santa-Clara scaling (126-day forecast) after costs, each tier's evaluation months. Panel A: "
            "$b=3$ to $b=24$, two-sided studentised circular block bootstrap $p$-values for equal Sharpe ratios with "
            "block length $b$ months ($b=6$ is the pre-specified test); One-sided, the studentised test with "
            "$b=6$ for a higher Sharpe ratio, the only one of these tests with close to nominal size in a simulation "
            "calibrated to these data (Section~\\ref{sec:results}); Basic, the two-sided basic (not studentised) block "
            "bootstrap; JK, the Jobson--Korkie test with Memmel's correction, which assumes normal returns; No "
            "08--09, the pre-specified test with January 2008 to "
            "December 2009 left out; 90\\% interval, percentile interval for the annualised Sharpe-ratio "
            "difference. Panel B: SR, the managed strategy's net Sharpe ratio with a 90\\% percentile interval and "
            "a two-sided bootstrap $p$-value for a zero Sharpe ratio; $\\Delta$CE$^{*}$, the certainty-equivalent "
            "gain at optimal leverage, per cent a year, with a 90\\% percentile interval; vs constant, two-sided "
            "bootstrap $p$-value against the volatility-matched constant exposure, which isolates timing from "
            "lower average risk; Placebo, the share of circular shifts of the weights (12 months up to the sample "
            "length less 12) whose gross Sharpe ratio is at least the actual one; neighbouring shifts are highly "
            "dependent, and the smallest attainable value is one over the number of shifts plus one. 10{,}000 resamples, "
            "block length 6, throughout.")
    return wrap(rows, header, "lrrrrrrrrc", "Inference for the headline rule", "inference", note, compact=True)


def tails(res: dict) -> str:
    """Left-tail differences, Barroso--Santa-Clara minus the unmanaged series and minus the constant exposure."""
    panels = (("Against the unmanaged series", lambda ex: ex.get("bsc_rv126", {}).get("tails")),
              ("Against the constant exposure with the same average risk", lambda ex: ex.get("bsc_vs_constant_tails")))
    rows = []
    for title, get in panels:
        rows.append(_panel(title, 7))
        for tier in TIERS:
            d = get(res.get("inference_extra", {}).get(tier, {}))
            if not d:
                continue
            cells = []
            for k in ("cvar5", "worst", "mdd"):
                cells += [pct(d[k]["diff"]), _interval(d[k]["ci"][0], d[k]["ci"][1], pct)]
            rows.append(_row([TIER_SHORT[tier], *cells]))
    header = _row(["Tier", "ES", "90\\% interval", "Worst", "90\\% interval", "MDD", "90\\% interval"])
    note = ("Barroso--Santa-Clara scaling (126-day forecast) after costs, minus the unmanaged series (first panel) "
            "or minus the constant exposure with the same average risk (second panel), each tier's evaluation months, "
            "percentage points; positive means a smaller left tail. ES: expected shortfall, the mean of the worst "
            "5\\% of months; Worst: worst month; MDD: maximum drawdown. Intervals: percentile circular block bootstrap "
            "(block length 6, 10{,}000 resamples, months resampled jointly). The maximum drawdown depends on the "
            "order of returns, which the bootstrap keeps only within blocks, so its intervals are rough and need not "
            "contain the estimate.")
    return wrap(rows, header, "lrrrrrr", "Do the rules tame crashes? Left-tail differences", "tails", note,
                compact=True)


def mechanism(res: dict) -> str:
    """Mean return in the most volatile third of months minus the other months, with Newey--West t-statistics."""
    rows = []
    for tier in TIERS:
        m = res.get("mechanism", {}).get(tier)
        if not m:
            continue
        cells = []
        for k in ("long_short", "long_short_without_2009", "winners", "losers"):
            v = m.get(k)
            cells += [pct(v["diff_ann"]), tstat(v["t"])] if v else ["--", ""]
        rows.append(_row([TIER_SHORT[tier], *cells]))
    header = _row(["Tier", "Long--short", "", "Without 2009", "", "Winners", "", "Losers", ""])
    note = ("Annualised difference, in percentage points, between the mean monthly return in the third of months "
            "with the highest 126-day variance forecast (made at the end of the previous month) and the mean in the "
            "other months, from a regression on an indicator of that third, with Newey--West $t$-statistics (6 lags) "
            "in parentheses. Long--short: the unmanaged tier before costs. Winners and Losers: the returns, in excess "
            "of cash, of the two legs behind it (a positive value for losers means they rose, which costs the "
            "long--short book); legs are shown where the data give them.")
    return wrap(rows, header, "lrrrrrrrr", "Momentum returns in volatile months", "mechanism", note, compact=True)


def terciles(res: dict) -> str:
    """Unmanaged returns in the thirds of months with the lowest, middle and highest forecast volatility."""
    tab = res["terciles"]
    rows = []
    for tier in TIERS:
        d = tab[tab["tier"] == tier].set_index("tercile")
        if d.empty:
            continue
        cells = []
        for k in (1, 2, 3):
            cells += [pct(d.loc[k, "forecast_vol_ann"]), pct(d.loc[k, "mean_ann"]), pct(d.loc[k, "vol_ann"]),
                      num(d.loc[k, "sharpe"])]
        rows.append(_row([TIER_SHORT[tier], *cells]))
    header = ("& \\multicolumn{4}{c}{Lowest third} & \\multicolumn{4}{c}{Middle third} & "
              "\\multicolumn{4}{c}{Highest third} \\\\ \\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\n"
              + _row(["Tier", *(["Fcst", "Mean", "Vol.", "SR"] * 3)]))
    note = ("Unmanaged gross monthly returns of each tier over its evaluation months, sorted into thirds by the "
            "126-day variance forecast made at the end of the previous month (the forecast behind the headline "
            "rule). Fcst: average forecast volatility; Mean and Vol.: annualised mean return and volatility, per "
            "cent; SR: annualised Sharpe ratio. The sort uses the whole sample's forecasts, so it describes the "
            "data and is not a strategy.")
    return wrap(rows, header, "l" + "r" * 12, "Momentum returns by forecast volatility", "terciles", note,
                compact=True)


def family_futures(res: dict) -> str:
    return family(res, "F", "family_futures")


def nse_data(res: dict) -> str:
    c, s = res["nse_check"], res["stock_check"]
    per = ["2003-2005", "2006-2016", "2017-"]
    used = c["factors_used"]
    src = {"futures": "Exchange futures adjustment", "zero_return": "Zero return (demerger, rights issue)",
           "record": "Split, bonus or consolidation record", "detected": "Opening gap at a standard ratio"}
    rows = [_panel("Price-adjustment events used, by source", 4)]
    rows += [_row([label, *[num(used.get(f"{k} {p}", 0), 0) for p in per]]) for k, label in src.items()]
    rv, dv = c["records_vs_futures"], c["detector_vs_futures"]
    rows.append(_panel("Agreement with the exchange's futures adjustment", 4))
    rows += [
        _row(["Records on days with a futures adjustment reading", *[num(rv[p]["records_on_futures_days"], 0) for p in per]]),
        _row(["\\quad share matching the futures factor (\\%)", *[pct(rv[p]["share_matching_futures_factor"]) for p in per]]),
        _row(["\\quad share where the futures show no adjustment (\\%)",
              *[pct(rv[p]["share_where_futures_show_no_adjustment"]) for p in per]]),
        _row(["Futures adjustments of 30\\% or more", *[num(rv[p]["futures_adjustments_of_30pct_or_more"], 0) for p in per]]),
        _row(["\\quad share with a record within 3 days (\\%)", *[pct(rv[p]["share_with_a_record_within_3_days"]) for p in per]]),
        _row(["\\quad share found by the opening-gap rule (\\%)", *[pct(dv[p]["share_of_futures_adjustments_detected"]) for p in per]]),
        _row(["Opening-gap detections confirmed by futures (\\%)", *[pct(dv[p]["share_confirmed_by_futures"]) for p in per]]),
    ]
    header = _row(["", "2003--2005", "2006--2016", "2017--2025"])
    sw, leg = s["stocks_with_futures"], s["stocks_per_leg"]
    note = (f"NSE daily bhavcopies, {c['first_day']} to {c['last_day']}: {num(c['cash_rows'], 0)} cash-market and "
            f"{num(c['futures_rows'], 0)} single-stock futures rows. Every row carries the symbol the company trades "
            f"under today ({num(c['stocks_with_an_older_symbol'], 0)} stocks traded under an older symbol). The old "
            "cash files do not adjust the previous close on ex-dates, so returns use price-adjustment factors from, "
            "in order: the exchange's own futures adjustment (previous open interest over open interest net of its "
            "reported change), accepted only when every contract agrees and the futures price confirms it; a zero "
            "return on demerger and rights ex-dates; NSE's split, bonus and consolidation records, kept when the "
            "opening price confirms them; and, before 2006 only, opening gaps within 5\\% of a standard split or "
            "bonus ratio. From 2017 NSE often reports the change in open interest unadjusted, so the futures reading "
            "shows no adjustment on most later ex-dates and records take over. Stocks with futures at a month-end: "
            f"{num(sw['min'], 0)} to {num(sw['max'], 0)} (median {num(sw['median'], 1)}); stocks per leg: median "
            f"{num(leg['winners_median'], 0)} winners and {num(leg['losers_median'], 0)} losers. The monthly tier F "
            f"return correlates {num(s['corr_F_with_iima_tier1'])} with the IIMA WML factor and "
            f"{num(s['corr_F_with_iima_tier2'])} with its big-stock long--short over {s['first'][:7]} to "
            f"{s['last'][:7]}.")
    return wrap(rows, header, "lrrr", "Stock-level data from NSE files: price adjustments and their checks",
                "nse_data", note)


def rob_singh(res: dict) -> str:
    d, states = res["robust"]["singh"], res["robust"].get("singh_states", {})
    rows = []
    for (tier, comp), g in d.groupby(["tier", "comparison"], sort=False):
        st = states.get(f"{tier}_{comp}", {})
        n = sum(st.values()) or np.nan
        share = "/".join(pct(st.get(k, 0) / n, 0) for k in ("both", "long", "short"))
        for r in g.itertuples():
            rows.append(_row([TIER_SHORT[tier], "per month" if comp == "per_month" else "cumulative",
                              STRAT_LABEL[r.strategy], *_hm_cells(r), share if r.strategy == "singh" else ""]))
    header = _row(["Tier", "24-month return", "Strategy", *HM_HEAD, "Both/long/short"])
    note = ("The market-state rule of Singh, Walia, Panda and Gupta (2022) run on this paper's data, after costs: both "
            "legs in normal months, only the winners after a market rise and only the short losers after a fall in "
            "abnormal months, where a month is abnormal when the lagged one-month market return exceeds the lagged "
            "24-month return in size. The paper does not say whether the 24-month return is compared per month "
            "(divided by 24) or cumulatively; both readings are shown. Each leg opened or closed is costed as one "
            "unit traded, on top of the legs' normal turnover. Both/long/short: share of months in each state, per "
            "cent. Tier 1 over each tier's evaluation months. " + HM_NOTE)
    return wrap(rows, header, "lll" + "r" * 7, "A market-state benchmark from the Indian literature", "rob_singh", note,
                compact=True)


def rob_stock(res: dict) -> str:
    rb = res["robust"]
    rows = [_panel("Real-time Daniel--Moskowitz, over the years it exists", 9)]
    for r in rb["stock_dm_late"].itertuples():
        rows.append(_row([TIER_SHORT[r.tier], STRAT_LABEL[r.strategy], r.window.replace("..", " to "), *_hm_cells(r)]))
    rows.append(_panel("Tier F, costs: statutory charges plus the measured high--low half-spread", 9))
    for r in rb["stock_cost_stress"].itertuples():
        med = "" if _missing(r.median_one_way) else f" ({pct(r.median_one_way, 2)})"
        costs = {"statutory + CS half-spread": "CS clipped", "statutory + AR half-spread": "AR clipped",
                 "statutory + CS averaged half-spread": "CS averaged",
                 "statutory + AR averaged half-spread": "AR averaged"}.get(r.costs, r.costs)
        rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], f"{costs}{med}", *_hm_cells(r)]))
    rows.append(_panel("Tier F, legs weighted by traded value", 9))
    for r in rb["stock_value_weighted"].itertuples():
        rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], f"{r.weighting} weights", *_hm_cells(r)]))
    if "stock_construction" in rb:
        rows.append(_panel("Tier F, other leg sizes (equal weights)", 9))
        for r in rb["stock_construction"].itertuples():
            rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], f"legs of {pct(r.leg_fraction, 0)}\\%", *_hm_cells(r)]))
    if "stock_raw_zero_return" in rb:
        rows.append(_panel("Tier F, raw prices on demerger and rights ex-dates", 9))
        for r in rb["stock_raw_zero_return"].itertuples():
            rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], "raw prices, rebuilt", *_hm_cells(r)]))
    if "stock_cap1" in rb:
        rows.append(_panel("Tier F, exposure capped at 1", 9))
        for r in rb["stock_cap1"].itertuples():
            rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], "exposure capped at 1", *_hm_cells(r)]))
    if "stock_margin" in rb:
        rows.append(_panel("Tier F, margin held in cash that earns nothing", 9))
        for r in rb["stock_margin"].itertuples():
            rows.append(_row(["Tier F", STRAT_LABEL[r.strategy], f"{pct(r.margin, 0)}\\% margin", *_hm_cells(r)]))
    header = _row(["Tier", "Strategy", "Variant", *HM_HEAD])
    dm = rb["stock_dm_late"]
    dm = dm[dm["strategy"] == "dm_rt"]
    exposure = ""
    if "w_mean" in dm:
        exposure = (" Its average exposure is " + ", ".join(f"{num(r.w_mean)} ({TIER_SHORT[r.tier].replace('Tier', 'tier')})"
                                                            for r in dm.itertuples()) + ".")
    note = ("Stock-level tiers, after costs. First panel: the real-time Daniel--Moskowitz rule from the first January "
            "in which it can be estimated, with Barroso--Santa-Clara scaling over the same months." + exposure +
            " Second panel: "
            "each month's one-way cost set to the statutory futures charges plus the median half-spread of the "
            "stocks traded, measured in the trading month on the near-month futures with the estimator of Corwin and "
            "Schultz (2012, CS), from daily high and low prices, or of Abdi and Ranaldo (2017, AR), from daily close, "
            "high and low prices, with negative two-day estimates set to "
            "zero before averaging (clipped) or averaged first and only a negative monthly mean set to zero "
            "(averaged); median one-way cost in brackets, per cent. For stocks as volatile as these, the clipped "
            "estimates are close to what the estimators report from noise alone when there is no spread "
            "(Section~\\ref{sec:data}). Third panel: legs "
            "weighted by "
            "each stock's average daily traded value in the formation month. Other leg sizes: the top and bottom 20\\% "
            "or 40\\% of the universe instead of 30\\%. Raw prices, rebuilt: tier F rebuilt from the start with the raw price "
            "move kept on every demerger and rights ex-date (as if the value passed to shareholders were lost), which "
            "changes signals, legs, forecasts and exposures. Exposure capped at 1: the headline rule with a cap of 1 instead "
            "of 2, so the gross futures position never exceeds twice the capital. Last panel: margin equal to a quarter "
            "of the gross futures position (long plus short) held in cash that earns nothing, so each month's return "
            "loses the cash rate on that amount. " + HM_NOTE)
    return wrap(rows, header, "lll" + "r" * 6, "Stock-level tiers: robustness", "rob_stock", note, compact=True)


def paper_facts(ret_F: pd.DataFrame, ret_FL: pd.DataFrame, counts: pd.DataFrame, window_stock: tuple[str, str],
                dates=("2003-01", "2004-01", "2009-01", "2015-01", "2020-01", "2025-12")) -> dict:
    """Numbers quoted in the text about the stock-level tiers, from saved results: measured one-way leg turnover of
    the unmanaged books (tier F net of its monthly roll of 4 units), exposures, and the size of the universe."""
    s0, s1 = window_stock
    F, FL = ret_F.loc[s0:s1], ret_FL.loc[s0:s1]
    c = counts.copy()
    c.index = c.index.to_period("M").astype(str)
    return {"turnover_F": float(((F["unmanaged|traded"] - 4.0) / 4.0).mean()),
            "turnover_FL": float((FL["unmanaged|traded"] / 2.0).mean()),
            "mean_w_bsc_F": float(F["bsc_rv126|w"].mean()),
            "share_cowy_short_F": float((F["cowy|w"] < 0).mean()),
            "stocks_with_futures": {d: int(c.loc[d, "with_futures"]) for d in dates if d in c.index},
            "ban_names_kept_out": int(c["kept_out_by_ban"].sum()),
            "months_with_ban_exclusion": int((c["kept_out_by_ban"] > 0).sum())}


def trading_facts(ret: pd.DataFrame, window: tuple[str, str],
                  strategies: tuple[str, ...] = ("unmanaged", "bsc_rv126")) -> dict:
    """Average value traded a month, in units of capital (rolls and hedges included), over the evaluation window."""
    win = ret.loc[window[0]:window[1]]
    return {s: float(win[f"{s}|traded"].mean()) for s in strategies if f"{s}|traded" in win}


def exposure_extremes(ret: pd.DataFrame, fc: pd.Series, window: tuple[str, str], strategy: str = "bsc_rv126") -> dict:
    """Lowest and highest exposure of a strategy in the window, with its month and the annualised forecast volatility
    behind it (forecasts labelled, like the weights, by the month they apply to)."""
    w = ret[f"{strategy}|w"].loc[window[0]:window[1]].dropna()

    def one(t):
        return {"month": t.strftime("%Y-%m"), "w": float(w.loc[t]), "forecast_vol": float(np.sqrt(12 * fc.loc[t]))}
    return {"min": one(w.idxmin()), "max": one(w.idxmax())}


MAIN_TABLES = {"descriptives": descriptives, "crash_months": crash_months, "replication": replication,
               "crash_months_futures": crash_months_futures,
               "headline": headline, "family": family, "snooping": snooping, "forecast_accuracy": forecast_accuracy,
               "costs": costs, "episodes": episodes, "option_regression": option_regression, "vix": vix,
               "inference": inference, "family_futures": family_futures, "nse_data": nse_data,
               "terciles": terciles, "tails": tails, "mechanism": mechanism}
ROBUST_TABLES = {"rob_target_cap": rob_target_cap, "rob_rebalance_refit": rob_rebalance_refit,
                 "rob_costs_turnover": rob_costs_turnover, "rob_subperiods": rob_subperiods, "rob_data": rob_data,
                 "rob_index": rob_index, "rob_singh": rob_singh, "rob_stock": rob_stock}


def build_all(res: dict) -> dict[str, str]:
    out = {name: fn(res) for name, fn in MAIN_TABLES.items()}
    out |= {name: fn(res) for name, fn in ROBUST_TABLES.items()}
    return out
