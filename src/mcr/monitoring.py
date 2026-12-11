"""Drift monitoring by origination quarter: PSI on score and inputs, plus lagged performance.

Population stability index (PSI) compares the distribution of a variable in a new
period with the development sample (1999-2004), across fixed bins:
    PSI = sum over bins of (new% - ref%) * ln(new% / ref%)
Common thresholds: < 0.10 stable, 0.10-0.25 watch, > 0.25 significant shift.

The point of the exercise is timing. PSI can be computed the day loans are booked.
Performance (AUC, expected/actual) for a 24-month default target is only known about
24 months after the quarter ends. So the question is: in which quarter would each signal
have fired, and when would a bank have known?

Run: python -m mcr.monitoring
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mcr.config import PROJECT_ROOT, load_config  # noqa: E402
from mcr.models import metrics  # noqa: E402

PSI_WATCH, PSI_ACT = 0.10, 0.25
REF_SPLIT = "train"
INPUTS = ["fico", "orig_ltv", "orig_cltv", "orig_dti", "rate_spread", "mi_pct", "log_upb", "num_borrowers"]
EPS = 1e-4


def psi(ref: np.ndarray, new: np.ndarray, edges: np.ndarray) -> float:
    """PSI over bins defined by edges; missing values get their own bin."""
    def dist(x):
        x = np.asarray(x, dtype=float)
        miss = np.isnan(x)
        counts = np.histogram(x[~miss], bins=edges)[0]
        counts = np.append(counts, miss.sum())
        return np.maximum(counts / max(len(x), 1), EPS)

    r, n = dist(ref), dist(new)
    return float(np.sum((n - r) * np.log(n / r)))


def decile_edges(ref: np.ndarray, n: int = 10) -> np.ndarray:
    x = np.asarray(ref, dtype=float)
    x = x[~np.isnan(x)]
    vals = np.unique(x)
    if len(vals) <= n:  # discrete variable: one bin per value seen in the reference
        mids = (vals[:-1] + vals[1:]) / 2
        return np.concatenate([[-np.inf], mids, [np.inf]])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def main() -> int:
    cfg = load_config()
    rep = PROJECT_ROOT / "reports"
    df = pd.read_parquet(cfg["parquet_dir"] / "model" / "predictions.parquet")
    mob = pd.read_parquet(cfg["parquet_dir"] / "model" / "loans.parquet", columns=["loan_id", "default_mob"])
    df = df.merge(mob, on="loan_id", how="left")
    df = df[df.vintage <= 2024]
    df["default_12m"] = (df.default_mob < 12).astype(int)  # NaN (no default) -> 0
    df["quarter"] = df.vintage.astype(str) + "Q" + df.vintage_q.astype(str)
    df["qnum"] = df.vintage + (df.vintage_q - 1) / 4

    ref = df[df.split == REF_SPLIT]
    # early-warning read: in development data, this share of 24-month defaults happen by month 12
    k12 = ref.default_12m.sum() / ref.default_24m.sum()
    edges = {v: decile_edges(ref[v]) for v in ["score"] + INPUTS}

    rows = []
    for (q, qn), g in df.groupby(["quarter", "qnum"]):
        row = {"quarter": q, "qnum": qn, "loans": len(g)}
        for v in ["score"] + INPUTS:
            row[f"psi_{v}"] = psi(ref[v], g[v], edges[v])
        m = metrics(g.default_24m, g.pd_scorecard_cal)
        row.update(auc=m["auc"], actual=m["default_rate"], expected=m["mean_pd"],
                   expected_over_actual=m["mean_pd"] / m["default_rate"] if m["default_rate"] else np.nan,
                   # outcome of a 24-month window is known 24 months after the quarter ends
                   performance_known_from=qn + 0.25 + 2.0,
                   # early read: 12-month defaults vs what the model implies, known a year sooner
                   early_actual_12m=g.default_12m.mean(),
                   early_expected_over_actual=(g.pd_scorecard_cal.mean() * k12 / g.default_12m.mean()
                                               if g.default_12m.mean() else np.nan))
        rows.append(row)
    mon = pd.DataFrame(rows).sort_values("qnum")
    mon.round(4).to_csv(rep / "monitoring_by_quarter.csv", index=False)

    def first(cond):
        hit = mon[cond & (mon.qnum >= 2005)]
        return hit.quarter.iloc[0] if len(hit) else "never"

    sig = {
        "score PSI > 0.10 (watch)": first(mon.psi_score > PSI_WATCH),
        "score PSI > 0.25 (act)": first(mon.psi_score > PSI_ACT),
        "expected/actual < 0.67 (PD 1.5x too low)": first(mon.expected_over_actual < 0.67),
        "12-month early read: expected/actual < 0.67": first(mon.early_expected_over_actual < 0.67),
        "AUC < 0.75": first(mon.auc < 0.75),
    }
    print(f"share of 24-month defaults that occur by month 12 (development): {k12:.2f}")
    print("first quarter (from 2005) each signal fires:")
    for k, v in sig.items():
        print(f"  {k}: {v}")
    pd.Series(sig, name="first_quarter").to_csv(rep / "monitoring_first_signals.csv", index_label="signal")

    cols = [c for c in mon.columns if c.startswith("psi_")]
    by_period = mon.assign(period=pd.cut(mon.qnum, [1998, 2005, 2006, 2009, 2018, 2021, 2025],
                                         right=False, labels=["1999-2004", "2005", "2006-2008",
                                                              "2009-2017", "2018-2020", "2021-2024"]))
    tab = by_period.groupby("period", observed=True)[cols].mean().round(3)
    tab.to_csv(rep / "monitoring_psi_by_period.csv")
    print(tab.to_string())
    _plot(mon, rep / "monitoring_psi.png")
    return 0


SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WATCH_BG, ACT_BG = "#fdf3dc", "#fbe3e3"


def _plot(mon: pd.DataFrame, out_png) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), dpi=150, facecolor=SURFACE, sharex=True,
                                 gridspec_kw={"height_ratios": [1.15, 1]})
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(labelsize=8.5, colors=TEXT2, length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    top = max(mon.psi_score.max(), mon.psi_fico.max(), mon.psi_rate_spread.max(), mon.psi_orig_dti.max()) * 1.1
    a1.axhspan(PSI_WATCH, PSI_ACT, color=WATCH_BG, zorder=0, lw=0)
    a1.axhspan(PSI_ACT, top, color=ACT_BG, zorder=0, lw=0)
    a1.text(1999.1, (PSI_WATCH + PSI_ACT) / 2, "Watch (0.10-0.25)", va="center", fontsize=8, color=TEXT2)
    a1.text(1999.1, PSI_ACT + 0.03, "Act (> 0.25)", va="bottom", fontsize=8, color=TEXT2)
    a1.plot(mon.qnum, mon.psi_score, color=BLUE, lw=2.2, label="Scorecard score", zorder=4)
    a1.plot(mon.qnum, mon.psi_fico, color=ORANGE, lw=1.6, label="Credit score (FICO)", zorder=3)
    a1.plot(mon.qnum, mon.psi_orig_dti, color=AQUA, lw=1.6, label="Debt-to-income", zorder=3)
    a1.set_ylim(0, top)
    a1.set_title("Population stability index vs the 1999-2004 development sample, by origination quarter",
                 loc="left", fontsize=10.5, color=TEXT, pad=24)
    a1.legend(loc="upper left", bbox_to_anchor=(0, 1.1), ncol=3, frameon=False, fontsize=8.3,
              labelcolor=TEXT, borderaxespad=0)

    a2.axhline(1.0, color="#9c9c9c", lw=1, ls="--", zorder=1)
    a2.plot(mon.qnum, mon.expected_over_actual, color=BLUE, lw=2, zorder=3,
            label="24-month default: predicted / actual (known ~2 years after the quarter)")
    a2.plot(mon.qnum, mon.early_expected_over_actual, color=ORANGE, lw=1.6, zorder=3,
            label="12-month early read: predicted / actual (known ~1 year after)")
    a2.set_ylim(0, 2.0)
    a2.set_title("Calibration by origination quarter (1.0 = right level; below = model too optimistic)",
                 loc="left", fontsize=10.5, color=TEXT, pad=8)
    a2.legend(loc="upper right", frameon=False, fontsize=8.3, labelcolor=TEXT)
    a2.set_xlim(1999, 2025)
    a2.set_xticks(range(1999, 2025, 2))
    a2.set_xlabel("Origination quarter", fontsize=9, color=TEXT2)
    fig.tight_layout(h_pad=2)
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
