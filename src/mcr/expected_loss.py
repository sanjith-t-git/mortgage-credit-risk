"""Expected loss = PD x LGD x EAD, with a CECL-style lifetime view and scenarios.

This is an illustration of the mechanics, not a production CECL model: real CECL uses
macroeconomic forecasts (house prices, unemployment) over a reasonable and supportable
period, then reverts to history. Here the scenarios are built from what the data itself
showed in the 2006-2008 crisis.

Pieces, all estimated on the 1999-2004 training vintages unless noted:
- PD (24 months): the scorecard PD after Platt recalibration on 2005.
- LGD: realized loss / balance at default, for loans that defaulted within 24 months,
  dollar-weighted and segmented by LTV band, mortgage insurance and whether the state
  forecloses through the courts (judicial states take longer, so costs are higher).
  Cures count as zero loss. Loss data: Freddie Mac's "actual loss" field.
- EAD: balance at default as a share of the original balance (credit conversion factor).
- Lifetime: CECL reserves lifetime losses. The ratio of lifetime loss to the loss from
  24-month defaults, measured on the 2009-2012 vintages (a full post-crisis cycle with
  losses essentially all realized), turns 24-month EL into lifetime EL. The 1999-2004
  vintages are not used for this: their "lifetime" includes the 2007-2010 crisis, which
  the scenarios already cover, so it would count the crisis twice.
- Scenarios: baseline (model as is), adverse and severe. Severe multiplies PD and LGD by
  the ratios observed in the crisis vintages (actual / predicted PD; crisis LGD / training
  LGD); adverse is the geometric midpoint. Probability weights 60 / 30 / 10.

Two outputs:
1. Backtest of 24-month EL by origination year (truly out of time: PD, LGD and EAD all
   come from 1999-2005).
2. A CECL-style lifetime reserve for the 2021-2024 book under the three scenarios.

Run: python -m mcr.expected_loss
"""

from __future__ import annotations

import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mcr.config import PROJECT_ROOT, load_config  # noqa: E402

CREDIT_EVENT = "('02','03','09','15')"
# States commonly classified as judicial-foreclosure states
JUDICIAL = {"CT", "DE", "FL", "HI", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "NJ", "NM", "NY",
            "ND", "OH", "OK", "PA", "SC", "VT", "WI"}
SCENARIO_WEIGHTS = {"baseline": 0.6, "adverse": 0.3, "severe": 0.1}
MIN_SEGMENT_DEFAULTS = 30
TRAIN_VINTAGES = range(1999, 2005)
CRISIS_VINTAGES = range(2006, 2009)
LIFETIME_VINTAGES = range(2009, 2013)  # post-crisis cycle used for the lifetime multiplier
CURRENT_BOOK = range(2021, 2025)


def loss_outcomes(con, perf_glob: str) -> pd.DataFrame:
    """Per loan: lifetime realized loss, lifetime default flag, still-active flag."""
    return con.execute(
        f"""
        SELECT loan_id,
          coalesce(sum(actual_loss) FILTER (WHERE zero_balance_code IN {CREDIT_EVENT}), 0)
            AS realized_loss,
          bool_or(zero_balance_code IN {CREDIT_EVENT}) AS credit_event_ever,
          bool_or(
            (delinquency_status = 'RA'
              OR (delinquency_status NOT IN ('RA','XX') AND TRY_CAST(delinquency_status AS INT) >= 3))
            AND NOT (coalesce(delinquency_due_to_disaster,'') = 'Y'
                     OR coalesce(borrower_assistance_plan,'') = 'F')
          ) OR bool_or(zero_balance_code IN {CREDIT_EVENT}) AS default_ever,
          bool_and(zero_balance_code IS NULL) AS still_active
        FROM read_parquet('{perf_glob}')
        GROUP BY loan_id
        """
    ).df()


def ltv_band(ltv: pd.Series) -> pd.Series:
    return pd.cut(ltv.fillna(80), [-np.inf, 80, 90, np.inf], labels=["<=80", "80-90", ">90"]).astype(str)


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ltv_band"] = ltv_band(df["orig_ltv"])
    df["has_mi"] = (df["mi_pct"].fillna(0) > 0).map({True: "MI", False: "no MI"})
    df["judicial"] = df["state"].isin(JUDICIAL).map({True: "judicial", False: "non-judicial"})
    return df


def fit_lgd(defaults: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, float]:
    """Dollar-weighted LGD by segment, with LTV-band fallback for thin segments."""
    keys = ["ltv_band", "has_mi", "judicial"]
    seg = defaults.groupby(keys).agg(defaults_n=("loss", "size"), loss=("loss", "sum"), ead=("ead", "sum"))
    seg["lgd"] = seg.loss / seg.ead
    band = defaults.groupby("ltv_band").apply(lambda g: g.loss.sum() / g.ead.sum(), include_groups=False)
    overall = defaults.loss.sum() / defaults.ead.sum()
    seg["lgd_used"] = np.where(seg.defaults_n >= MIN_SEGMENT_DEFAULTS, seg.lgd,
                               band.reindex(seg.index.get_level_values("ltv_band")).to_numpy())
    return seg.reset_index(), band, float(overall)


def apply_lgd(df: pd.DataFrame, seg: pd.DataFrame, band: pd.Series, overall: float) -> np.ndarray:
    m = df.merge(seg[["ltv_band", "has_mi", "judicial", "lgd_used"]],
                 on=["ltv_band", "has_mi", "judicial"], how="left")
    out = m["lgd_used"].fillna(m["ltv_band"].map(band)).fillna(overall)
    return out.clip(0, 1).to_numpy()


def main() -> int:
    cfg = load_config()
    pq = cfg["parquet_dir"]
    rep = PROJECT_ROOT / "reports"
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['duckdb_memory_limit']}'")
    con.execute(f"SET threads={cfg['duckdb_threads']}")

    pred = pd.read_parquet(pq / "model" / "predictions.parquet")
    lo = loss_outcomes(con, f"{pq}/perf/*.parquet")
    df = add_segments(pred.merge(lo, on="loan_id", how="left"))
    df["realized_loss"] = df["realized_loss"].astype(float).fillna(0.0)
    df["orig_upb"] = df["orig_upb"].astype(float)
    df["ead_upb"] = df["ead_upb"].astype(float)

    # ---- LGD and EAD from training-vintage 24-month defaults
    tr_def = df[df.vintage.isin(TRAIN_VINTAGES) & (df.default_24m == 1)].copy()
    tr_def["loss"], tr_def["ead"] = tr_def.realized_loss, tr_def.ead_upb.fillna(tr_def.orig_upb)
    seg, band, lgd_overall = fit_lgd(tr_def)
    ccf = float(tr_def.ead.sum() / tr_def.orig_upb.sum())
    seg.round(4).to_csv(rep / "lgd_segments.csv", index=False)

    cr_def = df[df.vintage.isin(CRISIS_VINTAGES) & (df.default_24m == 1)]
    lgd_crisis = float(cr_def.realized_loss.sum() / cr_def.ead_upb.fillna(cr_def.orig_upb).sum())

    # ---- lifetime multiplier from a full post-crisis cycle
    lv = df[df.vintage.isin(LIFETIME_VINTAGES)]
    lifetime_mult = float(lv.realized_loss.sum() / lv.loc[lv.default_24m == 1, "realized_loss"].sum())
    lifetime_active_pct = float(100 * lv.still_active.mean())

    # ---- scenario multipliers from the crisis
    cr = df[df.vintage.isin(CRISIS_VINTAGES)]
    pd_mult_severe = float(cr.default_24m.mean() / cr.pd_scorecard_cal.mean())
    lgd_mult_severe = lgd_crisis / lgd_overall
    scen = {
        "baseline": (1.0, 1.0),
        "adverse": (np.sqrt(pd_mult_severe), np.sqrt(lgd_mult_severe)),
        "severe": (pd_mult_severe, lgd_mult_severe),
    }

    df["lgd"] = apply_lgd(df, seg, band, lgd_overall)
    df["ead"] = ccf * df.orig_upb
    for name, (kp, kl) in scen.items():
        df[f"el_24m_{name}"] = np.clip(df.pd_scorecard_cal * kp, 0, 1) * np.clip(df.lgd * kl, 0, 1) * df.ead
        df[f"el_life_{name}"] = df[f"el_24m_{name}"] * lifetime_mult
    df["el_life_weighted"] = sum(w * df[f"el_life_{n}"] for n, w in SCENARIO_WEIGHTS.items())

    # ---- backtest by vintage
    g = df[df.vintage <= 2024].groupby("vintage")
    upb = g.orig_upb.sum()
    bt = pd.DataFrame({
        "loans": g.size(),
        "orig_upb_musd": upb / 1e6,
        "pd_24m_pred_pct": 100 * g.pd_scorecard_cal.mean(),
        "pd_24m_actual_pct": 100 * g.default_24m.mean(),
        "el_24m_baseline_bps": 1e4 * g.el_24m_baseline.sum() / upb,
        "el_24m_severe_bps": 1e4 * g.el_24m_severe.sum() / upb,
        "loss_24m_actual_bps": 1e4 * g.apply(
            lambda x: x.loc[x.default_24m == 1, "realized_loss"].sum(), include_groups=False) / upb,
        "unresolved_24m_defaults_pct": 100 * g.apply(
            lambda x: x.loc[x.default_24m == 1, "still_active"].mean(), include_groups=False),
        "loss_lifetime_actual_bps": 1e4 * g.realized_loss.sum() / upb,
        "still_active_pct": 100 * g.still_active.mean(),
    })
    bt.round(2).to_csv(rep / "expected_loss_by_vintage.csv")

    # ---- CECL-style lifetime reserve for the current book
    book = df[df.vintage.isin(CURRENT_BOOK)]
    res = pd.DataFrame({
        n: {"weight": SCENARIO_WEIGHTS.get(n, 1.0),
            "pd_24m_pct": 100 * np.clip(book.pd_scorecard_cal * scen[n][0], 0, 1).mean() if n in scen else np.nan,
            "lgd_pct": 100 * (book[f"el_24m_{n}"].sum() / (np.clip(book.pd_scorecard_cal * scen[n][0], 0, 1)
                                                          * book.ead).sum()) if n in scen else np.nan,
            "lifetime_reserve_musd": book[f"el_life_{n}"].sum() / 1e6,
            "reserve_bps_of_balance": 1e4 * book[f"el_life_{n}"].sum() / book.orig_upb.sum()}
        for n in ["baseline", "adverse", "severe", "weighted"]
    }).T
    res.round(3).to_csv(rep / "cecl_reserve_current_book.csv", index_label="scenario")

    summary = pd.Series({
        "lgd_training_defaults": lgd_overall,
        "lgd_crisis_defaults": lgd_crisis,
        "ccf_ead_over_orig_upb": ccf,
        "lifetime_over_24m_loss_multiplier": lifetime_mult,
        "lifetime_vintages_still_active_pct": lifetime_active_pct,
        "severe_pd_multiplier": pd_mult_severe,
        "severe_lgd_multiplier": lgd_mult_severe,
        "adverse_pd_multiplier": scen["adverse"][0],
        "adverse_lgd_multiplier": scen["adverse"][1],
    })
    summary.round(4).to_csv(rep / "expected_loss_parameters.csv", header=["value"])
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print(bt.round(1).to_string())
    print(f"CECL reserve, {CURRENT_BOOK.start}-{CURRENT_BOOK.stop - 1} book "
          f"(${book.orig_upb.sum() / 1e9:.1f}B original balance):")
    print(res.round(2).to_string())
    _plot(bt, rep / "expected_loss_backtest.png")
    return 0


SURFACE, TEXT, TEXT2, GRID, BAND = "#ffffff", "#191919", "#666666", "#e6e6e6", "#f5f5f5"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def _plot(bt: pd.DataFrame, out_png) -> None:
    b = bt[bt.index <= 2019]  # later years: many 24-month defaults not yet resolved
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for a, c in ((1999, 2004), (2006, 2008)):
        ax.axvspan(a - 0.5, c + 0.5, color=BAND, zorder=0, lw=0)
    x = b.index
    ax.plot(x, b.loss_24m_actual_bps, color=AQUA, lw=2.4, marker="o", ms=4, zorder=4,
            label="Actual loss from loans that defaulted within 24 months")
    ax.plot(x, b.el_24m_baseline_bps, color=BLUE, lw=2, zorder=3, label="Expected loss: baseline model")
    ax.plot(x, b.el_24m_severe_bps, color=ORANGE, lw=2, ls="--", zorder=3,
            label="Expected loss: severe scenario (crisis multipliers)")
    top = max(b.loss_24m_actual_bps.max(), b.el_24m_severe_bps.max()) * 1.15
    for a, c, lbl in ((1999, 2004, "Train"), (2006, 2008, "Crisis")):
        ax.text((a + c) / 2, top * 0.97, lbl, ha="center", va="top", fontsize=8.5, color=TEXT2)
    ax.set_ylim(0, top)
    ax.set_xlim(1998.5, 2019.5)
    ax.set_xticks(range(1999, 2020, 2))
    ax.tick_params(labelsize=8.5, colors=TEXT2, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 100:.1f}%"))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Origination year", fontsize=9, color=TEXT2)
    ax.set_title("Credit losses from 24-month defaults as a share of original balance: expected vs actual",
                 loc="left", fontsize=11, color=TEXT, pad=26)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.075), ncol=3, frameon=False, fontsize=8,
              labelcolor=TEXT, borderaxespad=0)
    fig.text(0.01, 0.01, "Baseline PD, LGD and EAD are estimated on 1999-2005 only. The severe multipliers are "
             "measured on the pooled 2006-2008 crisis, so they match its average by construction. "
             "2016-2019: 15-37% of defaults not yet resolved.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
