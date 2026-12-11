"""Recalibrate PDs on the 2005 validation year and measure calibration in every period.

Two standard methods, both fit on 2005 only:
- Platt scaling: logistic regression of the outcome on the model's log-odds (2 parameters).
  Keeps the ranking, shifts and stretches the PD curve. Stable with few defaults.
- Isotonic regression: a free-form monotone step function. More flexible, but it can
  overfit a single year with ~500 defaults and produces ties (flat steps).

Platt is used downstream; isotonic is reported for comparison.

Run: python -m mcr.calibrate
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss  # noqa: E402

from mcr.config import PROJECT_ROOT, load_config  # noqa: E402
from mcr.train import SPLIT_ORDER  # noqa: E402

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class Platt:
    a: float  # intercept
    b: float  # slope on the model's log-odds

    @classmethod
    def fit(cls, p, y) -> "Platt":
        lr = LogisticRegression(C=1e6, max_iter=1000)  # effectively unpenalized
        lr.fit(_logit(np.asarray(p)).reshape(-1, 1), y)
        return cls(float(lr.intercept_[0]), float(lr.coef_[0, 0]))

    def __call__(self, p):
        return 1 / (1 + np.exp(-(self.a + self.b * _logit(np.asarray(p)))))


def calibration_stats(y, p, n_bins: int = 10) -> dict:
    """Expected/actual ratio, Brier, and the Hosmer-Lemeshow-style max decile gap."""
    y, p = np.asarray(y), np.asarray(p)
    q = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").mean()
    return {
        "actual": float(y.mean()),
        "expected": float(p.mean()),
        "expected_over_actual": float(p.mean() / y.mean()) if y.mean() > 0 else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "max_decile_gap_pp": float(100 * (g.p - g.y).abs().max()),
    }


def reliability(y, p, n_bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    return pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(pred=("p", "mean"), actual=("y", "mean"))


def main() -> int:
    cfg = load_config()
    path = cfg["parquet_dir"] / "model" / "predictions.parquet"
    rep = PROJECT_ROOT / "reports"
    df = pd.read_parquet(path)
    va = df[df.split == "validation"]

    rows, params = [], {}
    for m in ("scorecard", "gbm"):
        raw = f"pd_{m}"
        platt = Platt.fit(va[raw], va.default_24m)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)
        iso.fit(va[raw], va.default_24m)
        params[m] = platt
        df[f"pd_{m}_cal"] = platt(df[raw])
        df[f"pd_{m}_iso"] = iso.predict(df[raw])
        for s in SPLIT_ORDER:
            g = df[df.split == s]
            for kind, col in (("raw", raw), ("platt", f"pd_{m}_cal"), ("isotonic", f"pd_{m}_iso")):
                rows.append({"split": s, "model": m, "calibration": kind,
                             **calibration_stats(g.default_24m, g[col])})
        print(f"{m}: Platt a={platt.a:.3f} b={platt.b:.3f}")

    out = pd.DataFrame(rows)
    out.round(5).to_csv(rep / "calibration_by_split.csv", index=False)
    pd.Series({f"{m}_{k}": getattr(v, k) for m, v in params.items() for k in ("a", "b")}).to_csv(
        rep / "calibration_platt_params.csv", header=["value"]
    )
    df.drop(columns=[c for c in df.columns if c.endswith("_iso")]).to_parquet(path, index=False)

    piv = out.pivot_table(index=["split", "model"], columns="calibration", values="expected_over_actual")
    print("expected / actual default rate:")
    print(piv.loc[SPLIT_ORDER].round(2).to_string())

    _plot(df, rep / "calibration_reliability.png")
    return 0


SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"


def _plot(df, out_png) -> None:
    panels = [("test_normal", "Normal years (2009–2017)"), ("test_crisis", "Crisis (2006–2008)"),
              ("test_recent", "Recent (2021–2024)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), dpi=150, facecolor=SURFACE)
    for ax, (s, title) in zip(axes, panels):
        g = df[df.split == s]
        r_raw = reliability(g.default_24m.to_numpy(), g.pd_scorecard.to_numpy())
        r_cal = reliability(g.default_24m.to_numpy(), g.pd_scorecard_cal.to_numpy())
        lim = max(r_raw.actual.max(), r_cal.pred.max(), r_raw.pred.max()) * 100 * 1.1
        ax.set_facecolor(SURFACE)
        ax.plot([0, lim], [0, lim], color=GRAY, lw=1, ls="--", zorder=1, label="Perfect calibration")
        ax.plot(r_raw.pred * 100, r_raw.actual * 100, color=BLUE, lw=2, marker="o", ms=4,
                label="Scorecard, raw", zorder=3)
        ax.plot(r_cal.pred * 100, r_cal.actual * 100, color=ORANGE, lw=2, marker="o", ms=4,
                label="Scorecard, Platt on 2005", zorder=3)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Predicted default rate (decile average)", fontsize=8.5, color=TEXT2)
        ax.tick_params(labelsize=8, colors=TEXT2, length=0)
        dec = 1 if lim < 5 else 0
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _, d=dec: f"{v:.{d}f}%")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.grid(color=GRID, lw=0.8, zorder=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("Actual default rate", fontsize=8.5, color=TEXT2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Calibration by risk decile: points above the dashed line mean the model under-predicts",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.5)
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
