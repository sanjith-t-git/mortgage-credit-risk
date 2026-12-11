"""Chart: ranking power (AUC) and predicted vs actual default rate, by origination year."""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mcr.config import PROJECT_ROOT  # noqa: E402

SURFACE, TEXT, TEXT2, GRID, BAND = "#ffffff", "#191919", "#666666", "#e6e6e6", "#f5f5f5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BANDS = [(1999, 2004, "Train"), (2005, 2005, "Val."), (2006, 2008, "Crisis"),
         (2009, 2017, "Normal"), (2018, 2020, "COVID"), (2021, 2024, "Recent")]


def _frame(ax, ymin, ymax, fmt):
    for i, (a, b, label) in enumerate(BANDS):
        if i % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=BAND, zorder=0, lw=0)
        ax.text((a + b) / 2, ymax - (ymax - ymin) * 0.02, label, ha="center", va="top",
                fontsize=8, color=TEXT2)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(1998.5, 2024.5)
    ax.set_xticks(range(1999, 2025, 2))
    ax.tick_params(labelsize=8, colors=TEXT2, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> int:
    rep = PROJECT_ROOT / "reports"
    m = pd.read_csv(rep / "model_metrics_by_vintage.csv")
    m = m[m.vintage <= 2024]
    sc, gb = m[m.model == "scorecard"], m[m.model == "gbm"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, facecolor=SURFACE)
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)

    _frame(a1, 0.6, 0.95, lambda v, _: f"{v:.2f}")
    a1.plot(sc.vintage, sc.auc, color=BLUE, lw=2, marker="o", ms=4, label="Scorecard", zorder=3)
    a1.plot(gb.vintage, gb.auc, color=ORANGE, lw=2, marker="o", ms=4, label="LightGBM", zorder=3)
    a1.set_title("Ranking power (AUC) by origination year", loc="left", fontsize=10.5, color=TEXT, pad=22)
    a1.legend(loc="upper left", bbox_to_anchor=(0, 1.09), ncol=2, frameon=False, fontsize=8.5,
              labelcolor=TEXT, borderaxespad=0)

    ymax = max(m.default_rate.max(), m.mean_pd.max()) * 100 * 1.2
    _frame(a2, 0, ymax, lambda v, _: f"{v:.0f}%")
    a2.plot(sc.vintage, sc.default_rate * 100, color=AQUA, lw=2.4, marker="o", ms=4,
            label="Actual default rate", zorder=4)
    a2.plot(sc.vintage, sc.mean_pd * 100, color=BLUE, lw=2, label="Scorecard predicted", zorder=3)
    a2.plot(gb.vintage, gb.mean_pd * 100, color=ORANGE, lw=2, label="LightGBM predicted", zorder=3)
    a2.set_title("Predicted vs actual 24-month default rate (before recalibration)", loc="left",
                 fontsize=10.5, color=TEXT, pad=22)
    a2.legend(loc="upper left", bbox_to_anchor=(0, 1.09), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=TEXT, borderaxespad=0)

    fig.text(0.01, 0.01, "Both models trained on 1999-2004 originations only; 2005 used for early stopping. "
             "Every later year is out of time.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=3)
    fig.savefig(rep / "model_performance_by_vintage.png", facecolor=SURFACE)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
