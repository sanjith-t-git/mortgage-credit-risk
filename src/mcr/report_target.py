"""Default rates by origination year: table (CSV) and chart (PNG) for the README."""

from __future__ import annotations

import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mcr.config import PROJECT_ROOT, load_config  # noqa: E402

MODELED = "outcome IN ('default', 'prepaid', 'performing')"

# reference palette (light mode)
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES1, SERIES2 = "#257de0", "#f47230"
BAND = "#f5f5f5"


def vintage_table(loans_path) -> "pd.DataFrame":  # noqa: F821
    return duckdb.execute(
        f"""
        SELECT vintage, any_value(split) AS split,
          count(*) FILTER (WHERE {MODELED}) AS modeled_loans,
          count(*) FILTER (WHERE {MODELED} AND default_24m = 1) AS defaults,
          round(100 * avg(default_24m) FILTER (WHERE {MODELED}), 2) AS default_pct,
          round(100 * avg(default_24m_incl_relief) FILTER (WHERE {MODELED}), 2) AS default_incl_relief_pct,
          round(100 * avg((outcome = 'prepaid')::INT) FILTER (WHERE {MODELED}), 1) AS prepaid_in_window_pct,
          count(*) FILTER (WHERE outcome = 'censored') AS censored,
          count(*) FILTER (WHERE outcome = 'repurchased') AS repurchased,
          count(*) FILTER (WHERE outcome = 'no_performance') AS no_performance,
          round(avg(fico), 0) AS avg_fico, round(avg(orig_ltv), 1) AS avg_ltv,
          round(avg(orig_dti), 1) AS avg_dti,
          round(100 * avg((orig_dti IS NULL)::INT), 1) AS dti_missing_pct
        FROM read_parquet('{loans_path}')
        GROUP BY vintage ORDER BY vintage
        """
    ).df()


def plot(t, out_png) -> None:
    t = t[t["modeled_loans"] > 0]
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    bands = [
        (1999, 2004, "Train"), (2005, 2005, "Valid."), (2006, 2008, "Test: crisis"),
        (2009, 2017, "Test: normal"), (2018, 2020, "Test: COVID"), (2021, 2024, "Test: recent"),
    ]
    ymax = t["default_incl_relief_pct"].max() * 1.18
    for i, (a, b, label) in enumerate(bands):
        if i % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=BAND, zorder=0, lw=0)
        ax.text((a + b) / 2, ymax * 0.97, label, ha="center", va="top", fontsize=8.5, color=TEXT2)

    x = t["vintage"]
    base = t["default_pct"]
    extra = (t["default_incl_relief_pct"] - t["default_pct"]).clip(lower=0)
    ax.bar(x, base, width=0.72, color=SERIES1, zorder=2, label="Default (target): 90+ days late or credit-event ending")
    ax.bar(
        x, extra, bottom=base + 0.02 * (extra > 0), width=0.72, color=SERIES2, zorder=2,
        label="Extra 90+ delinquency only while in forbearance or disaster relief (not counted)",
    )

    for v, lbl in ((2007, None), (2019, None)):
        row = t[t["vintage"] == v].iloc[0]
        top = row["default_incl_relief_pct"]
        ax.text(v, top + ymax * 0.015, f"{top:.1f}%" if v == 2019 else f"{row['default_pct']:.1f}%",
                ha="center", va="bottom", fontsize=8.5, color=TEXT)

    ax.set_ylim(0, ymax)
    ax.set_xlim(x.min() - 0.6, x.max() + 0.6)
    ax.set_xticks(range(int(x.min()), int(x.max()) + 1, 1))
    ax.set_xticklabels([str(v) if v % 2 == 1 else "" for v in range(int(x.min()), int(x.max()) + 1)],
                       fontsize=8.5, color=TEXT2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.tick_params(axis="y", labelsize=8.5, colors=TEXT2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Origination year", fontsize=9, color=TEXT2)
    ax.set_title(
        "Share of loans that defaulted within 24 months of first payment, by origination year",
        loc="left", fontsize=11, color=TEXT, pad=26,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.075), ncol=2, frameon=False, fontsize=8.3,
              labelcolor=TEXT, handlelength=1.2, borderaxespad=0)
    fig.text(0.01, 0.01, "Freddie Mac Single-Family Loan-Level Dataset, sample files (50,000 loans per year). "
             "2024: first-half originations only (full 24-month window needed).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    loans = cfg["parquet_dir"] / "model" / "loans.parquet"
    out = PROJECT_ROOT / "reports"
    out.mkdir(exist_ok=True)
    t = vintage_table(loans)
    t.to_csv(out / "default_rate_by_vintage.csv", index=False)
    plot(t, out / "default_rate_by_vintage.png")
    print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
