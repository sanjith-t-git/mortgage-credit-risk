"""Fair lending checks for the scorecard on recent originations (2021-2024).

Freddie Mac data has no race, ethnicity, sex or marital status, so the checks use proxies:

1. Marital-status proxy: single-borrower vs multi-borrower loans. ECOA protects marital
   status, and "number of borrowers" is a model input, so this is a direct test.
2. Geographic proxy (needs data/external/hmda_2023_msa_mix.csv from mcr.hmda): metro areas
   grouped by the share of mortgage applicants who are Black or Hispanic. Compares
   approval rates (adverse impact ratio) and calibration across groups.
3. Less discriminatory alternative: refit the scorecard without number of borrowers and
   measure what it costs in accuracy and what it changes in approval-rate gaps. Regulators
   expect lenders to search for such alternatives when a disparity appears.

Decision rule for the test: decline the riskiest 10% of 2021-2024 loans by score (lenders
use a cut-off score; this one is illustrative). Adverse impact ratio (AIR) = approval rate
of the protected / proxy group / approval rate of the reference group. Below 0.80 (the
"four-fifths rule") is the usual flag for review; above 0.90 is usually considered small.

Limits, stated plainly: every loan here was approved and bought by Freddie Mac, so this
tests the model on approved loans, not on applicants (selection bias). Metro-level shares
are a coarse proxy for individual race (ecological fallacy). This is not BISG, which needs
surnames and addresses. Results show whether the model *could* create disparities, not
whether any lender discriminated.

Run: python -m mcr.fairlending
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from mcr.config import PROJECT_ROOT, load_config
from mcr.features import FEATURES, load_frame
from mcr.models import fit_scorecard, metrics
from mcr.reasons import load_models

DECLINE_SHARE = 0.10
PERIOD = range(2021, 2025)
AIR_FLAG, AIR_SMALL = 0.80, 0.90


def approval_table(df: pd.DataFrame, group: str, score_col: str, cutoff: float, reference,
                   pd_col: str = "pd_cal") -> pd.DataFrame:
    """Approval rate, AIR vs the reference group, and calibration/accuracy by group."""
    d = df.assign(approved=(df[score_col] > cutoff).astype(int))
    g = d.groupby(group, observed=True)
    out = pd.DataFrame({
        "loans": g.size(),
        "mean_score": g[score_col].mean(),
        "approval_rate": g.approved.mean(),
        "actual_default_rate": g.default_24m.mean(),
        "predicted_default_rate": g[pd_col].mean(),
    })
    out["air_vs_reference"] = out.approval_rate / out.loc[reference, "approval_rate"]
    out["expected_over_actual"] = out.predicted_default_rate / out.actual_default_rate
    out["auc_within_group"] = [metrics(x.default_24m, x[pd_col])["auc"] for _, x in g]
    return out


def main() -> int:
    cfg = load_config()
    rep = PROJECT_ROOT / "reports"
    df = load_frame(cfg["parquet_dir"] / "model" / "loans.parquet")
    sc, _ = load_models()
    pred = pd.read_parquet(cfg["parquet_dir"] / "model" / "predictions.parquet",
                           columns=["loan_id", "pd_scorecard_cal"])
    df = df.merge(pred, on="loan_id").rename(columns={"pd_scorecard_cal": "pd_cal"})
    df["score"] = sc.score(df)

    # less discriminatory alternative: same scorecard method, without number of borrowers
    tr = df[df.split == "train"]
    sc_lda = fit_scorecard(tr, tr.default_24m.to_numpy(), [f for f in FEATURES if f != "num_borrowers"])
    df["score_lda"] = sc_lda.score(df)
    df["pd_lda"] = sc_lda.predict_pd(df)  # not recalibrated: compare its AIR and AUC, not its level

    rec = df[df.vintage.isin(PERIOD)].copy()
    cut = rec.score.quantile(DECLINE_SHARE)
    cut_lda = rec.score_lda.quantile(DECLINE_SHARE)
    rec["borrowers"] = np.where(rec.num_borrowers >= 2, "2+ borrowers", "1 borrower")

    results = {}
    results["borrowers"] = approval_table(rec, "borrowers", "score", cut, "2+ borrowers")
    results["borrowers_lda"] = approval_table(rec, "borrowers", "score_lda", cut_lda, "2+ borrowers", "pd_lda")

    mix_path = PROJECT_ROOT / "data" / "external" / "hmda_2023_msa_mix.csv"
    if mix_path.exists():
        mix = pd.read_csv(mix_path)
        mix = mix[mix.applications >= 500]  # stable shares only
        rec = rec.merge(mix[["msa", "black_or_hispanic_share"]], on="msa", how="left")
        in_msa = rec.black_or_hispanic_share.notna()
        q = rec.loc[in_msa, "black_or_hispanic_share"].quantile([1 / 3, 2 / 3]).to_numpy()
        labels = ["Low (bottom third of metros)", "Middle third", "High (top third)"]
        rec["area_group"] = np.select(
            [~in_msa, rec.black_or_hispanic_share <= q[0], rec.black_or_hispanic_share <= q[1]],
            ["Outside metro areas / no HMDA match", labels[0], labels[1]], labels[2])
        results["area"] = approval_table(rec, "area_group", "score", cut, labels[0])
        results["area_lda"] = approval_table(rec, "area_group", "score_lda", cut_lda, labels[0], "pd_lda")
        print(f"metro tertile cut-offs (Black or Hispanic share of applicants): {q.round(3)}")
    else:
        print(f"no {mix_path.name}: run `python -m mcr.hmda` first for the geographic check")

    auc = {
        "with_num_borrowers": metrics(rec.default_24m, sc.predict_pd(rec))["auc"],
        "without_num_borrowers": metrics(rec.default_24m, sc_lda.predict_pd(rec))["auc"],
    }
    pd.Series(auc).round(4).to_csv(rep / "fairlending_lda_auc.csv", header=["auc_2021_2024"])
    for name, t in results.items():
        t.round(4).to_csv(rep / f"fairlending_{name}.csv")
        print(f"\n== {name}")
        print(t.round(3).to_string())
    print(f"\nAUC 2021-2024: {auc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
