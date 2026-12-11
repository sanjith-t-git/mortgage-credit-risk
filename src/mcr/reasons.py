"""Adverse-action style reason codes for each loan, from both models.

Scorecard ("points below maximum"): for each variable, reasons = best attainable points
minus the loan's points. The variables where the loan lost the most points are its top
reasons. This is the method most US lenders use for Reg B adverse action notices.

LightGBM (SHAP): exact tree SHAP contributions to the log-odds (LightGBM's native
pred_contrib). The variables pushing risk up the most are the top reasons.

Each (variable, direction) maps to a plain-English statement. Note on rate spread: it is a
lender pricing outcome, not an applicant characteristic, so it cannot appear on an adverse
action notice for an application. reasons_decision_model() shows the cost of dropping it
for a decision-time scorecard.

Run: python -m mcr.reasons
"""

from __future__ import annotations

import pickle
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from mcr.config import PROJECT_ROOT, load_config
from mcr.features import FEATURES, load_frame
from mcr.models import GBM, Scorecard, fit_scorecard, metrics

N_REASONS = 4

# reason text when the variable raises risk; "missing" text when the value was absent
REASON_TEXT = {
    "fico": ("Credit score too low", "No credit score available"),
    "orig_ltv": ("Loan amount too high relative to property value", "Property value not verified"),
    "orig_cltv": ("Total borrowing too high relative to property value", "Property value not verified"),
    "orig_dti": ("Debt-to-income ratio too high", "Income or debt not verified"),
    "log_upb": ("Loan amount in a higher-risk range", "Loan amount not available"),
    "rate_spread": ("Loan priced above market rate (lender risk pricing)", "Pricing not available"),
    "mi_pct": ("Mortgage insurance level associated with higher risk", "Mortgage insurance not reported"),
    "num_units": ("Number of units in property", "Number of units not reported"),
    "num_borrowers": ("Single borrower on the loan", "Number of borrowers not reported"),
    "occupancy": ("Property not owner-occupied", "Occupancy not reported"),
    "channel": ("Origination channel associated with higher risk", "Origination channel not reported"),
    "loan_purpose": ("Loan purpose associated with higher risk", "Loan purpose not reported"),
    "property_type": ("Property type associated with higher risk", "Property type not reported"),
    "first_time_homebuyer": ("First-time homebuyer", "Homebuyer status not reported"),
    "term_bucket": ("Longer loan term", "Loan term not reported"),
}


def reason_text(var: str, value) -> str:
    missing = value is None or (isinstance(value, float) and np.isnan(value)) or value == "missing"
    return REASON_TEXT[var][1 if missing else 0]


def scorecard_reasons(sc: Scorecard, X: pd.DataFrame, n: int = N_REASONS) -> pd.DataFrame:
    """Top-n variables by points lost versus the best attainable points."""
    pts = sc.points_by_variable(X)
    lost = sc.max_points().reindex(pts.columns).to_numpy() - pts.to_numpy()
    return _top(lost, list(pts.columns), X, n, "points_lost")


def gbm_contributions(gbm: GBM, X: pd.DataFrame) -> pd.DataFrame:
    c = gbm.booster.predict(gbm.frame(X), pred_contrib=True)
    return pd.DataFrame(c[:, :-1], columns=FEATURES, index=X.index)  # last column = bias


def gbm_reasons(gbm: GBM, X: pd.DataFrame, n: int = N_REASONS) -> pd.DataFrame:
    """Top-n variables by SHAP contribution toward default (log-odds)."""
    c = gbm_contributions(gbm, X)
    return _top(c.to_numpy(), FEATURES, X, n, "shap")


def _top(values: np.ndarray, cols: list[str], X: pd.DataFrame, n: int, label: str) -> pd.DataFrame:
    order = np.argsort(-values, axis=1)[:, :n]
    out = {"loan_id": X["loan_id"].to_numpy()}
    for k in range(n):
        if k >= order.shape[1]:  # model has fewer variables than reason slots
            out[f"reason_{k + 1}_var"], out[f"reason_{k + 1}_{label}"] = None, np.nan
            out[f"reason_{k + 1}"] = None
            continue
        idx = order[:, k]
        v = values[np.arange(len(X)), idx]
        var = np.array(cols)[idx]
        keep = v > 1e-9  # only variables that actually hurt the applicant
        out[f"reason_{k + 1}_var"] = np.where(keep, var, None)
        out[f"reason_{k + 1}_{label}"] = np.where(keep, v, np.nan)
        out[f"reason_{k + 1}"] = [
            reason_text(vv, X[vv].iloc[i]) if kp else None
            for i, (vv, kp) in enumerate(zip(var, keep))
        ]
    return pd.DataFrame(out, index=X.index)


def load_models():
    art = PROJECT_ROOT / "artifacts"
    with open(art / "scorecard.pkl", "rb") as f:
        sc = pickle.load(f)
    with open(art / "gbm_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    gbm = GBM(lgb.Booster(model_file=str(art / "gbm.txt")), meta["categories"])
    return sc, gbm


def main() -> int:
    cfg = load_config()
    rep = PROJECT_ROOT / "reports"
    df = load_frame(cfg["parquet_dir"] / "model" / "loans.parquet")
    sc, gbm = load_models()

    # Review population: 2023 originations, the riskiest 5% by scorecard. These are the
    # loans a lender would most likely decline or price up.
    pop = df[df.vintage == 2023].copy()
    pop["score"] = np.round(sc.score(pop)).astype(int)
    pop = pop[pop.score <= pop.score.quantile(0.05)]
    r_sc = scorecard_reasons(sc, pop)
    r_gb = gbm_reasons(gbm, pop)

    def freq(r, name):
        return (r["reason_1"].value_counts(normalize=True).rename(name) * 100).round(1)

    top = pd.concat([freq(r_sc, "scorecard_pct"), freq(r_gb, "lightgbm_pct")], axis=1).fillna(0)
    top.index.name = "top_reason"
    top.sort_values("scorecard_pct", ascending=False).to_csv(rep / "reason_codes_top_reason_2023_riskiest5pct.csv")

    same_top = (r_sc["reason_1_var"].to_numpy() == r_gb["reason_1_var"].to_numpy()).mean()
    overlap = np.mean([
        len({a for a in r_sc.loc[i, [f"reason_{k}_var" for k in range(1, 5)]] if a}
            & {b for b in r_gb.loc[i, [f"reason_{k}_var" for k in range(1, 5)]] if b}) / 4
        for i in pop.index
    ])
    print(f"riskiest 5% of 2023 loans: {len(pop):,}; same top reason in both models: {same_top:.0%}; "
          f"average top-4 overlap: {overlap:.0%}")
    print(top.sort_values("scorecard_pct", ascending=False).to_string())

    ex = pop[["loan_id", "score", "fico", "orig_ltv", "orig_dti", "rate_spread", "num_borrowers"]].head(8)
    ex = ex.merge(r_sc[["loan_id"] + [f"reason_{k}" for k in range(1, 5)]], on="loan_id")
    # no loan IDs in the published file: Freddie Mac's terms limit redistributing loan-level data
    ex.drop(columns="loan_id").round(2).to_csv(rep / "reason_code_examples.csv", index=False)

    # Decision-time scorecard without the lender's own pricing signal
    tr = df[df.split == "train"]
    sc_dec = fit_scorecard(tr, tr.default_24m.to_numpy(), [f for f in FEATURES if f != "rate_spread"])
    rows = []
    for s in ["validation", "test_crisis", "test_normal", "test_covid", "test_recent"]:
        g = df[df.split == s]
        rows.append({"split": s,
                     "auc_with_rate_spread": metrics(g.default_24m, sc.predict_pd(g))["auc"],
                     "auc_without_rate_spread": metrics(g.default_24m, sc_dec.predict_pd(g))["auc"]})
    cmp = pd.DataFrame(rows).round(4)
    cmp.to_csv(rep / "scorecard_without_rate_spread.csv", index=False)
    print(cmp.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
