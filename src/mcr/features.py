"""Model features, all known at origination (no performance data, so no leakage).

Excluded on purpose:
- geography (state, MSA, ZIP3): strong proxies for race and ethnicity,
  which fair lending law (ECOA / Reg B, Fair Housing Act) forbids using, directly or
  through close proxies. Geography is used later only to *test* fairness.
- fields that only exist in later years (property valuation method, special eligibility
  program, HARP flag, VantageScore): the model is trained on 1999-2004 and would see
  them as constant.
- the raw interest rate: its level follows the market (about 7-8% in 2000, 3% in 2021),
  so a model trained on 1999-2004 would read every low-rate year as low risk. The spread
  to the same quarter's market rate keeps the risk signal without the era effect.
- seller and servicer names: business relationships, not borrower risk, and unstable.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

NUMERIC = [
    "fico", "orig_ltv", "orig_cltv", "orig_dti", "log_upb", "rate_spread",
    "mi_pct", "num_units", "num_borrowers",
]
CATEGORICAL = [
    "occupancy", "channel", "loan_purpose", "property_type", "first_time_homebuyer", "term_bucket",
]
FEATURES = NUMERIC + CATEGORICAL

# direction of risk as each feature rises, used for monotone constraints and bin trends
MONOTONE = {
    "fico": -1, "orig_ltv": 1, "orig_cltv": 1, "orig_dti": 1, "rate_spread": 1,
}

LABELS = {  # plain-English names, also used for reason codes
    "fico": "Credit score",
    "orig_ltv": "Loan-to-value ratio",
    "orig_cltv": "Combined loan-to-value ratio",
    "orig_dti": "Debt-to-income ratio",
    "log_upb": "Loan amount",
    "rate_spread": "Interest rate above market rate at origination",
    "mi_pct": "Mortgage insurance coverage",
    "num_units": "Number of units in property",
    "num_borrowers": "Number of borrowers",
    "occupancy": "Occupancy type",
    "channel": "Origination channel",
    "loan_purpose": "Loan purpose",
    "property_type": "Property type",
    "first_time_homebuyer": "First-time homebuyer",
    "term_bucket": "Loan term",
}

MODELED_OUTCOMES = ("default", "prepaid", "performing")


def load_frame(loans_path, include_unmodeled: bool = False) -> pd.DataFrame:
    """Loan table plus engineered features.

    rate_spread is the loan's rate minus the median rate of all loans originated in the
    same quarter with a similar term: the classic "spread at origination" (SATO). A
    borrower paying well above the going rate was priced as riskier by the lender, a
    signal not captured by FICO/LTV/DTI alone. Uses only same-quarter originations, so
    it is known at the time of origination.
    """
    where = "" if include_unmodeled else (
        "WHERE outcome IN (" + ", ".join(f"'{o}'" for o in MODELED_OUTCOMES) + ")"
    )
    df = duckdb.execute(
        f"""
        WITH l AS (
          SELECT *, CASE WHEN orig_term <= 180 THEN '<=15y' WHEN orig_term <= 240 THEN '16-20y'
                         ELSE '>20y' END AS term_bucket
          FROM read_parquet('{loans_path}')
        ),
        m AS (
          SELECT vintage, vintage_q, term_bucket, median(orig_rate) AS mkt_rate
          FROM l GROUP BY ALL
        )
        SELECT l.*, CAST(l.orig_rate - m.mkt_rate AS DOUBLE) AS rate_spread,
               ln(l.orig_upb) AS log_upb
        FROM l JOIN m USING (vintage, vintage_q, term_bucket)
        {where}
        ORDER BY l.loan_id  -- fixed row order: results must not depend on DuckDB's scan order
        """
    ).df()
    df["orig_rate"] = df["orig_rate"].astype(float)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").fillna("missing").astype(str)
    df["default_24m"] = df["default_24m"].astype(int)
    return df


def split_mask(df: pd.DataFrame, name: str) -> np.ndarray:
    return (df["split"] == name).to_numpy()
