"""Build the loan-level modeling table: one row per loan, origination fields + default target.

Default definition (DEFAULT_WINDOW = 24 months from the first payment date):
  A loan defaults if, in any monthly record whose period is within the window, either
  - it is 90+ days delinquent (status 03 or higher) or REO-acquired (status RA),
    and that month is NOT flagged as disaster-related delinquency or forbearance; or
  - it terminates through a credit event: zero balance code 02 (third-party sale),
    03 (short sale / charge-off), 09 (REO disposition) or 15 (non-performing note sale).

  default_24m_incl_relief is the same, but also counts 90+ months under disaster
  delinquency or forbearance (COVID). It is kept for comparison, not as the target.

Loans are dropped from modeling (outcome column says why) when:
  - censored: the 24-month window extends past the last month of data. This applies
    to every such loan, defaulted or not, so the recent cohorts are not biased toward
    early defaults, or
  - repurchased: zero balance code 96 (repurchased by the seller) inside the window
    without a prior default; the outcome is unknown.
Loans that prepay inside the window without defaulting are kept as non-defaults.

Origination sentinels (9999, 999, 99, 9 meaning "not available") become NULL here.
"""

from __future__ import annotations

import argparse
import sys
import time

import duckdb

from mcr.config import load_config

DEFAULT_WINDOW = 24
CREDIT_EVENT_CODES = ("02", "03", "09", "15")

# origination fields: (raw name, sentinel condition that means "not available")
SENTINELS = {
    "fico": "fico = 9999 OR fico < 300 OR fico > 850",
    "orig_cltv": "orig_cltv = 999",
    "orig_ltv": "orig_ltv = 999",
    "orig_dti": "orig_dti = 999",
    "mi_pct": "mi_pct = 999",
    "num_units": "num_units = 99",
    "num_borrowers": "num_borrowers = 99",
    "property_valuation_method": "property_valuation_method = 9",
    "vantage_score": "vantage_score = 9999",
}
CODE_SENTINELS = {  # text codes where '9' / '99' means not available
    "first_time_homebuyer": "'9'",
    "occupancy": "'9'",
    "channel": "'9'",
    "property_type": "'99'",
    "loan_purpose": "'9'",
}


def _orig_select() -> str:
    cols = []
    for name, cond in SENTINELS.items():
        cols.append(f"CASE WHEN {cond} THEN NULL ELSE {name} END AS {name}")
    for name, code in CODE_SENTINELS.items():
        cols.append(f"NULLIF({name}, {code}) AS {name}")
    passthrough = [
        "loan_id", "first_payment_date", "maturity_date", "msa", "orig_upb", "orig_rate",
        "prepay_penalty", "amort_type", "state", "zip3", "orig_term", "seller_name",
        "super_conforming", "pre_harp_loan_id", "special_eligibility_program",
        "harp_indicator", "interest_only",
    ]
    return ",\n  ".join(passthrough + cols)


def build_sql(orig_glob: str, perf_glob: str, window: int = DEFAULT_WINDOW) -> str:
    """SQL returning one row per loan with the target columns."""
    codes = ", ".join(f"'{c}'" for c in CREDIT_EVENT_CODES)
    return f"""
WITH orig AS (
  SELECT
    2000 + CAST(substr(loan_id, 2, 2) AS INTEGER)
      - CASE WHEN substr(loan_id, 2, 2) = '99' THEN 100 ELSE 0 END AS vintage,
    CAST(substr(loan_id, 5, 1) AS INTEGER) AS vintage_q,
  {_orig_select()}
  FROM read_parquet('{orig_glob}')
),
data_end AS (SELECT max(period) AS last_period FROM read_parquet('{perf_glob}')),
perf AS (
  SELECT
    p.loan_id, p.period, p.current_upb, p.zero_balance_code, p.zero_balance_removal_upb,
    datediff('month', o.first_payment_date, p.period) AS mob,
    (p.delinquency_status = 'RA'
      OR (p.delinquency_status NOT IN ('RA', 'XX') AND TRY_CAST(p.delinquency_status AS INTEGER) >= 3)
    ) AS dq90,
    (coalesce(p.delinquency_due_to_disaster, '') = 'Y'
      OR coalesce(p.borrower_assistance_plan, '') = 'F') AS relief
  FROM read_parquet('{perf_glob}') p
  JOIN orig o USING (loan_id)
),
win AS (SELECT * FROM perf WHERE mob >= 0 AND mob < {window}),
agg AS (
  SELECT
    loan_id,
    min(mob) FILTER (WHERE dq90 AND NOT relief) AS first_dq90_mob,
    min(mob) FILTER (WHERE dq90) AS first_dq90_any_mob,
    min(mob) FILTER (WHERE zero_balance_code IN ({codes})) AS credit_event_mob,
    min(mob) FILTER (WHERE zero_balance_code = '01') AS prepay_mob,
    min(mob) FILTER (WHERE zero_balance_code = '96') AS repurchase_mob,
    min(mob) FILTER (WHERE zero_balance_code IS NOT NULL) AS terminated_mob,
    max(mob) AS last_obs_mob,
    count(*) AS months_observed
  FROM win GROUP BY loan_id
),
tgt AS (
  SELECT
    a.*,
    least(first_dq90_mob, credit_event_mob) AS default_mob,
    least(first_dq90_any_mob, credit_event_mob) AS default_any_mob
  FROM agg a
),
ead AS (  -- balance at the first default month (removal UPB if it terminated that month)
  SELECT w.loan_id,
         max(CASE WHEN w.current_upb > 0 THEN w.current_upb ELSE w.zero_balance_removal_upb END) AS ead_upb
  FROM win w JOIN tgt t ON w.loan_id = t.loan_id AND w.mob = t.default_mob
  GROUP BY w.loan_id
)
SELECT
  o.*,
  t.months_observed, t.last_obs_mob, t.default_mob, t.prepay_mob,
  CAST(t.default_mob IS NOT NULL AS TINYINT) AS default_24m,
  CAST(t.default_any_mob IS NOT NULL AS TINYINT) AS default_24m_incl_relief,
  CAST(t.default_mob IS NULL AND t.default_any_mob IS NOT NULL AS TINYINT) AS relief_only_dq,
  e.ead_upb,
  CASE
    WHEN t.loan_id IS NULL THEN 'no_performance'
    -- the whole window must be observable, whatever happened in it; dropping only the
    -- still-active loans would keep early defaults and bias recent default rates upward
    WHEN date_add(o.first_payment_date, INTERVAL ({window} - 1) MONTH) > d.last_period
      THEN 'censored'
    WHEN t.default_mob IS NOT NULL THEN 'default'
    WHEN t.repurchase_mob IS NOT NULL THEN 'repurchased'
    WHEN t.prepay_mob IS NOT NULL THEN 'prepaid'
    ELSE 'performing'
  END AS outcome
FROM orig o
CROSS JOIN data_end d
LEFT JOIN tgt t USING (loan_id)
LEFT JOIN ead e USING (loan_id)
"""


# Out-of-time design: fit on early vintages, tune/calibrate on the next, test on later ones.
SPLITS = {
    "train": range(1999, 2005),        # 1999-2004
    "validation": range(2005, 2006),   # 2005
    "test_crisis": range(2006, 2009),  # 2006-2008 vintages: defaults in 2007-2009
    "test_normal": range(2009, 2018),  # 2009-2017
    "test_covid": range(2018, 2021),   # 2018-2020 vintages: windows cover 2020-2021
    "test_recent": range(2021, 2025),  # 2021-2024 (2024 partly censored)
}


def split_case_sql() -> str:
    parts = [
        f"WHEN vintage BETWEEN {r.start} AND {r.stop - 1} THEN '{name}'" for name, r in SPLITS.items()
    ]
    return "CASE " + " ".join(parts) + " ELSE 'holdout_immature' END"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build loan-level table with the default target")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    pq = cfg["parquet_dir"]
    out = pq / "model" / "loans.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['duckdb_memory_limit']}'")
    con.execute(f"SET threads={cfg['duckdb_threads']}")
    con.execute("SET preserve_insertion_order=false")
    t0 = time.time()
    sql = build_sql(f"{pq}/orig/*.parquet", f"{pq}/perf/*.parquet")
    con.execute(
        f"COPY (SELECT *, {split_case_sql()} AS split FROM ({sql})) "
        f"TO '{out}' (FORMAT parquet, COMPRESSION zstd)"
    )
    print(f"wrote {out} in {time.time() - t0:.0f}s")
    print(
        con.execute(
            f"""SELECT split, count(*) loans,
                count(*) FILTER (WHERE outcome IN ('default','prepaid','performing')) modeled,
                round(100*avg(default_24m) FILTER (WHERE outcome IN ('default','prepaid','performing')), 2) default_pct
            FROM '{out}' GROUP BY 1 ORDER BY min(vintage)"""
        ).df().to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
