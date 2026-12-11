"""Column layout of Freddie Mac's Single-Family Loan-Level Dataset.

Source: Freddie Mac file layout, July 2026 edition (file_layout_july_2026.xlsx).
The raw files are pipe-delimited with no header. Order matters.

Types are chosen so the Parquet copy is lossless:
- dates (YYYYMM) become DATE on the first of the month
- money with cents becomes DECIMAL(14,2), rates DECIMAL(8,3)
- codes with leading zeros or letters ('00', 'RA', '01') stay VARCHAR
- sentinel values such as 9999 (FICO not available) are kept as-is here;
  they are handled later, in feature building, not in the raw copy.
"""

# (name, duckdb type)
ORIG_COLUMNS: list[tuple[str, str]] = [
    ("fico", "SMALLINT"),
    ("first_payment_date", "DATE"),
    ("first_time_homebuyer", "VARCHAR"),
    ("maturity_date", "DATE"),
    ("msa", "INTEGER"),
    ("mi_pct", "SMALLINT"),
    ("num_units", "SMALLINT"),
    ("occupancy", "VARCHAR"),
    ("orig_cltv", "SMALLINT"),
    ("orig_dti", "SMALLINT"),
    ("orig_upb", "BIGINT"),
    ("orig_ltv", "SMALLINT"),
    ("orig_rate", "DECIMAL(8,3)"),
    ("channel", "VARCHAR"),
    ("prepay_penalty", "VARCHAR"),
    ("amort_type", "VARCHAR"),
    ("state", "VARCHAR"),
    ("property_type", "VARCHAR"),
    ("zip3", "VARCHAR"),
    ("loan_id", "VARCHAR"),
    ("loan_purpose", "VARCHAR"),
    ("orig_term", "SMALLINT"),
    ("num_borrowers", "SMALLINT"),
    ("seller_name", "VARCHAR"),
    ("super_conforming", "VARCHAR"),
    ("pre_harp_loan_id", "VARCHAR"),
    ("special_eligibility_program", "VARCHAR"),
    ("harp_indicator", "VARCHAR"),
    ("property_valuation_method", "SMALLINT"),
    ("interest_only", "VARCHAR"),
    ("vantage_score", "SMALLINT"),
]

PERF_COLUMNS: list[tuple[str, str]] = [
    ("loan_id", "VARCHAR"),
    ("period", "DATE"),
    ("current_upb", "DECIMAL(14,2)"),
    ("delinquency_status", "VARCHAR"),
    ("loan_age", "SMALLINT"),
    ("months_to_maturity", "SMALLINT"),
    ("defect_settlement_date", "DATE"),
    ("modification_flag", "VARCHAR"),
    ("zero_balance_code", "VARCHAR"),
    ("zero_balance_date", "DATE"),
    ("current_rate", "DECIMAL(8,3)"),
    ("non_interest_bearing_upb", "DECIMAL(14,2)"),
    ("ddlpi", "DATE"),
    ("mi_recoveries", "DECIMAL(14,2)"),
    ("net_sales_proceeds", "VARCHAR"),  # numeric, or 'C' (covered) / 'U' (unknown)
    ("non_mi_recoveries", "DECIMAL(14,2)"),
    ("total_expenses", "DECIMAL(14,2)"),
    ("legal_costs", "DECIMAL(14,2)"),
    ("maintenance_costs", "DECIMAL(14,2)"),
    ("taxes_insurance", "DECIMAL(14,2)"),
    ("misc_expenses", "DECIMAL(14,2)"),
    ("actual_loss", "DECIMAL(14,2)"),
    ("cum_modification_costs", "DECIMAL(14,2)"),
    ("rate_step_indicator", "VARCHAR"),
    ("payment_deferral", "VARCHAR"),
    ("eltv", "SMALLINT"),
    ("zero_balance_removal_upb", "DECIMAL(14,2)"),
    ("delinquent_accrued_interest", "DECIMAL(14,2)"),
    ("delinquency_due_to_disaster", "VARCHAR"),
    ("borrower_assistance_plan", "VARCHAR"),
    ("current_period_mod_costs", "DECIMAL(14,2)"),
    ("interest_bearing_upb", "DECIMAL(14,2)"),
    ("mi_cancellation", "VARCHAR"),
    ("servicer_name", "VARCHAR"),
    ("bankruptcy_cramdown_costs", "DECIMAL(14,2)"),
]

assert len(ORIG_COLUMNS) == 31
assert len(PERF_COLUMNS) == 35
