"""Target definition on hand-made loans, one scenario per loan."""

import datetime as dt

import duckdb
import pandas as pd
import pytest

from mcr.schema import ORIG_COLUMNS, PERF_COLUMNS
from mcr.target import build_sql

LAST = dt.date(2026, 6, 1)


def month(d: dt.date, k: int) -> dt.date:
    y, m = divmod(d.month - 1 + k, 12)
    return dt.date(d.year + y, m + 1, 1)


def orig_row(loan_id: str, fpd: dt.date, **kw) -> dict:
    row = {n: None for n, _ in ORIG_COLUMNS}
    row.update(loan_id=loan_id, first_payment_date=fpd, fico=720, orig_ltv=80, orig_dti=35,
               orig_upb=200000, occupancy="P")
    row.update(kw)
    return row


def perf_rows(loan_id, fpd, statuses, zbc=None, relief_months=(), upb=200000.0):
    """statuses: list of delinquency codes, one per month from first payment.
    zbc: (month_index, code) to terminate the loan in that month."""
    rows = []
    for i, s in enumerate(statuses):
        r = {n: None for n, _ in PERF_COLUMNS}
        r.update(loan_id=loan_id, period=month(fpd, i), delinquency_status=s, current_upb=upb)
        if i in relief_months:
            r["borrower_assistance_plan"] = "F"
        if zbc and zbc[0] == i:
            r.update(zero_balance_code=zbc[1], current_upb=0.0, zero_balance_removal_upb=upb)
        rows.append(r)
        if zbc and zbc[0] == i:
            break
    return rows


@pytest.fixture
def loans(tmp_path):
    f = dt.date(2010, 2, 1)
    late = dt.date(2025, 9, 1)  # window runs past the data end
    orig, perf = [], []

    def add(lid, fpd, statuses, **kw):
        orig.append(orig_row(lid, fpd, **kw.pop("orig", {})))
        perf.extend(perf_rows(lid, fpd, statuses, **kw))

    add("F10Q10000001", f, ["00"] * 30)                                       # clean
    add("F10Q10000002", f, ["00"] * 5 + ["01", "02", "03"] + ["00"] * 22)   # hits 90+ at month 7
    add("F10Q10000003", f, ["00"] * 24 + ["01", "02", "03", "04"])          # 90+ only after window
    add("F10Q10000004", f, ["00"] * 10, zbc=(9, "01"))                      # prepaid month 9
    add("F10Q10000005", f, ["00"] * 12, zbc=(11, "03"))                     # short sale, no 90+ status
    add("F10Q10000006", f, ["00", "01", "02", "03", "04", "00"] + ["00"] * 24,
        relief_months=(3, 4))                                               # 90+ only under forbearance
    add("F10Q10000007", f, ["00"] * 6, zbc=(5, "96"))                       # repurchased
    add("F25Q30000008", late, ["00"] * 10, orig={"fico": 9999, "orig_dti": 999})  # censored + sentinels
    add("F10Q10000009", f, ["00", "XX", "RA"] + ["RA"] * 27)                # REO-acquired
    add("F25Q30000010", late, ["00", "01", "02", "03"] + ["04"] * 6)         # early default, window open

    o, p = tmp_path / "orig.parquet", tmp_path / "perf.parquet"
    con = duckdb.connect()
    for rows, cols, path in ((orig, ORIG_COLUMNS, o), (perf, PERF_COLUMNS, p)):
        df = pd.DataFrame(rows)  # noqa: F841 (used by DuckDB below)
        casts = ", ".join(f'CAST("{n}" AS {t}) AS "{n}"' for n, t in cols)
        con.execute(f"COPY (SELECT {casts} FROM df) TO '{path}' (FORMAT parquet)")
    res = con.execute(build_sql(str(o), str(p))).df().set_index("loan_id")
    return res


def test_outcomes(loans):
    got = loans["outcome"].to_dict()
    assert got == {
        "F10Q10000001": "performing",
        "F10Q10000002": "default",
        "F10Q10000003": "performing",
        "F10Q10000004": "prepaid",
        "F10Q10000005": "default",
        "F10Q10000006": "performing",
        "F10Q10000007": "repurchased",
        "F25Q30000008": "censored",
        "F10Q10000009": "default",
        "F25Q30000010": "censored",  # excluded even though it defaulted: no survivorship bias
    }


def test_default_month_and_relief(loans):
    assert loans.loc["F10Q10000002", "default_mob"] == 7
    assert loans.loc["F10Q10000005", "default_mob"] == 11
    assert loans.loc["F10Q10000009", "default_mob"] == 2
    r = loans.loc["F10Q10000006"]
    assert r["default_24m"] == 0 and r["default_24m_incl_relief"] == 1 and r["relief_only_dq"] == 1


def test_ead_and_vintage_and_sentinels(loans):
    assert loans.loc["F10Q10000002", "ead_upb"] == 200000
    assert loans.loc["F10Q10000005", "ead_upb"] == 200000  # removal UPB on termination month
    assert loans.loc["F10Q10000002", "vintage"] == 2010
    assert loans.loc["F25Q30000008", "vintage"] == 2025
    assert loans.loc["F25Q30000008", "vintage_q"] == 3
    assert pd.isna(loans.loc["F25Q30000008", "fico"])
    assert pd.isna(loans.loc["F25Q30000008", "orig_dti"])
