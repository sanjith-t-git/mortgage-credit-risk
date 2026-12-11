from pathlib import Path

import duckdb
import pytest
import yaml

from mcr import ingest
from mcr.config import load_config

ORIG_ROW = "784|201005|N|202504|45780|0|1|P|90|38|216000|80|4.375|R|N|FRM|OH|SF|436|F10Q10000014|N|180|2|OTHER|N|||N|7|N|9999"
PERF_ROWS = [
    "F10Q10000014|201005|216000.00|00|0|180|||||4.375|0.00|||||||||||0.00|||999||||||216000.00|7|OTHER|",
    "F10Q10000014|201006|215000.50|RA|1|179|||||4.375|0.00|||||||||||0.00|||999||||||215000.50|7|OTHER|",
]


def _perf_row(**vals) -> str:
    from mcr.schema import PERF_COLUMNS

    names = [n for n, _ in PERF_COLUMNS]
    row = [""] * len(names)
    for k, v in vals.items():
        row[names.index(k)] = v
    return "|".join(row)


# a credit-event termination (REO, zero balance code 09) with loss fields filled in
PERF_ROWS.append(
    _perf_row(
        loan_id="F10Q10000014", period="201007", current_upb="0.00", delinquency_status="00",
        loan_age="2", months_to_maturity="178", zero_balance_code="09", zero_balance_date="201007",
        current_rate="4.375", ddlpi="201006", mi_recoveries="0.00", net_sales_proceeds="C",
        total_expenses="1200.00", actual_loss="-5000.25", eltv="999",
        zero_balance_removal_upb="210000.00", mi_cancellation="7", servicer_name="OTHER",
    )
)


def make_project(tmp_path: Path, orig_rows, perf_rows, min_free=0) -> dict:
    raw = tmp_path / "raw" / "sample_2010"
    raw.mkdir(parents=True)
    (raw / "sample_orig_2010.txt").write_text("\n".join(orig_rows) + "\n")
    (raw / "sample_perf_2010.txt").write_text("\n".join(perf_rows) + "\n")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "raw_dir": "raw",
                "parquet_dir": "pq",
                "file_prefix": "sample",
                "duckdb_memory_limit": "1GB",
                "duckdb_threads": 1,
                "min_free_disk_gb": min_free,
                "delete_raw_after_convert": True,
            }
        )
    )
    return load_config(cfg_path)


def test_round_trip_and_raw_deleted(tmp_path):
    cfg = make_project(tmp_path, [ORIG_ROW], PERF_ROWS)
    con = duckdb.connect()
    res = ingest.ingest_year(con, cfg, 2010, delete_raw=True)
    assert [r.rows for r in res] == [1, 3]
    assert not (cfg["raw_dir"] / "sample_2010").exists()

    o = con.execute(f"SELECT * FROM read_parquet('{cfg['parquet_dir']}/orig/orig_2010.parquet')").df()
    assert o.loc[0, "fico"] == 784
    assert o.loc[0, "zip3"] == "436"
    assert str(o.loc[0, "first_payment_date"])[:10] == "2010-05-01"
    assert o.loc[0, "vantage_score"] == 9999  # sentinel kept as-is in the raw copy

    p = con.execute(
        f"SELECT * FROM read_parquet('{cfg['parquet_dir']}/perf/perf_2010.parquet') ORDER BY period"
    ).df()
    assert list(p["delinquency_status"]) == ["00", "RA", "00"]  # codes keep leading zeros
    assert p.loc[2, "zero_balance_code"] == "09"
    assert p.loc[2, "net_sales_proceeds"] == "C"
    assert float(p.loc[2, "actual_loss"]) == -5000.25
    assert float(p.loc[1, "current_upb"]) == 215000.50


def test_bad_value_fails_and_keeps_raw(tmp_path):
    bad = ORIG_ROW.replace("|4.375|", "|abc|")
    cfg = make_project(tmp_path, [bad], PERF_ROWS)
    with pytest.raises(Exception):
        ingest.ingest_year(duckdb.connect(), cfg, 2010, delete_raw=True)
    assert (cfg["raw_dir"] / "sample_2010" / "sample_orig_2010.txt").exists()


def test_orphan_performance_rows_fail(tmp_path):
    other = ORIG_ROW.replace("F10Q10000014", "F10Q10000099")
    cfg = make_project(tmp_path, [other], PERF_ROWS)
    with pytest.raises(ValueError, match="missing from origination"):
        ingest.ingest_year(duckdb.connect(), cfg, 2010, delete_raw=True)
    assert (cfg["raw_dir"] / "sample_2010" / "sample_perf_2010.txt").exists()


def test_disk_guard_stops(tmp_path):
    cfg = make_project(tmp_path, [ORIG_ROW], PERF_ROWS, min_free=10**6)  # impossible floor
    with pytest.raises(ingest.DiskSpaceError):
        ingest.ingest_year(duckdb.connect(), cfg, 2010, delete_raw=True)
    assert (cfg["raw_dir"] / "sample_2010" / "sample_orig_2010.txt").exists()
