"""Convert Freddie Mac raw text files to Parquet, one origination year at a time.

For each year:
  1. check free disk
  2. read the pipe-delimited text with DuckDB (all columns as text first)
  3. cast to typed columns and write zstd Parquet
  4. verify: same row count, and for every column the number of non-empty raw
     values equals the number of non-null Parquet values (so no value failed
     to convert), plus a checksum on the balance column
  5. only if every check passes, delete the year's raw text (if configured)

Run:  python -m mcr.ingest [--years 1999 2000 ...] [--keep-raw]
Works unchanged on the full dataset: set file_prefix and paths in config.yaml.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb

from mcr.config import load_config
from mcr.schema import ORIG_COLUMNS, PERF_COLUMNS


class DiskSpaceError(RuntimeError):
    pass


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def check_disk(path: Path, min_free_gb: float, needed_gb: float = 0.0) -> float:
    """Stop if free space minus what we're about to write would go below the floor."""
    free = free_gb(path)
    if free - needed_gb < min_free_gb:
        raise DiskSpaceError(
            f"Free disk {free:.1f} GB minus ~{needed_gb:.1f} GB needed is below the "
            f"{min_free_gb:.0f} GB floor. Stopping."
        )
    return free


def _cast_expr(name: str, dtype: str) -> str:
    col = f'NULLIF(TRIM("{name}"), \'\')'
    if dtype == "DATE":
        return f'CAST(strptime({col}, \'%Y%m\') AS DATE) AS "{name}"'
    if dtype == "VARCHAR":
        return f'{col} AS "{name}"'
    # strict CAST: a bad value raises instead of silently becoming NULL
    return f'CAST({col} AS {dtype}) AS "{name}"'


def _read_raw_sql(path: Path, columns: list[tuple[str, str]]) -> str:
    cols = ", ".join(f"'{n}': 'VARCHAR'" for n, _ in columns)
    return (
        f"read_csv('{path.as_posix()}', delim='|', header=false, quote='', escape='', "
        f"auto_detect=false, columns={{{cols}}}, null_padding=false, strict_mode=true)"
    )


@dataclass
class FileResult:
    kind: str
    rows: int
    raw_mb: float
    parquet_mb: float
    seconds: float


def convert_file(
    con: duckdb.DuckDBPyConnection,
    raw: Path,
    out: Path,
    columns: list[tuple[str, str]],
    kind: str,
) -> FileResult:
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    src = _read_raw_sql(raw, columns)
    select = ", ".join(_cast_expr(n, t) for n, t in columns)
    con.execute(
        f"COPY (SELECT {select} FROM {src}) TO '{tmp.as_posix()}' "
        f"(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 500000)"
    )

    # verification: per-column non-empty counts must match exactly
    raw_counts = con.execute(
        "SELECT count(*), "
        + ", ".join(f'count(NULLIF(TRIM("{n}"), \'\'))' for n, _ in columns)
        + f" FROM {src}"
    ).fetchone()
    pq_counts = con.execute(
        "SELECT count(*), "
        + ", ".join(f'count("{n}")' for n, _ in columns)
        + f" FROM read_parquet('{tmp.as_posix()}')"
    ).fetchone()
    if raw_counts != pq_counts:
        bad = [
            (name, r, p)
            for (name, _), r, p in zip([("rows", "")] + columns, raw_counts, pq_counts)
            if r != p
        ]
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{raw.name}: raw vs Parquet counts differ: {bad}")

    # checksum on the main balance column
    bal = "orig_upb" if kind == "orig" else "current_upb"
    raw_sum = con.execute(
        f'SELECT sum(CAST(NULLIF(TRIM("{bal}"), \'\') AS DECIMAL(38,2))) FROM {src}'
    ).fetchone()[0]
    pq_sum = con.execute(
        f"SELECT sum(CAST(\"{bal}\" AS DECIMAL(38,2))) FROM read_parquet('{tmp.as_posix()}')"
    ).fetchone()[0]
    if raw_sum != pq_sum:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{raw.name}: {bal} sum differs: raw {raw_sum} vs Parquet {pq_sum}")

    tmp.replace(out)
    return FileResult(
        kind=kind,
        rows=raw_counts[0],
        raw_mb=raw.stat().st_size / 1e6,
        parquet_mb=out.stat().st_size / 1e6,
        seconds=time.time() - t0,
    )


def year_paths(cfg: dict, year: int) -> dict[str, Path]:
    p = cfg["file_prefix"]
    folder = cfg["raw_dir"] / f"{p}_{year}"
    return {
        "folder": folder,
        "orig_raw": folder / f"{p}_orig_{year}.txt",
        "perf_raw": folder / f"{p}_{'perf' if p == 'sample' else 'time'}_{year}.txt",
        "orig_pq": cfg["parquet_dir"] / "orig" / f"orig_{year}.parquet",
        "perf_pq": cfg["parquet_dir"] / "perf" / f"perf_{year}.parquet",
    }


def ingest_year(con, cfg: dict, year: int, delete_raw: bool) -> list[FileResult]:
    paths = year_paths(cfg, year)
    for k in ("orig_raw", "perf_raw"):
        if not paths[k].exists():
            raise FileNotFoundError(paths[k])
    raw_gb = (paths["orig_raw"].stat().st_size + paths["perf_raw"].stat().st_size) / 1e9
    # Parquet is much smaller than text; budget half the raw size to be safe
    cfg["parquet_dir"].mkdir(parents=True, exist_ok=True)
    check_disk(cfg["parquet_dir"], cfg["min_free_disk_gb"], needed_gb=raw_gb * 0.5)

    results = [
        convert_file(con, paths["orig_raw"], paths["orig_pq"], ORIG_COLUMNS, "orig"),
        convert_file(con, paths["perf_raw"], paths["perf_pq"], PERF_COLUMNS, "perf"),
    ]

    # cross-file check: every performance record belongs to a loan in the origination file
    orphans = con.execute(
        f"SELECT count(*) FROM (SELECT DISTINCT loan_id FROM read_parquet('{paths['perf_pq']}')) p "
        f"ANTI JOIN read_parquet('{paths['orig_pq']}') o USING (loan_id)"
    ).fetchone()[0]
    if orphans:
        raise ValueError(f"{year}: {orphans} loan_ids in performance data missing from origination")

    if delete_raw:
        paths["orig_raw"].unlink()
        paths["perf_raw"].unlink()
        try:
            paths["folder"].rmdir()
        except OSError:
            pass  # folder holds other files; leave it
    return results


def available_years(cfg: dict) -> list[int]:
    p = cfg["file_prefix"]
    years = []
    for d in sorted(cfg["raw_dir"].glob(f"{p}_*")):
        suffix = d.name.removeprefix(f"{p}_")
        if d.is_dir() and suffix.isdigit():
            years.append(int(suffix))
    return years


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--keep-raw", action="store_true", help="don't delete raw text after converting")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg["parquet_dir"].mkdir(parents=True, exist_ok=True)
    delete_raw = cfg["delete_raw_after_convert"] and not args.keep_raw
    years = args.years or available_years(cfg)
    if not years:
        print(f"Nothing to convert: no {cfg['file_prefix']}_YYYY folders in {cfg['raw_dir']}")
        return 0

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['duckdb_memory_limit']}'")
    con.execute(f"SET threads={cfg['duckdb_threads']}")
    con.execute("SET preserve_insertion_order=false")

    print(f"Converting {len(years)} year(s); delete raw after checks: {delete_raw}")
    print(f"{'year':>5} {'file':>4} {'rows':>11} {'raw MB':>8} {'pq MB':>7} {'sec':>5}  free GB")
    for y in years:
        try:
            res = ingest_year(con, cfg, y, delete_raw)
        except DiskSpaceError as e:
            print(f"STOP at {y}: {e}")
            return 2
        for r in res:
            print(
                f"{y:>5} {r.kind:>4} {r.rows:>11,} {r.raw_mb:>8.0f} {r.parquet_mb:>7.0f} "
                f"{r.seconds:>5.0f}  {free_gb(cfg['parquet_dir']):.1f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
