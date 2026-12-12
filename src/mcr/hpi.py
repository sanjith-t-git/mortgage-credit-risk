"""FHFA house price index (public, no account), quarterly, by 3-digit ZIP and by state.

Sources (all-transactions indexes, not seasonally adjusted):
  https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_3zip.xlsx  (1995Q1 on)
  https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_state.csv  (1975Q1 on)

Freddie Mac loans carry a 3-digit ZIP and a state, so each loan can be matched to the
house price path where the property is. ZIP3 is used first; the state index fills gaps.
Files are cached in data/external/.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

from mcr.config import PROJECT_ROOT

CACHE = PROJECT_ROOT / "data" / "external"
URLS = {
    "fhfa_hpi_at_3zip.xlsx": "https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_3zip.xlsx",
    "fhfa_hpi_at_state.csv": "https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_state.csv",
}


def download() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        path = CACHE / name
        if not path.exists():
            subprocess.run(["curl", "-sSL", "--fail", "-m", "180", "-o", str(path), url], check=True)


def qindex(year, quarter):
    """Quarters as one integer, so 'four quarters later' is +4."""
    return np.asarray(year) * 4 + np.asarray(quarter) - 1


def load() -> tuple[pd.Series, pd.Series]:
    """Two Series indexed by (geo, qidx) -> index level: ZIP3 and state."""
    download()
    z = pd.read_excel(CACHE / "fhfa_hpi_at_3zip.xlsx", header=4)
    z.columns = ["zip3", "year", "quarter", "hpi", "index_type"]
    z = z.dropna(subset=["hpi"])
    z["zip3"] = z["zip3"].astype(int).astype(str).str.zfill(3)
    z["q"] = qindex(z.year, z.quarter)
    s = pd.read_csv(CACHE / "fhfa_hpi_at_state.csv", header=None, names=["state", "year", "quarter", "hpi"])
    s["q"] = qindex(s.year, s.quarter)
    return (z.set_index(["zip3", "q"])["hpi"].astype(float),
            s.set_index(["state", "q"])["hpi"].astype(float))


def growth(zip_hpi: pd.Series, state_hpi: pd.Series, zip3, state, q0, q1) -> np.ndarray:
    """House price change from quarter q0 to q1 (0.10 = +10%) for each loan's location.
    Both ends come from the same index (ZIP3 if it has both quarters, else state), so
    two indexes with different base levels are never mixed in one ratio."""
    last = zip_hpi.index.get_level_values("q").max()
    q0 = np.minimum(np.asarray(q0), last)
    q1 = np.minimum(np.asarray(q1), last)
    z0 = zip_hpi.reindex(pd.MultiIndex.from_arrays([np.asarray(zip3, dtype=object), q0])).to_numpy()
    z1 = zip_hpi.reindex(pd.MultiIndex.from_arrays([np.asarray(zip3, dtype=object), q1])).to_numpy()
    s0 = state_hpi.reindex(pd.MultiIndex.from_arrays([np.asarray(state, dtype=object), q0])).to_numpy()
    s1 = state_hpi.reindex(pd.MultiIndex.from_arrays([np.asarray(state, dtype=object), q1])).to_numpy()
    use_zip = ~np.isnan(z0) & ~np.isnan(z1)
    return np.where(use_zip, z1 / z0, s1 / s0) - 1
