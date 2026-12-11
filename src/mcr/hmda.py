"""Public HMDA data from the CFPB data browser API (no account or key needed).

HMDA (Home Mortgage Disclosure Act) data records the race and ethnicity of mortgage
applicants and whether they were approved or denied. Freddie Mac's data has neither.
Two uses here:
  1. national approval / denial rates by race and ethnicity (context), and
  2. for each metro area (MSA / metropolitan division) in the Freddie Mac sample, the
     share of applicants who are Black or Hispanic. This becomes a geographic proxy to
     test whether the model's decisions differ across more and less minority areas.

Responses are cached under data/external/ so reruns don't hit the API.

Run: python -m mcr.hmda
"""

from __future__ import annotations

import json
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import certifi
import pandas as pd

from mcr.config import PROJECT_ROOT, load_config

BASE = "https://ffiec.cfpb.gov/v2/data-browser-api/view"
YEAR = 2023
RACES = ["White", "Black or African American", "Asian", "American Indian or Alaska Native",
         "Native Hawaiian or Other Pacific Islander", "2 or more minority races", "Joint",
         "Free Form Text Only", "Race Not Available"]
ETHNICITIES = ["Hispanic or Latino", "Not Hispanic or Latino", "Joint", "Ethnicity Not Available",
               "Free Form Text Only"]
CACHE = PROJECT_ROOT / "data" / "external"
USER_AGENT = "mortgage-credit-risk-research/0.1"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def _get(path: str, params: dict) -> dict:
    url = f"{BASE}/{path}?" + urllib.parse.urlencode(params, safe=",")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001 - network hiccups: back off and retry
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _cached(name: str, fn):
    path = CACHE / name
    if path.exists():
        return json.loads(path.read_text())
    data = fn()
    path.write_text(json.dumps(data))
    return data


def national() -> pd.DataFrame:
    rows = []
    for dim, values in (("races", RACES), ("ethnicities", ETHNICITIES)):
        d = _cached(f"hmda_{YEAR}_national_{dim}.json", lambda dim=dim, values=values: _get(
            "nationwide/aggregations", {"years": YEAR, dim: ",".join(values), "actions_taken": "1,3"}))
        for a in d["aggregations"]:
            rows.append({"dimension": dim, "group": a[dim], "action": a["actions_taken"], "count": a["count"]})
    df = pd.DataFrame(rows).pivot_table(index=["dimension", "group"], columns="action", values="count").fillna(0)
    df.columns = ["originated", "denied"]
    df["applications"] = df.originated + df.denied
    df["denial_rate_pct"] = 100 * df.denied / df.applications
    return df.reset_index()


def msa_applicant_mix(msas: list[int]) -> pd.DataFrame:
    def one(msa: int) -> dict:
        def pull(dim, values):
            return _cached(f"hmda_{YEAR}_msa_{msa}_{dim}.json", lambda: _get(
                "aggregations", {"years": YEAR, "msamds": msa, dim: ",".join(values), "actions_taken": "1,3"}))

        out = {"msa": msa}
        for dim, values in (("races", RACES), ("ethnicities", ETHNICITIES)):
            for a in pull(dim, values)["aggregations"]:
                key = f"{dim}|{a[dim]}|{a['actions_taken']}"
                out[key] = out.get(key, 0) + a["count"]
        return out

    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(one, msas))
    df = pd.DataFrame(rows).fillna(0).set_index("msa")

    def tot(dim, group):
        return df.get(f"{dim}|{group}|1", 0) + df.get(f"{dim}|{group}|3", 0)

    race_known = sum(tot("races", r) for r in RACES if r not in ("Race Not Available", "Free Form Text Only"))
    eth_known = sum(tot("ethnicities", e) for e in ("Hispanic or Latino", "Not Hispanic or Latino", "Joint"))
    out = pd.DataFrame({
        "applications": sum(tot("races", r) for r in RACES),
        "black_share": tot("races", "Black or African American") / race_known,
        "hispanic_share": tot("ethnicities", "Hispanic or Latino") / eth_known,
    })
    out["black_or_hispanic_share"] = (out.black_share + out.hispanic_share).clip(upper=1)
    return out.reset_index()


def main() -> int:
    cfg = load_config()
    CACHE.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(cfg["parquet_dir"] / "model" / "predictions.parquet", columns=["msa", "vintage"])
    msas = sorted(pred.loc[pred.vintage >= 2021, "msa"].dropna().astype(int).unique().tolist())
    t0 = time.time()
    nat = national()
    nat.to_csv(PROJECT_ROOT / "reports" / f"hmda_{YEAR}_national_denial_rates.csv", index=False)
    mix = msa_applicant_mix(msas)
    mix.to_csv(CACHE / f"hmda_{YEAR}_msa_mix.csv", index=False)
    print(f"{len(msas)} metro areas fetched in {time.time() - t0:.0f}s; "
          f"{(mix.applications > 0).sum()} with HMDA applications")
    print(nat.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
