"""Small aggregate files for the website in web/.

Writes to web/public/data/:
  model.json    the scorecard (bins, weights), its recalibration, the house-price PD and
                LGD models and reason texts, so the site can score any loan exactly as Python does
  cohorts.json  for each origination year and place (all states together, and each state with at
                least 300 loans that year): what the model expected and what happened
  years.json    the yearly backtest
web/test/cases.json holds loans scored here, which the site's tests must reproduce.

No loan-level record is published: Freddie Mac's terms limit redistributing the data.

Run: python -m mcr.web_export
"""

from __future__ import annotations

import json
import sys

import duckdb
import numpy as np
import pandas as pd

from mcr import expected_loss as el
from mcr import house_prices as hp
from mcr import hpi
from mcr.config import PROJECT_ROOT, load_config
from mcr.features import CATEGORICAL
from mcr.reasons import REASON_TEXT, load_models

MIN_LOANS = 300
VINTAGES = range(1999, 2024)  # later years: the 8-quarter house price window is not complete
TERRITORIES = {"PR", "GU", "VI"}  # not on the site's map, and no full price index
QUARTERS = 9  # origination quarter plus 8
OUT = PROJECT_ROOT / "web" / "public" / "data"


def scorecard_json(sc) -> dict:
    out = []
    for v, coef in zip(sc.variables, sc.lr.coef_[0]):
        ob = sc.binning.get_binned_variable(v)
        bt = ob.binning_table.build()
        woe = pd.to_numeric(bt["WoE"], errors="coerce")  # the totals row is blank
        item = {"name": v, "coef": float(coef)}
        if v in CATEGORICAL:
            item["groups"] = [[str(c) for c in s] for s in ob.splits]
            item["woe"] = [float(woe.iloc[i]) for i in range(len(ob.splits))]
        else:
            item["splits"] = [float(s) for s in ob.splits]
            item["woe"] = [float(woe.iloc[i]) for i in range(len(ob.splits) + 1)]
        out.append(item)
    return {"intercept": float(sc.lr.intercept_[0]), "variables": out}


def prepare(cfg):
    """The same frame and models as mcr.expected_loss, at loan level."""
    pq = cfg["parquet_dir"]
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['duckdb_memory_limit']}'")
    con.execute(f"SET threads={cfg['duckdb_threads']}")
    zip_hpi, state_hpi = hpi.load()
    pred = pd.read_parquet(pq / "model" / "predictions.parquet")
    mob = con.execute(f"SELECT loan_id, default_mob FROM read_parquet('{pq}/model/loans.parquet')").df()
    lo = el.loss_outcomes(con, f"{pq}/perf/*.parquet")
    df = el.add_segments(pred.merge(lo, on="loan_id", how="left").merge(mob, on="loan_id", how="left"))
    df = hp.add_hpa(df, zip_hpi, state_hpi)
    for c in ("realized_loss", "orig_upb", "ead_upb", "default_mob"):
        df[c] = df[c].astype(float)
    df["realized_loss"] = df.realized_loss.fillna(0.0)
    df["ead_def"] = df.ead_upb.fillna(df.orig_upb)
    mi, jud = (df.has_mi == "MI").to_numpy(), (df.judicial == "judicial").to_numpy()

    tr = df[df.vintage.isin(el.TRAIN_VINTAGES) & (df.default_24m == 1)].copy()
    tr["loss"], tr["ead"] = tr.realized_loss, tr.ead_def
    seg, band, overall = el.fit_lgd(tr)
    ccf = float(tr.ead.sum() / tr.orig_upb.sum())
    ok = df.hpa_8q.notna() & df.hpa_12q.notna()
    f_pd = ok & df.vintage.isin(hp.PD_FIT_VINTAGES)
    pd_model = hp.HousePricePD.fit(df.pd_scorecard_cal[f_pd], df.hpa_8q[f_pd], df.default_24m[f_pd])
    f_lgd = ok & df.vintage.isin(hp.LGD_FIT_VINTAGES) & (df.default_24m == 1)
    X = hp.lgd_design(df.orig_ltv, mi, jud, df.hpa_12q.fillna(0))
    lgd_model = hp.HousePriceLGD.fit(X[f_lgd], df.realized_loss[f_lgd] / df.ead_def[f_lgd], df.ead_def[f_lgd])

    df["pd_hpi"] = pd_model.predict(df.pd_scorecard_cal, df.hpa_8q.fillna(0))
    df["el_base"] = df.pd_scorecard_cal * el.apply_lgd(df, seg, band, overall) * ccf * df.orig_upb
    df["el_hpi"] = df.pd_hpi * lgd_model.predict(X) * ccf * df.orig_upb
    q0 = hpi.qindex(df.vintage, df.vintage_q)
    for k in range(QUARTERS):
        g = hpi.growth(zip_hpi, state_hpi, df.zip3, df.state, q0, q0 + k)
        df[f"g{k}"] = g
    df["g12"] = df.hpa_12q
    return df, pd_model, lgd_model, {"lgd": seg, "ccf": ccf}


def cohort(g: pd.DataFrame) -> dict:
    n, d = len(g), int(g.default_24m.sum())
    bad = g[g.default_24m == 1]
    upb = g.orig_upb.sum()
    return {
        "n": n, "d": d,
        "pd": round(float(g.pd_scorecard_cal.mean()), 5),
        "pd_hpi": round(float(g.pd_hpi.mean()), 5),
        "price": [round(float(g[f"g{k}"].mean()), 4) for k in range(QUARTERS)],
        "price12": round(float(g.g12.mean()), 4),
        "loss_bps": round(1e4 * float(bad.realized_loss.sum() / upb), 2),
        "el_bps": round(1e4 * float(g.el_base.sum() / upb), 2),
        "el_hpi_bps": round(1e4 * float(g.el_hpi.sum() / upb), 2),
    }


def main() -> int:
    cfg = load_config()
    rep = PROJECT_ROOT / "reports"
    OUT.mkdir(parents=True, exist_ok=True)
    sc, _ = load_models()
    df, pd_model, lgd_model, parts = prepare(cfg)
    platt = pd.read_csv(rep / "calibration_platt_params.csv", index_col=0)["value"]
    seg = parts["lgd"]

    model = {
        "scorecard": scorecard_json(sc),
        "platt": {"a": float(platt["scorecard_a"]), "b": float(platt["scorecard_b"])},
        "pd_hpi": pd_model.coefficients(),
        "lgd_hpi": lgd_model.coefficients(),
        "lgd_segments": seg[["ltv_band", "has_mi", "judicial", "lgd_used"]].round(6).to_dict("records"),
        "ccf": parts["ccf"],
        "judicial": sorted(el.JUDICIAL),
        "reasons": {k: v[0] for k, v in REASON_TEXT.items()},
    }
    (OUT / "model.json").write_text(json.dumps(model, default=float, separators=(",", ":")))

    use = df[df.vintage.isin(VINTAGES)]
    cohorts: dict = {"US": {}}
    for y, g in use.groupby("vintage"):
        cohorts["US"][str(y)] = cohort(g)
    for (st, y), g in use.groupby(["state", "vintage"]):
        if len(g) >= MIN_LOANS and st not in TERRITORIES:
            cohorts.setdefault(st, {})[str(y)] = cohort(g)
    (OUT / "cohorts.json").write_text(json.dumps(cohorts, allow_nan=False, separators=(",", ":")))

    bt = pd.read_csv(rep / "expected_loss_by_vintage.csv")
    met = pd.read_csv(rep / "model_metrics_by_vintage.csv")
    auc = met[met.model == "scorecard"].set_index("vintage").auc.round(4)
    years = {
        "backtest": [{"year": int(r.vintage), "actual": r.pd_24m_actual_pct, "model": r.pd_24m_pred_pct,
                      "with_prices": r.pd_24m_hpi_pct, "price_change": r.hpa_8q_median_pct,
                      "loss": r.loss_24m_actual_bps, "el": r.el_24m_baseline_bps,
                      "el_prices": r.el_24m_hpi_actual_bps, "auc": float(auc[r.vintage])}
                     for r in bt.itertuples()],
    }
    (OUT / "years.json").write_text(json.dumps(years, separators=(",", ":")))

    # loans for the site's tests: made-up combinations, scored by the Python models
    rng = np.random.default_rng(7)
    k = 60
    X = pd.DataFrame({
        "fico": rng.integers(560, 830, k).astype(float), "orig_ltv": rng.integers(30, 98, k).astype(float),
        "orig_dti": rng.integers(8, 60, k).astype(float),
        "log_upb": np.log(rng.integers(40, 700, k) * 1000.0),
        "rate_spread": rng.uniform(-0.6, 1.4, k).round(2),
        "num_units": 1.0, "num_borrowers": rng.integers(1, 3, k).astype(float),
        "occupancy": "P", "channel": rng.choice(["R", "B", "C", "T"], k), "loan_purpose": "P",
        "property_type": rng.choice(["SF", "PU", "CO", "MH"], k), "first_time_homebuyer": "N",
        "term_bucket": rng.choice(["<=15y", "16-20y", ">20y"], k),
    })
    X["orig_cltv"] = X.orig_ltv
    X["mi_pct"] = np.where(X.orig_ltv > 80, 25.0, 0.0)
    raw = sc.logit(X)
    cal = 1 / (1 + np.exp(-(model["platt"]["a"] + model["platt"]["b"] * raw)))
    h8, h12, jud = rng.uniform(-0.45, 0.4, k), rng.uniform(-0.5, 0.5, k), rng.integers(0, 2, k)
    out = X.assign(score=sc.score(X), pd=sc.predict_pd(X), pd_cal=cal, hpa_8q=h8, hpa_12q=h12, judicial=jud,
                   pd_hpi=pd_model.predict(cal, h8),
                   lgd_hpi=lgd_model.predict(hp.lgd_design(X.orig_ltv, X.mi_pct > 0, jud, h12)))
    (PROJECT_ROOT / "web" / "test" / "cases.json").write_text(json.dumps(out.to_dict("records"), indent=0))

    # the site must agree with the published backtest
    us = pd.DataFrame(cohorts["US"]).T
    ref = bt.set_index("vintage").loc[list(VINTAGES)]
    gap = {"pd": np.abs(100 * us["pd"].to_numpy(float) - ref.pd_24m_pred_pct).max(),
           "actual": np.abs(100 * (us.d / us.n).to_numpy(float) - ref.pd_24m_actual_pct).max(),
           "pd_hpi": np.abs(100 * us.pd_hpi.to_numpy(float) - ref.pd_24m_hpi_pct).max(),
           "loss": np.abs(us.loss_bps.to_numpy(float) - ref.loss_24m_actual_bps).max(),
           "el_hpi": np.abs(us.el_hpi_bps.to_numpy(float) - ref.el_24m_hpi_actual_bps).max()}
    print("largest gap to reports/expected_loss_by_vintage.csv:", {k: round(float(v), 4) for k, v in gap.items()})
    assert max(gap.values()) < 0.02
    print({p.name: p.stat().st_size for p in OUT.glob("*.json")}, "places:", len(cohorts))
    for st, y in [("US", "2006"), ("FL", "2006"), ("FL", "2007"), ("NV", "2006"), ("CA", "2007"), ("TX", "2007")]:
        c = cohorts.get(st, {}).get(y)
        if c:
            print(st, y, c["n"], c["d"], "pd", c["pd"], c["pd_hpi"], "price", c["price"][-1], "bps", c["loss_bps"], c["el_bps"], c["el_hpi_bps"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
