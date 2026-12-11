"""Fit both models on 1999-2004, early-stop on 2005, score every year, save metrics.

Run: python -m mcr.train
Outputs:
  artifacts/scorecard.pkl, artifacts/gbm.txt (+ gbm_meta.pkl)     models (git-ignored)
  data/parquet/model/predictions.parquet                           PD per loan, both models
  reports/scorecard_points.csv, reports/scorecard_iv.csv           the scorecard itself
  reports/model_metrics_by_split.csv, reports/model_metrics_by_vintage.csv
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import pandas as pd

from mcr.config import PROJECT_ROOT, load_config
from mcr.features import FEATURES, LABELS, load_frame
from mcr.models import fit_gbm, fit_scorecard, metrics

SPLIT_ORDER = ["train", "validation", "test_crisis", "test_normal", "test_covid", "test_recent"]


def main() -> int:
    cfg = load_config()
    loans = cfg["parquet_dir"] / "model" / "loans.parquet"
    art = PROJECT_ROOT / "artifacts"
    rep = PROJECT_ROOT / "reports"
    art.mkdir(exist_ok=True)
    rep.mkdir(exist_ok=True)

    t0 = time.time()
    df = load_frame(loans)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    print(f"loaded {len(df):,} loans; train {len(tr):,} (defaults {tr.default_24m.sum():,}), "
          f"validation {len(va):,} ({time.time() - t0:.0f}s)")

    t0 = time.time()
    sc = fit_scorecard(tr, tr.default_24m.to_numpy())
    print(f"scorecard: {len(sc.variables)} variables, dropped {sc.dropped} ({time.time() - t0:.0f}s)")
    with open(art / "scorecard.pkl", "wb") as f:
        pickle.dump(sc, f)
    sc.points_table().to_csv(rep / "scorecard_points.csv", index=False)
    iv = sc.iv.rename("iv").to_frame()
    iv["label"] = [LABELS[v] for v in iv.index]
    iv["in_scorecard"] = [v in sc.variables for v in iv.index]
    iv["coefficient"] = [
        float(dict(zip(sc.variables, sc.lr.coef_[0])).get(v, np.nan)) for v in iv.index
    ]
    iv["note"] = [sc.dropped.get(v, "") for v in iv.index]
    iv.round(4).to_csv(rep / "scorecard_iv.csv", index_label="variable")

    t0 = time.time()
    gbm = fit_gbm(tr, tr.default_24m, va, va.default_24m)
    print(f"lightgbm: {gbm.booster.best_iteration} trees ({time.time() - t0:.0f}s)")
    gbm.booster.save_model(str(art / "gbm.txt"), num_iteration=gbm.booster.best_iteration)
    with open(art / "gbm_meta.pkl", "wb") as f:
        pickle.dump({"categories": gbm.categories}, f)

    df["pd_scorecard"] = sc.predict_pd(df)
    df["score"] = np.round(sc.score(df)).astype(int)
    df["pd_gbm"] = gbm.predict_pd(df)
    keep = ["loan_id", "vintage", "vintage_q", "split", "default_24m", "default_24m_incl_relief",
            "ead_upb", "orig_upb", "state", "zip3", "msa", "score", "pd_scorecard", "pd_gbm"]
    df[keep + FEATURES].to_parquet(cfg["parquet_dir"] / "model" / "predictions.parquet", index=False)

    rows = []
    for key, grp in [("split", s) for s in SPLIT_ORDER] + [("vintage", v) for v in sorted(df.vintage.unique())]:
        g = df[df[key] == grp]
        for m in ("scorecard", "gbm"):
            rows.append({key if key == "split" else "vintage": grp, "group_type": key, "model": m,
                         **metrics(g.default_24m, g[f"pd_{m}"])})
    out = pd.DataFrame(rows)
    by_split = out[out.group_type == "split"].drop(columns=["group_type", "vintage"], errors="ignore")
    by_vint = out[out.group_type == "vintage"].drop(columns=["group_type", "split"], errors="ignore")
    by_split.round(4).to_csv(rep / "model_metrics_by_split.csv", index=False)
    by_vint.round(4).to_csv(rep / "model_metrics_by_vintage.csv", index=False)
    pd.set_option("display.width", 160)
    print(by_split[["split", "model", "n", "default_rate", "mean_pd", "auc", "gini", "ks", "brier"]]
          .round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
