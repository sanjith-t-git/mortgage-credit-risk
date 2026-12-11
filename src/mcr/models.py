"""Scorecard (WoE logistic regression) and LightGBM default models, plus metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from mcr.features import CATEGORICAL, FEATURES, MONOTONE, NUMERIC

# Scorecard scaling: 600 points at good:bad odds of 20:1, 20 points to double the odds.
BASE_POINTS, BASE_ODDS, PDO = 600, 20, 20
FACTOR = PDO / math.log(2)
OFFSET = BASE_POINTS - FACTOR * math.log(BASE_ODDS)

MIN_IV = 0.02  # standard cut-off: below this a variable has no useful predictive power


def _trend(name: str) -> str:
    if name in CATEGORICAL:
        return "auto"
    return {1: "ascending", -1: "descending"}.get(MONOTONE.get(name, 0), "auto_asc_desc")


# ---------------------------------------------------------------- scorecard
@dataclass
class Scorecard:
    binning: BinningProcess
    lr: LogisticRegression
    variables: list[str]
    iv: pd.Series
    dropped: dict[str, str] = field(default_factory=dict)
    features: list[str] = field(default_factory=lambda: list(FEATURES))

    def woe(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.binning.transform(X[self.features], metric="woe")[self.variables]

    def logit(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr.decision_function(self.woe(X).to_numpy())

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit(X)))

    def points_by_variable(self, X: pd.DataFrame) -> pd.DataFrame:
        """Unrounded points each variable contributes, per loan (they sum to the score)."""
        w = self.woe(X).to_numpy()
        b = self.lr.coef_[0]
        n = len(self.variables)
        pts = (OFFSET - FACTOR * self.lr.intercept_[0]) / n - FACTOR * w * b
        return pd.DataFrame(pts, columns=self.variables, index=X.index)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return OFFSET - FACTOR * self.logit(X)

    def max_points(self) -> pd.Series:
        """Best attainable (unrounded) points per variable, the reference for reason codes."""
        t = self.points_table(rounded=False)
        return t.groupby("variable")["points"].max()

    def points_table(self, rounded: bool = True) -> pd.DataFrame:
        """The scorecard as a bank would print it: variable, bin, WoE, points."""
        b = dict(zip(self.variables, self.lr.coef_[0]))
        n = len(self.variables)
        rows = []
        for v in self.variables:
            bt = self.binning.get_binned_variable(v).binning_table.build()
            bt = bt[~bt.index.isin(["Totals"])]
            for _, r in bt.iterrows():
                if r["Count"] == 0:
                    continue
                pts = (OFFSET - FACTOR * self.lr.intercept_[0]) / n - FACTOR * b[v] * r["WoE"]
                rows.append(
                    {"variable": v, "bin": str(r["Bin"]), "count": int(r["Count"]),
                     "event_rate": float(r["Event rate"]), "woe": float(r["WoE"]),
                     "points": int(round(pts)) if rounded else float(pts)}
                )
        return pd.DataFrame(rows)


def fit_scorecard(X: pd.DataFrame, y: np.ndarray, features: list[str] | None = None) -> Scorecard:
    features = list(features or FEATURES)
    params = {v: {"monotonic_trend": _trend(v)} for v in features}
    bp = BinningProcess(
        variable_names=features,
        categorical_variables=[c for c in CATEGORICAL if c in features],
        max_n_bins=8,
        # the default pre-binning merges any category under 5% of loans before the
        # optimizer sees it, which silently erased investor properties (4% of loans,
        # 1.5x the default rate). 1% pre-bins and 1.5% final bins keep them.
        min_prebin_size=0.01,
        min_bin_size=0.015,
        binning_fit_params=params,
    )
    bp.fit(X[features], y)
    summary = bp.summary().set_index("name")
    iv = summary["iv"].astype(float).sort_values(ascending=False)

    dropped = {v: f"IV {iv[v]:.3f} < {MIN_IV}" for v in iv.index if iv[v] < MIN_IV}
    variables = [v for v in iv.index if v not in dropped]

    # Refit until every coefficient has the expected sign. With WoE inputs all signs must
    # agree; a flipped sign means the variable is fighting a correlated one (e.g. LTV vs
    # CLTV) and its points would run backwards, which a validator would reject.
    while True:
        W = bp.transform(X[features], metric="woe")[variables].to_numpy()
        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(W, y)
        coef = pd.Series(lr.coef_[0], index=variables)
        expected = np.sign(coef.loc[iv.index[0]])  # sign of the strongest variable
        wrong = coef[np.sign(coef) != expected]
        if wrong.empty:
            break
        worst = wrong.abs().idxmin() if len(wrong) > 1 else wrong.index[0]
        dropped[worst] = "coefficient sign flipped (collinear with a stronger variable)"
        variables.remove(worst)
    return Scorecard(bp, lr, variables, iv, dropped, features)


# ---------------------------------------------------------------- LightGBM
@dataclass
class GBM:
    booster: lgb.Booster
    categories: dict[str, list[str]]

    def frame(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()
        for c in CATEGORICAL:
            known = out[c].where(out[c].isin(self.categories[c]))  # unseen -> missing
            out[c] = pd.Categorical(known, categories=self.categories[c])
        return out

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(X))


LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 300,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "cat_smooth": 50,
    "verbose": -1,
    "seed": 7,
    "deterministic": True,  # same data + seed -> identical trees on every run
    "force_row_wise": True,
    "num_threads": 4,
}


def fit_gbm(X: pd.DataFrame, y, X_val: pd.DataFrame, y_val) -> GBM:
    cats = {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL}
    model = GBM(None, cats)  # type: ignore[arg-type]
    params = dict(LGB_PARAMS, monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES],
                  monotone_constraints_method="advanced")
    dtrain = lgb.Dataset(model.frame(X), y, categorical_feature=CATEGORICAL)
    dval = lgb.Dataset(model.frame(X_val), y_val, reference=dtrain)
    model.booster = lgb.train(
        params, dtrain, num_boost_round=3000, valid_sets=[dval],
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    return model


# ---------------------------------------------------------------- metrics
def ks_stat(y, p) -> float:
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / max(y.sum(), 1)
    cum_good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def metrics(y, p) -> dict:
    y = np.asarray(y)
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return {
        "n": len(y),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
        "mean_pd": float(np.mean(p)),
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_stat(y, p),
        "brier": float(brier_score_loss(y, p)),
    }
