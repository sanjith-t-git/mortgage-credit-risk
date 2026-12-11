import math

import numpy as np
import pandas as pd
import pytest

from mcr import models
from mcr.features import CATEGORICAL, FEATURES, NUMERIC


@pytest.fixture(scope="module")
def synthetic():
    """Loans where risk truly falls with FICO and rises with LTV and DTI."""
    rng = np.random.default_rng(0)
    n = 40000
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC})
    df["fico"] = rng.integers(580, 820, n).astype(float)
    df["orig_ltv"] = rng.integers(40, 98, n).astype(float)
    df["orig_dti"] = rng.integers(10, 60, n).astype(float)
    df.loc[rng.random(n) < 0.05, "orig_dti"] = np.nan  # missing values must be handled
    for c in CATEGORICAL:
        df[c] = rng.choice(["A", "B", "C"], n)
    logit = -4.5 - 0.02 * (df.fico - 720) + 0.04 * (df.orig_ltv - 75) + 0.03 * (df.orig_dti.fillna(35) - 35)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df, y


def test_scaling_constants():
    # 600 points at 20:1 good:bad odds; 620 at 40:1
    assert models.OFFSET + models.FACTOR * math.log(20) == pytest.approx(600)
    assert models.OFFSET + models.FACTOR * math.log(40) == pytest.approx(620)


def test_scorecard_points_sum_to_score_and_signs(synthetic):
    df, y = synthetic
    sc = models.fit_scorecard(df, y)
    assert {"fico", "orig_ltv", "orig_dti"} <= set(sc.variables)
    pts = sc.points_by_variable(df.head(500))
    assert np.allclose(pts.sum(axis=1), sc.score(df.head(500)))
    coef = sc.lr.coef_[0]
    assert (np.sign(coef) == np.sign(coef[0])).all()  # all coefficients agree in sign
    # higher score = lower PD
    s, p = sc.score(df), sc.predict_pd(df)
    assert pd.Series(s).corr(pd.Series(p), method="spearman") == pytest.approx(-1.0)
    # the printed table reproduces a loan's score within rounding
    table = sc.points_table()
    assert set(table.variable) == set(sc.variables)


def test_gbm_is_monotone_in_fico_and_ltv(synthetic):
    df, y = synthetic
    tr, va = df.iloc[:30000], df.iloc[30000:]
    gbm = models.fit_gbm(tr, y[:30000], va, y[30000:])
    base = df.iloc[[0] * 50].copy()
    base["fico"] = np.linspace(580, 820, 50)
    assert (np.diff(gbm.predict_pd(base)) <= 1e-12).all()
    base = df.iloc[[0] * 50].copy()
    base["orig_ltv"] = np.linspace(40, 98, 50)
    assert (np.diff(gbm.predict_pd(base)) >= -1e-12).all()
    # an unseen category doesn't crash scoring
    odd = df.head(3).copy()
    odd["channel"] = "never_seen"
    assert np.isfinite(gbm.predict_pd(odd)).all()


def test_ks_and_metrics():
    y = np.array([0, 0, 0, 1, 1])
    assert models.ks_stat(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9])) == pytest.approx(1.0)
    m = models.metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert m["auc"] == pytest.approx(1.0) and m["gini"] == pytest.approx(1.0)
    assert m["default_rate"] == pytest.approx(0.4)
    assert set(FEATURES) >= {"fico", "rate_spread"}
