"""Calibration, reason codes and expected-loss building blocks."""

import numpy as np
import pandas as pd
import pytest

from mcr import calibrate, expected_loss, models, reasons
from mcr.features import CATEGORICAL, NUMERIC


def test_platt_recovers_identity_when_already_calibrated():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.001, 0.2, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    pl = calibrate.Platt.fit(p, y)
    assert pl.a == pytest.approx(0, abs=0.08)
    assert pl.b == pytest.approx(1, abs=0.05)


def test_platt_fixes_a_level_shift_but_keeps_order():
    rng = np.random.default_rng(2)
    true = rng.uniform(0.001, 0.1, 100_000)
    y = (rng.random(true.size) < true).astype(int)
    biased = true / 3  # model under-predicts 3x
    pl = calibrate.Platt.fit(biased, y)
    fixed = pl(biased)
    assert calibrate.calibration_stats(y, biased)["expected_over_actual"] < 0.4
    assert calibrate.calibration_stats(y, fixed)["expected_over_actual"] == pytest.approx(1, abs=0.03)
    assert (np.argsort(fixed) == np.argsort(biased)).all()


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 30000
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC})
    df["fico"] = rng.integers(580, 820, n).astype(float)
    df["orig_ltv"] = rng.integers(40, 98, n).astype(float)
    for c in CATEGORICAL:
        df[c] = rng.choice(["A", "B"], n)
    df["loan_id"] = [f"L{i}" for i in range(n)]
    logit = -4.5 - 0.025 * (df.fico - 720) + 0.04 * (df.orig_ltv - 75)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df, models.fit_scorecard(df, y)


def test_scorecard_reasons_point_at_what_hurts(fitted):
    df, sc = fitted
    worst = df.iloc[[0]].copy()
    worst["fico"], worst["orig_ltv"] = 585.0, 97.0
    r = reasons.scorecard_reasons(sc, worst).iloc[0]
    assert {r["reason_1_var"], r["reason_2_var"]} == {"fico", "orig_ltv"}
    assert r["reason_1_points_lost"] >= r["reason_2_points_lost"] > 0

    best = df.iloc[[0]].copy()
    best["fico"], best["orig_ltv"] = 815.0, 41.0
    r = reasons.scorecard_reasons(sc, best).iloc[0]
    assert r["reason_1_var"] not in ("fico", "orig_ltv")  # nothing to say about those


def test_reason_text_handles_missing():
    assert reasons.reason_text("orig_dti", 55.0) == "Debt-to-income ratio too high"
    assert reasons.reason_text("orig_dti", float("nan")) == "Income or debt not verified"
    assert reasons.reason_text("occupancy", "missing") == "Occupancy not reported"


def test_ltv_bands_and_lgd_fallback():
    assert list(expected_loss.ltv_band(pd.Series([80.0, 80.5, 90.0, 95.0, np.nan]))) == [
        "<=80", "80-90", "80-90", ">90", "<=80"]
    d = pd.DataFrame({
        "ltv_band": ["<=80"] * 40 + [">90"] * 2,
        "has_mi": ["no MI"] * 40 + ["MI"] * 2,
        "judicial": ["judicial"] * 42,
        "loss": [10.0] * 40 + [90.0] * 2,
        "ead": [100.0] * 42,
    })
    seg, band, overall = expected_loss.fit_lgd(d)
    big = seg[seg.ltv_band == "<=80"].iloc[0]
    thin = seg[seg.ltv_band == ">90"].iloc[0]
    assert big.lgd_used == pytest.approx(0.10)  # enough defaults: own estimate
    assert thin.lgd_used == pytest.approx(band[">90"])  # thin: falls back to band
    new = pd.DataFrame({"ltv_band": ["80-90"], "has_mi": ["MI"], "judicial": ["judicial"]})
    assert expected_loss.apply_lgd(new, seg, band, overall)[0] == pytest.approx(overall)


def test_house_price_growth_uses_zip3_then_state_never_mixes():
    from mcr import hpi
    q = hpi.qindex(2007, 1)
    zip_hpi = pd.Series({("750", q): 200.0, ("750", q + 8): 180.0,  # complete ZIP3 path: -10%
                         ("751", q): 300.0})                        # ZIP3 missing the end quarter
    state_hpi = pd.Series({("TX", q): 100.0, ("TX", q + 8): 105.0})  # +5%
    zip_hpi.index.names, state_hpi.index.names = ["zip3", "q"], ["state", "q"]
    g = hpi.growth(zip_hpi, state_hpi, ["750", "751", "999"], ["TX", "TX", "TX"],
                   [q, q, q], [q + 8, q + 8, q + 8])
    assert g == pytest.approx([-0.10, 0.05, 0.05])  # 751 must not mix 300 (ZIP) with 105 (state)


def test_house_price_models_move_the_right_way():
    from mcr import house_prices as hp
    rng = np.random.default_rng(3)
    n = 200_000
    base = rng.uniform(0.002, 0.03, n)
    hpa = rng.uniform(-0.3, 0.4, n)
    true = 1 / (1 + np.exp(-(np.log(base / (1 - base)) - 2 * hpa + 3 * np.maximum(0, -hpa))))
    y = (rng.random(n) < true).astype(int)
    m = hp.HousePricePD.fit(base, hpa, y)
    p = m.predict(np.full(3, 0.01), np.array([0.2, 0.0, -0.2]))
    assert p[0] < p[1] < p[2]
    assert p[2] / p[1] > p[1] / p[0]  # declines hurt more than rises help

    ltv = rng.uniform(50, 97, 20_000)
    h = rng.uniform(-0.3, 0.3, 20_000)
    mtm = ltv / 100 / (1 + h)
    lgd = np.clip(0.02 + 0.6 * np.maximum(0, mtm - 0.7) + rng.normal(0, 0.03, mtm.size), 0, 1)
    lm = hp.HousePriceLGD.fit(hp.lgd_design(ltv, np.zeros(ltv.size), np.zeros(ltv.size), h), lgd,
                              np.ones(ltv.size))
    pred = lm.predict(hp.lgd_design([80, 80, 80], [0, 0, 0], [0, 0, 0], [0.2, 0.0, -0.25]))
    assert pred[0] < pred[1] < pred[2]
