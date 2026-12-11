import numpy as np
import pandas as pd
import pytest

from mcr.fairlending import approval_table
from mcr.monitoring import decile_edges, psi


def test_psi_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(700, 50, 100_000)
    e = decile_edges(ref)
    assert psi(ref, rng.normal(700, 50, 50_000), e) < 0.01
    small, big = psi(ref, rng.normal(710, 50, 50_000), e), psi(ref, rng.normal(750, 50, 50_000), e)
    assert 0.01 < small < big
    assert big > 0.25


def test_psi_matches_hand_calculation():
    edges = np.array([-np.inf, 0.5, np.inf])
    ref = np.array([0] * 50 + [1] * 50, dtype=float)
    new = np.array([0] * 20 + [1] * 80, dtype=float)
    expected = (0.2 - 0.5) * np.log(0.2 / 0.5) + (0.8 - 0.5) * np.log(0.8 / 0.5)
    assert psi(ref, new, edges) == pytest.approx(expected, rel=1e-3)


def test_psi_discrete_and_missing_bins():
    e = decile_edges(np.array([1, 1, 2, 2, 2, 3], dtype=float))
    assert len(e) == 4  # one bin per value
    ref = np.array([1, 2, np.nan, 2], dtype=float)
    assert psi(ref, ref, e) == pytest.approx(0.0, abs=1e-9)
    assert psi(ref, np.array([np.nan] * 4), e) > 1  # everything missing is a big shift


def test_adverse_impact_ratio():
    df = pd.DataFrame({
        "g": ["A"] * 100 + ["B"] * 100,
        "score": np.r_[np.arange(100), np.arange(100) - 20],  # B scores 20 points lower
        "default_24m": np.r_[[0, 1] * 50, [0, 1] * 50],
        "pd_cal": np.full(200, 0.5),
    })
    t = approval_table(df, "g", "score", cutoff=9.5, reference="A")
    assert t.loc["A", "approval_rate"] == pytest.approx(0.90)
    assert t.loc["B", "approval_rate"] == pytest.approx(0.70)
    assert t.loc["B", "air_vs_reference"] == pytest.approx(0.70 / 0.90)
    assert t.loc["A", "air_vs_reference"] == pytest.approx(1.0)
