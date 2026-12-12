"""House prices as the macro driver of PD and LGD.

Mortgage losses are driven by home equity. A borrower who still has equity can sell
instead of defaulting, and if they do default the house covers the loan. When prices
fall, both break down. The origination models can't see this, which is why they
missed the 2008 crisis. This module adds the FHFA house price index (by 3-digit ZIP)
as a conditional driver:

- PD overlay: logit(PD) = a + b1 * logit(scorecard PD) + b2 * HPA_8q + b3 * max(0, -HPA_8q)
  HPA_8q is the house price change in the loan's ZIP3 over the 8 quarters after
  origination (the 24-month default window). The extra term for declines lets risk
  rise faster when prices fall than it falls when they rise.
- LGD model: fractional logit of loss / balance at default on mark-to-market LTV
  (original LTV / (1 + HPA_12q)), with extra slope above 80% and 100%, plus mortgage
  insurance and judicial-foreclosure state. 12 quarters: defaults happen around month
  15 and take another year or more to resolve, so the house is sold around then.

Both are fit on non-crisis years only (1999-2005 and post-crisis vintages) and tested
on the 2006-2008 crisis, which they never see. Fitting on 1999-2004 alone does not work:
house prices rose almost everywhere in those years, so there were no declines to learn
from (that result is reported too).

Used with *realized* house prices, the models answer the backtest question "had we known
the house price path, would expected loss have been right?". Used with scenario paths,
they give the stress losses and the CECL-style reserve (see expected_loss.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mcr import hpi

PD_FIT_VINTAGES = list(range(1999, 2006)) + list(range(2009, 2018))
LGD_FIT_VINTAGES = list(range(1999, 2006)) + list(range(2009, 2015))  # later defaults not all resolved
PRE_CRISIS_ONLY = list(range(1999, 2005))


def add_hpa(df: pd.DataFrame, zip_hpi: pd.Series, state_hpi: pd.Series) -> pd.DataFrame:
    """Realized house price change in each loan's ZIP3 over 8 and 12 quarters from origination."""
    df = df.copy()
    q0 = hpi.qindex(df["vintage"], df["vintage_q"])
    df["hpa_8q"] = hpi.growth(zip_hpi, state_hpi, df["zip3"], df["state"], q0, q0 + 8)
    df["hpa_12q"] = hpi.growth(zip_hpi, state_hpi, df["zip3"], df["state"], q0, q0 + 12)
    return df


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def pd_design(pd_base, hpa_8q) -> np.ndarray:
    h = np.clip(np.asarray(hpa_8q, dtype=float), -0.5, 0.6)
    return np.column_stack([_logit(pd_base), h, np.maximum(0.0, -h)])


def lgd_design(orig_ltv, has_mi, judicial, hpa_12q) -> np.ndarray:
    ltv = np.nan_to_num(np.asarray(orig_ltv, dtype=float), nan=80.0) / 100
    mtm = np.clip(ltv / (1 + np.clip(np.asarray(hpa_12q, dtype=float), -0.6, 1.5)), 0.05, 2.5)
    return np.column_stack([mtm, np.maximum(0, mtm - 0.8), np.maximum(0, mtm - 1.0),
                            np.asarray(has_mi, dtype=float), np.asarray(judicial, dtype=float)])


@dataclass
class HousePricePD:
    model: LogisticRegression

    @classmethod
    def fit(cls, pd_base, hpa_8q, y) -> "HousePricePD":
        m = LogisticRegression(C=1e6, max_iter=5000).fit(pd_design(pd_base, hpa_8q), np.asarray(y))
        return cls(m)

    def predict(self, pd_base, hpa_8q) -> np.ndarray:
        return self.model.predict_proba(pd_design(pd_base, hpa_8q))[:, 1]

    def coefficients(self) -> dict:
        names = ["logit_scorecard_pd", "hpa_8q", "hpa_8q_decline"]
        return {"intercept": float(self.model.intercept_[0]), **dict(zip(names, self.model.coef_[0]))}


@dataclass
class HousePriceLGD:
    model: LogisticRegression

    @classmethod
    def fit(cls, X: np.ndarray, lgd, ead) -> "HousePriceLGD":
        """Fractional logit, dollar-weighted: each default enters twice, as a 'loss' row with
        weight lgd * ead and a 'recovery' row with weight (1 - lgd) * ead."""
        lgd = np.clip(np.asarray(lgd, dtype=float), 0, 1)
        w = np.asarray(ead, dtype=float)
        w = w / w.mean()
        Xd = np.vstack([X, X])
        yd = np.r_[np.ones(len(X)), np.zeros(len(X))]
        wd = np.r_[lgd * w, (1 - lgd) * w]
        keep = wd > 0
        m = LogisticRegression(C=1e6, max_iter=5000).fit(Xd[keep], yd[keep], sample_weight=wd[keep])
        return cls(m)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def coefficients(self) -> dict:
        names = ["mtm_ltv", "mtm_ltv_over_80", "mtm_ltv_over_100", "has_mi", "judicial"]
        return {"intercept": float(self.model.intercept_[0]), **dict(zip(names, self.model.coef_[0]))}
