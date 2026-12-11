# Calibration, reason codes and expected loss

Code: `src/mcr/calibrate.py`, `src/mcr/reasons.py`, `src/mcr/expected_loss.py`. Tests: `tests/test_risk.py`.
Run after training: `python -m mcr.calibrate && python -m mcr.reasons && python -m mcr.expected_loss`. All three together take under a minute.

## 1. Calibration

AUC says whether the model *ranks* loans correctly. Calibration says whether a 2% PD really means 2 in 100 default. Reserves, pricing and capital all use the PD level, so calibration matters as much as ranking.

**Method.** Both models are recalibrated on the 2005 validation year only:
- **Platt scaling:** a 2-parameter logistic fit on the model's log-odds. It keeps the ranking and moves the level. This is the version used downstream.
- **Isotonic regression:** a free-form monotone fit, reported for comparison. It gave nearly the same level adjustment, with more risk of overfitting a single year (about 530 defaults).

**Expected / actual default rate, scorecard** (1.00 = perfect; below 1 = under-predicts):

| Period | Raw | Platt on 2005 |
|---|---|---|
| Validation 2005 | 0.77 | 1.00 |
| Normal 2009–2017 | 0.64 | 0.90 |
| COVID 2018–2020 | 0.71 | 1.01 |
| **Crisis 2006–2008** | 0.25 | **0.31** |
| **Recent 2021–2024** | 0.32 | **0.45** |

LightGBM behaves the same way: 0.33 in the crisis and 0.64 recently after recalibration. Full table: `reports/calibration_by_split.csv`.

![Calibration by risk decile](../reports/calibration_reliability.png)

**What it shows.** Recalibrating on the most recent year fixes the level for normal and COVID years. It can't fix a regime change: the crisis is still under-predicted 3x and recent years about 2x, in nearly every risk decile. The curves stay steep, so the ranking holds while the level is off. That is the case for (a) a management overlay or stress scenario in stressed periods, and (b) the drift monitoring in step 9, which should flag these periods before losses arrive.

## 2. Reason codes (adverse action)

When a lender declines or prices up an application, ECOA / Reg B requires stating the principal reasons. Two methods:

- **Scorecard, "points below maximum":** for each variable, reasons = the best points available minus the applicant's points. The largest shortfalls are the top reasons. This is the standard method at US lenders, and it's exact: the points add up to the score.
- **LightGBM, SHAP:** exact tree SHAP contributions to the log-odds (LightGBM's built-in `pred_contrib`). The variables pushing risk up the most are the top reasons.

Each variable maps to a plain-English reason, with a separate reason when the value was missing (for example "Income or debt not verified").

**Riskiest 5% of 2023 originations (2,565 loans), top reason:**

| Top reason | Scorecard | LightGBM |
|---|---|---|
| Credit score too low | 91% | 65% |
| Loan amount too high relative to property value | 0.2% | 20% |
| Loan priced above market rate | 8% | 12% |
| Single borrower on the loan | 0% | 4% |

The two models give the same top reason for 70% of these loans, and 77% of their top-4 reasons overlap. Examples: `reports/reason_code_examples.csv`.

**Two problems a compliance reviewer would raise, and how they're handled:**
1. **Rate spread is the lender's own pricing, not a fact about the applicant.** It can't be a reason on an adverse action notice. For a decision-time model it should be removed. A scorecard refit without it loses little ranking power: AUC 0.808 vs 0.823 in normal years, 0.765 vs 0.782 in the crisis, 0.724 vs 0.732 for COVID, and 0.793 vs 0.791 in recent years (`reports/scorecard_without_rate_spread.csv`). The version with rate spread stays the portfolio-risk model, used for reserves and monitoring, where pricing is a legitimate input.
2. **"Single borrower on the loan"** can stand in for marital status, which ECOA protects. It is rarely the *top* reason (4% of these high-risk loans for LightGBM), but it is among the top four reasons for 76% of them with the scorecard and 79% with LightGBM. This is taken to the fair lending review (step 10) to test for disparate impact and justify or remove the variable.

## 3. Expected loss, CECL style

**EL = PD × LGD × EAD.** This is an illustration of the mechanics, not a production CECL model. Real CECL forecasts house prices and unemployment over a reasonable and supportable period, then reverts to history. Here the scenarios are built from what the data showed in 2006–2008.

| Component | How it's estimated | Value |
|---|---|---|
| PD (24 months) | scorecard, Platt-recalibrated on 2005 | per loan |
| LGD | realized loss / balance at default, for 1999–2004 loans that defaulted within 24 months. Dollar-weighted by LTV band × mortgage insurance × judicial-foreclosure state. Cures count as zero loss. Segments with under 30 defaults use their LTV band. | 5.3% overall (`reports/lgd_segments.csv`) |
| EAD | balance at default / original balance | 98.1% |
| Lifetime multiplier | lifetime loss / loss from 24-month defaults, on the 2009–2012 vintages (a full post-crisis cycle; 9% of those loans still active) | 2.2x |
| Severe scenario | PD × 3.18 (crisis actual / predicted) and LGD × 4.76 (crisis LGD 25.2% / training 5.3%) | |
| Adverse scenario | geometric midpoint: PD × 1.78, LGD × 2.18 | |

The lifetime multiplier deliberately doesn't come from the 1999–2004 vintages: their "lifetime" runs through the 2007–2010 crisis, so using it and then applying a crisis scenario would count the crisis twice.

### Backtest: 24-month expected loss vs actual, by origination year

![Expected vs actual loss](../reports/expected_loss_backtest.png)

| Years | Expected loss, baseline | Actual loss from 24-month defaults |
|---|---|---|
| 1999–2004 (train) | 0.04–0.07% | 0.02–0.06% |
| 2007 | 0.06% | **1.45%** |
| 2009–2012 | 0.02% | 0.09–0.14% |
| 2015–2019 | 0.02% | 0.00–0.02% (15–37% of defaults still unresolved for 2016–2019) |

**Findings:**
1. **The baseline missed the crisis by about 25x.** That's the 4x PD miss times a 5x LGD miss. LGD fit on 1999–2004 defaults (5%) reflects a time of rising house prices, when most defaulted loans cured or sold near par. In the crisis, loss severity on these defaults was 25%. Frequency and severity move together in a downturn, which is exactly why PD × LGD stress testing exists.
2. **Even after the crisis, LGD stayed high for years.** 2009–2012 loans lost 5–8x the baseline. House prices were still falling, and foreclosure timelines in judicial states stretched to years. A severity model tied to house prices and foreclosure timelines would fix much of this. It's a natural extension.
3. **The severe scenario matches the crisis average by construction**, since its multipliers were measured there. After the crisis it over-reserves: about 2–3x for 2009–2012 and 10x or more from 2014 on. This is the CECL trade-off: weighting toward stress protects against a 2008, and costs capital in a calm decade.

### CECL reserve for the 2021–2024 book

$51.7B of original balance in the sample (`reports/cecl_reserve_current_book.csv`):

| Scenario | Weight | 24-month PD | LGD | Lifetime reserve | Reserve, % of balance |
|---|---|---|---|---|---|
| Baseline | 60% | 0.53% | 5.1% | $24M | 0.05% |
| Adverse | 30% | 0.94% | 11.2% | $93M | 0.18% |
| Severe | 10% | 1.67% | 24.3% | $360M | 0.70% |
| **Probability-weighted** | | | | **$78M** | **0.15%** |

The weighted reserve is about 3x the baseline, and most of it comes from the stress scenarios. The 2023–2024 loans are defaulting at about 2.5x their calibrated PD, so the baseline is probably too low. That is the case for the monitoring step and for a model update.
