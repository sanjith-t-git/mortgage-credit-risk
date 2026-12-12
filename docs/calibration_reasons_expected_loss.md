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

## 3. Expected loss, CECL style, with house prices

**EL = PD × LGD × EAD.** This is an illustration of the mechanics, not a production CECL model. Real CECL forecasts several macro variables over a reasonable and supportable period, then reverts to history. Here house prices are the one macro driver, because home equity is what drives mortgage losses. Unemployment is not modeled.

Code: `src/mcr/expected_loss.py`, `src/mcr/house_prices.py`, `src/mcr/hpi.py`.

### House price data

The FHFA all-transactions house price index is public and needs no account. It comes quarterly by 3-digit ZIP from 1995 and by state from 1975, downloaded and cached by `mcr.hpi`. Freddie Mac loans carry the same 3-digit ZIP, so each loan gets the house price path where the property is. The state index fills in when a ZIP3 series is missing, and a price change is always measured within one index, never across the two.

House prices explain the crisis pattern clearly. For 2006–2008 loans, the 24-month default rate was 8.0% where local prices fell more than 20% in the two years after origination, against 2.0% where they rose 0–5%. The scorecard predicted about 1% for both.

### Components

| Component | How it's estimated | Value |
|---|---|---|
| PD, without house prices | scorecard, Platt-recalibrated on 2005 | per loan |
| **PD with house prices** | logistic overlay: logit(PD) = 0.31 + 1.03 · logit(scorecard PD) − 2.51 · HPA₈ + 0.55 · max(0, −HPA₈), where HPA₈ is the ZIP3 price change over the 2 years after origination. Declines add risk faster than rises remove it. | per loan |
| LGD, without house prices | realized loss / balance at default, for 1999–2004 loans that defaulted within 24 months. Dollar-weighted by LTV band × mortgage insurance × judicial-foreclosure state. Cures count as zero loss. | 5.3% overall (`reports/lgd_segments.csv`) |
| **LGD with house prices** | fractional logit on mark-to-market LTV (original LTV / (1 + 3-year ZIP3 price change)), with extra slope pieces above 80% and 100%, plus mortgage insurance and judicial state. Dollar-weighted. | at 80% original LTV: 8% if prices rise 15%, 16% if flat, 27% if they fall 20% |
| EAD | balance at default / original balance | 98.1% |
| Lifetime multiplier | lifetime loss / loss from 24-month defaults, on the 2009–2012 vintages (a full post-crisis cycle; 9% of those loans still active) | 2.2x |

**Both house-price models are fit without the crisis.** They use 1999–2005 and post-crisis vintages (PD: 2009–2017; LGD: 2009–2014, whose defaults are resolved), and 2006–2008 is held out as the test. The design tested first, fitting on 1999–2004 only, failed: prices rose almost everywhere in those years (under 2% of loans saw any decline), so the model learned only a mild slope (−1.8, no extra effect for declines) and still predicted 37% of the crisis default rate. You can't learn how borrowers respond to a price collapse from years without one. That is a real constraint banks face. They solve it with long histories and regulator-set scenarios, and here with post-crisis data.

### Backtest: 24-month expected loss vs actual, by origination year

The house-price models are fed the house prices that actually happened. That answers: "had we known the house price path, would expected loss have been right?"

![Expected vs actual loss](../reports/expected_loss_backtest.png)

| Years | Expected loss, no house prices | Expected loss, with actual house prices | Actual loss from 24-month defaults |
|---|---|---|---|
| 1999–2004 | 0.04–0.07% | 0.03–0.07% | 0.02–0.06% |
| 2006 | 0.06% | 0.27% | 0.60% |
| **2007** | **0.06%** | **0.37%** | **1.45%** |
| 2008 | 0.04% | 0.21% | 0.93% |
| 2009–2012 | 0.02% | 0.05–0.07% | 0.09–0.14% |
| 2015–2019 | 0.02% | 0.01–0.03% | 0.00–0.02% (15–37% of defaults still unresolved for 2016–2019) |

| Crisis 2006–2008 | No house prices | With actual house prices |
|---|---|---|
| Predicted / actual default rate | 0.31 | 0.49 |
| AUC | 0.782 | 0.815 |
| LGD (actual 21–30% by year) | 5.4–5.7% | 20–23% |

**Findings:**
1. **House prices close most of the severity gap and part of the frequency gap.** The 2007 miss shrinks from about 25x to about 4x. Loss severity is almost fully explained: crisis LGD comes out at 20–23% against an actual 21–30%, instead of 5%. Default frequency is about half explained.
2. **The other half of the crisis wasn't house prices.** Given the actual price path, the model still predicts only half of crisis defaults. The rest is what this data can't see: unemployment, which peaked at 10% in 2009; risk layering that FICO and LTV miss (low-documentation loans, second liens added after origination); and lenders' loosened standards in 2006–2007. Unemployment is the next driver to add.
3. **Post-crisis losses are now explained.** 2009–2012 loss severity of 17–20% is predicted at 17–20%, because prices kept falling for those loans. The no-house-price model predicted 4–5.5%.
4. **House prices don't explain the 2022–2024 drift.** Prices rose 7–11% over those loans' first two years, so the house-price model predicts 0.5% defaults against an actual 1.4–1.5%. The cause is elsewhere. Monitoring flagged rate spread and DTI, and rising payment burdens after the 2022 rate shock are the likely driver.

### CECL reserve for the 2021–2024 book, by house price scenario

The scenarios are house price paths for every ZIP3, measured as at origination:
- **Baseline:** long-run growth everywhere, 4.3% a year (the median state's growth since 1995 in the FHFA index).
- **Severe:** a replay of 2007. Each ZIP3 moves as it did from 2007 Q1 to 2009 Q1 (2 years) and 2010 Q1 (3 years). Local dispersion is kept: Nevada falls 45% over 3 years, Florida, Arizona and California about 35%, while some states barely move.
- **Adverse:** half of the severe move in every ZIP3.

$51.7B of original balance in the sample (`reports/cecl_reserve_current_book.csv`):

| Scenario | Weight | House prices, 2 years / 3 years (balance-weighted) | 24-month PD | LGD | Lifetime reserve | Reserve, % of balance |
|---|---|---|---|---|---|---|
| Baseline | 60% | +8.8% / +13.5% | 0.51% | 6.4% | $29M | 0.06% |
| Adverse | 30% | −5.1% / −8.3% | 0.71% | 13.9% | $90M | 0.17% |
| Severe | 10% | −10.1% / −16.6% | 0.84% | 20.3% | $161M | 0.31% |
| **Probability-weighted** | | | | | **$60M** | **0.12%** |

**How to read it:**
- **The stress now comes from a stated, explainable cause**, a house price path, instead of multipliers measured on the crisis itself. The first version of this step scaled PD and LGD by crisis ratios (PD × 3.2, LGD × 4.8). That gave a larger severe reserve ($360M) and a weighted reserve of $78M, but it matched the crisis by construction and couldn't be tested.
- **The severe scenario is probably too mild.** The backtest shows the house-price model explains only about half of crisis defaults, so a 2007 replay through this model understates a 2007-like loss. A bank would add unemployment or a qualitative overlay. Applying the backtest's crisis shortfall (actual ÷ predicted defaults, about 2x) to the severe PD would roughly double the severe reserve.
- **The baseline is still too low for 2022–2024 loans,** which default at about 2.5x their calibrated PD for reasons house prices don't explain. Monitoring flags this, and it is the case for a model update.
