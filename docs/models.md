# Default models: scorecard and LightGBM

Code: `src/mcr/features.py`, `src/mcr/models.py`, `src/mcr/train.py`. Tests: `tests/test_models.py`.
Run: `python -m mcr.train && python -m mcr.report_models` (about 25 seconds, peak memory about 2 GB).

Both models are fit on **1999–2004 originations only** (296,956 loans, 2,812 defaults). The 2005 vintage is used for LightGBM early stopping, and later for calibration. Every year from 2006 on is out of time: the models never saw it.

## Features

Every feature is known on the day the loan is made: credit score, LTV, combined LTV, DTI, loan amount, **rate spread**, mortgage insurance coverage, number of units and of borrowers, occupancy, channel, purpose, property type, first-time buyer and term.

- **Rate spread** is the loan's rate minus the median rate of loans made in the same quarter with a similar term (often called "spread at origination"). The raw rate is left out, because its level tracks the market: about 8% in 2000 and 3% in 2021. A model trained on 1999–2004 would read every low-rate year as low risk. The spread keeps what the lender's pricing says about risk, without the era effect. It ranks second by information value.
- **Geography is left out on purpose** (state, MSA, ZIP3). It is a strong proxy for race and ethnicity, which ECOA/Reg B and the Fair Housing Act forbid using, directly or through close proxies. Geography is used later only to *test* for disparate impact.
- **Fields that exist only in later years are left out** (property valuation method, HARP flag, VantageScore, special programs), because in the training years they are constant or empty.
- **Missing values are kept as their own bin.** DTI is missing for about 30% of 2010–2013 loans (HARP refinances), and dropping them would bias the test.

## Model 1: logistic regression scorecard

The standard design for bank retail credit, because every point can be explained and audited.

1. **Binning** (optbinning). Each numeric variable is cut into up to 8 bins. The default rate must move one way across bins where economics says it should: down as FICO rises, up as LTV, CLTV, DTI and rate spread rise. Bins hold at least 1.5% of loans.
2. **Weight of evidence (WoE)** replaces each value with the log-odds of its bin. Variables with information value (IV) below 0.02 are dropped, the usual cut-off. That removed loan purpose (0.020), occupancy (0.015), first-time buyer (0.012) and number of units (0.001).
3. **Logistic regression** on the 11 WoE variables. All coefficients have the same sign, so every variable's points run the right way. The fit is set to drop and refit any variable whose sign flips, but none did.
4. **Points:** 600 points at good:bad odds of 20:1, and every 20 points doubles the odds. Full table: `reports/scorecard_points.csv`. Excerpt:

| Credit score bin | Loans in training | Default rate | Points |
|---|---|---|---|
| below 601 | 6,159 | 6.9% | 11 |
| 601–627 | 10,474 | 4.4% | 22 |
| 628–654 | 20,778 | 2.9% | 32 |
| 655–675 | 23,895 | 1.6% | 46 |
| 676–696 | 29,712 | 1.0% | 58 |
| 697–721 | 41,280 | 0.6% | 69 |
| 722–754 | 63,761 | 0.3% | 86 |
| 755 and up | 99,095 | 0.16% | 101 |
| missing | 1,802 | 1.9% | 42 |

Information value ranking (`reports/scorecard_iv.csv`): credit score 1.37, rate spread 0.54, LTV 0.49, CLTV 0.43, MI coverage 0.39, number of borrowers 0.25, term 0.23, DTI 0.14, channel 0.12, loan amount 0.10, property type 0.03.

## Model 2: LightGBM

A gradient-boosted tree model, as the challenger. It has the same features (categoricals native, missing values native) and **monotone constraints**: predicted risk can only fall as FICO rises, and only rise with LTV, CLTV, DTI and rate spread. That keeps it explainable and defensible in a credit setting, where a model that gives a higher score to a lower FICO wouldn't pass validation. Early stopping on 2005 kept 137 trees. A test checks that the constraints hold.

## Results (out of time)

| Period | Loans | Actual default rate | AUC scorecard | AUC LightGBM | KS scorecard | KS LightGBM |
|---|---|---|---|---|---|---|
| Train 1999–2004 | 296,956 | 0.95% | 0.862 | 0.878 | 0.57 | 0.60 |
| Validation 2005 | 49,327 | 1.07% | 0.817 | 0.821 | 0.50 | 0.51 |
| **Crisis 2006–2008** | 149,426 | 3.62% | 0.782 | 0.805 | 0.43 | 0.46 |
| Normal 2009–2017 | 444,724 | 0.57% | 0.823 | 0.831 | 0.50 | 0.51 |
| **COVID 2018–2020** | 149,600 | 0.52% | 0.732 | 0.738 | 0.36 | 0.36 |
| Recent 2021–2024 | 170,177 | 1.16% | 0.791 | 0.807 | 0.44 | 0.47 |

Full tables: `reports/model_metrics_by_split.csv`, `reports/model_metrics_by_vintage.csv`.

![Model performance by origination year](../reports/model_performance_by_vintage.png)

### What this shows

1. **Ranking held up through the 2008 crisis; the level did not.** Both models still ranked 2006–2008 loans well (AUC 0.78–0.81). But they predicted a 0.9–1.0% default rate against an actual 3.6%, and 4.9% for the 2007 cohort: a 4–5x underestimate. A model trained only on calm years can't know about a nationwide house-price collapse. This is why banks add macro overlays and stress scenarios on top of the PD model, rather than trusting it alone. Both come in the calibration and CECL steps.
2. **COVID broke ranking more than the crisis did.** AUC fell to about 0.70 for the 2019 and 2020 cohorts. Defaults in those windows came mostly from job loss in 2020, which origination data can't predict as well as it predicts underwriting weakness.
3. **LightGBM's edge is small and consistent.** It is 0.005–0.023 AUC higher in every period, with the largest edge in stress periods (+0.023 in the crisis, +0.016 recently). That's a real but modest gain. Many banks would keep the scorecard as the production model, for its transparency, and use LightGBM as a challenger and to point to missing interactions.
4. **Recent loans are drifting.** 2022–2024 loans default at 1.4–1.5% while both models predict 0.4–0.6%. Ranking is still decent (AUC 0.77–0.83), so the problem is level, not order: the population changed (higher DTI, higher rate spreads). The monitoring step will show when PSI would have flagged this.

### Notes for the fair lending review
- **Number of borrowers** has a high information value (0.25). It can act as a proxy for marital status, which ECOA protects. Banks usually keep it, as the agencies' own models do, but it should be tested and justified. This is flagged for the fair lending step.
- No protected attribute or geography is a model input.
