# Drift monitoring

Code: `src/mcr/monitoring.py`. Tests: `tests/test_monitoring_fairness.py`. Run: `python -m mcr.monitoring` (a few seconds).

The scorecard is monitored by **origination quarter** against the 1999–2004 development sample, as a model risk team would do for a model in production since 2005. Two kinds of signal arrive at very different times:

| Signal | What it measures | When it's known |
|---|---|---|
| **PSI** on the score and each input | has the population of new loans shifted? | the day loans are booked |
| **12-month early read** | defaults by month 12 vs what the model implies (38% of 24-month defaults happen by month 12 in development data) | about 1 year after the quarter |
| **24-month calibration** and AUC | predicted vs actual default rate on the real target | about 2 years after the quarter |

**PSI** = Σ (new% − reference%) × ln(new% / reference%) over the development deciles, with missing values as their own bin. Below 0.10 is stable, 0.10–0.25 means watch, and above 0.25 means act.

![PSI and calibration by origination quarter](../reports/monitoring_psi.png)

## When would each signal have fired?

| Origination quarter | Score PSI | DTI PSI | Rate spread PSI | 12-month read (pred/actual) | 24-month (pred/actual) |
|---|---|---|---|---|---|
| 2005Q3 | 0.01 | 0.05 | 0.06 | 1.11 | 1.08 |
| 2006Q1 | 0.02 | **0.12** | 0.05 | 0.88 | **0.72** |
| 2006Q4 | 0.02 | **0.12** | 0.02 | 0.89 | **0.50** |
| 2007Q3 | 0.02 | **0.14** | 0.08 | **0.40** | **0.24** |
| 2008Q3 | **0.10** | **0.14** | **0.10** | **0.16** | **0.17** |
| 2009Q1 | **0.78** | 0.04 | 0.09 | 0.95 | 0.64 |
| 2022Q2 | **0.16** | **0.45** | **0.58** | **0.59** | **0.41** |
| 2023Q4 | **0.21** | **0.57** | **0.43** | **0.39** | **0.39** |

Full table: `reports/monitoring_by_quarter.csv`. PSI by period and variable: `reports/monitoring_psi_by_period.csv`.

### Findings

1. **PSI on the score didn't see the 2008 crisis coming.** The score's distribution was flat (PSI 0.01–0.02) for every 2005–2007 quarter. The loans *looked* the same at origination; what changed was the economy they were about to live through. DTI drifted into the watch zone in 2006, a real but weak signal. Score PSI only jumped in 2008Q4–2009Q1, when underwriting *tightened* and FICO scores rose. That's a shift toward *safer* loans, which PSI reports as drift just the same, because it can't tell good drift from bad.
2. **Performance signals arrived too late to prevent anything.** The 24-month calibration for 2006Q1 loans (0.72, the model 1.4x too optimistic) was only knowable in mid-2008. The 12-month early read fired for 2007Q2–Q3 originations, knowable in the second half of 2008, a few months sooner. Monitoring by origination quarter is structurally late for a macro shock. Two cheap additions would have helped: delinquency on the *whole existing book* by calendar month, and a house-price index trigger. In this sample, the share of active loans 90+ days late rose from 0.38% in March 2007 to 0.55% by December 2007 (and 1.26% by December 2008), so it was visible 6–12 months before the origination-based signals. Both are recommended in the model document.
3. **Recent drift was caught at booking.** In 2022, as rates jumped, rate-spread PSI hit 0.37–0.58 and DTI PSI 0.34–0.54: both in the act zone when the loans were made. The early read confirmed it a year later (predicted/actual 0.59 for 2022Q2), and the 24-month read shows the model 2.5x too optimistic for 2022–2024 loans. This is the textbook case: a population shift flagged on inputs, then confirmed on performance, which should trigger recalibration or redevelopment.
4. **Some PSI alarms are false and need judgment.** Loan amount PSI averages 1.2–1.6 after 2018, because loan sizes grow with house prices and inflation, not because risk changed. In production this variable should be measured relative to the conforming loan limit, or its PSI should be read with that in mind. DTI's PSI of 0.57 in 2009–2017 is mostly HARP refinances with missing DTI, which is also explainable.
