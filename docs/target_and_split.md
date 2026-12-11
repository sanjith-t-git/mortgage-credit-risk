# Default definition and out-of-time split

Code: `src/mcr/target.py`. Tests: `tests/test_target.py`. Output: `data/parquet/model/loans.parquet`, one row per loan.

## Default definition

A loan **defaults** if, within **24 months of its first payment date**, it either:

1. is **90 or more days delinquent** (status 03+) or **REO-acquired** (status RA), in a month that is *not* flagged as disaster-related delinquency or forbearance; or
2. ends through a **credit event**: zero balance code 02 (third-party sale), 03 (short sale or charge-off), 09 (REO disposition) or 15 (non-performing note sale).

**Why these choices:**
- **90+ days:** this matches the Basel II/III "unlikely to pay or 90 days past due" standard and the agencies' serious-delinquency measure. 60 days catches too many borrowers who cure. Waiting for foreclosure would lag by a year or more.
- **24-month window:** this is long enough to capture early credit failures, which reflect underwriting quality, the thing a scorecard is meant to rank. It's short enough that loans originated through mid-2024 have a complete window by the June 2026 data cutoff. The trade-off is that it understates *lifetime* losses for crisis vintages: many 2005–2006 loans defaulted in years 3–5. Lifetime loss belongs to the CECL step, not to this scoring target.
- **Forbearance and disaster months don't count:** during COVID, missed payments under a forbearance plan were reported as delinquent but weren't credit failures. A loan still counts if it goes 90+ days delinquent outside relief, or ends in a credit event. A second column, `default_24m_incl_relief`, keeps the all-delinquency version for comparison.

**Which loans are modeled:**
| Outcome | Meaning | Modeled? |
|---|---|---|
| `default` | meets the definition above | yes, target = 1 |
| `performing` | full 24-month window observed, no default | yes, target = 0 |
| `prepaid` | paid off inside the window without defaulting | yes, target = 0 |
| `censored` | the 24-month window runs past June 2026 | no, applied to *every* such loan, including early defaults, so recent years aren't biased upward |
| `repurchased` | bought back by the seller (code 96) inside the window | no, outcome unknown |
| `no_performance` | no monthly records in the window | no |

Sentinel values ("not available" codes 9999, 999, 99, 9) become missing. DTI is missing for 29–35% of 2010–2013 loans, mostly HARP refinances that weren't re-underwritten. The model must handle that explicitly, not drop those loans.

## Out-of-time split

| Split | Origination years | Modeled loans | Default rate | Purpose |
|---|---|---|---|---|
| Train | 1999–2004 | 296,956 | 0.95% | fit both models |
| Validation | 2005 | 49,327 | 1.07% | tuning, calibration, cut-offs |
| Test: crisis | 2006–2008 | 149,426 | 3.62% | defaults during 2007–2009 |
| Test: normal | 2009–2017 | 444,724 | 0.57% | post-crisis underwriting |
| Test: COVID | 2018–2020 | 149,600 | 0.52% | windows cover 2020–2021 |
| Test: recent | 2021–2024 | 170,177 | 1.16% | rising rates and higher DTI |

Loans are split by origination year, never at random. A random split would leak each year's economic conditions into the test set and make the model look better than it would be when deployed.

![Default rate by origination year](../reports/default_rate_by_vintage.png)

## What the data already shows

- **The crisis is far outside the training range.** The 2007 cohort defaulted at 4.9% within 24 months, about 5x the training average. The test is whether the model still *ranks* risk correctly when the level shifts. A well-calibrated level in 2007 can't come from 1999–2004 data alone.
- **COVID changes the picture depending on how forbearance is treated.** Counting every 90+ month, the 2019 cohort's rate is 4.6%. Excluding months in forbearance or disaster relief, it's 0.5%. Most COVID delinquency was relief, not credit failure.
- **Recent years are drifting upward.** 2022–2024 loans default at 1.4–1.5%, above any pre-crisis training year except 2000. The 2023–2024 loans also have the highest average DTI in the data (about 38%). This is the kind of shift the monitoring step should catch.
- **Pre-2009 loans were riskier on paper too.** Average FICO was 716–742 before 2009 and 745–760 after, which is a large shift in the population. This matters for PSI.

Full table: `reports/default_rate_by_vintage.csv`.
