# Model development document: 24-month mortgage probability of default

*Format follows the structure supervisors expect under SR 11-7 / OCC 2011-12 (model risk management). This is a portfolio project on public data, not a model in production use.*

| | |
|---|---|
| Model | Residential mortgage PD scorecard (champion) with a LightGBM challenger |
| Output | Probability that a loan defaults within 24 months of first payment; scorecard points; reason codes |
| Intended uses | Portfolio risk ranking, expected-loss and reserve inputs (CECL-style), monitoring. A decision-time variant (without rate spread) for underwriting. |
| Not intended for | Pricing individual loans without overlays; stress-period loss levels without scenario adjustment; non-conforming, adjustable-rate or non-US loans |
| Data | Freddie Mac Single-Family Loan-Level Dataset, sample files, originations 1999 Q1 – 2026 Q2, performance through June 2026 |
| Development sample | 296,956 loans originated 1999–2004 (2,812 defaults); validation 49,327 loans from 2005 |
| Code | `src/mcr/`, reproducible with `make all` (deterministic) |

## 1. Purpose and business context

A lender or investor holding mortgages needs (a) a ranking of default risk at origination, (b) PD levels to feed expected loss and reserves, and (c) explanations for adverse action. The model provides all three, from origination-time loan attributes only.

## 2. Data

- **Source and lineage:** raw pipe-delimited files → typed Parquet (lossless). Each year is verified: row counts, per-column non-empty counts, a balance checksum and a loan-ID join. Raw text is deleted only after every check passes (`src/mcr/ingest.py`).
- **Default definition:** 90+ days delinquent, REO-acquired, or a credit-event termination (zero balance codes 02, 03, 09, 15) within 24 months of first payment. Delinquency during disaster or forbearance relief is excluded; an alternative flag includes it. This matches the Basel "90 days past due" convention.
- **Exclusions:** loans whose 24-month window extends past the data cutoff (censored, all outcomes, to avoid survivorship bias); seller repurchases (code 96); loans with no performance records. 1,260,210 loans are modeled.
- **Known data issues:** DTI is missing for about 30% of 2010–2013 loans (HARP refinances); kept as a separate bin. One 2008-file loan carries a 2009 loan ID; the ID-based vintage is used. Some fields exist only in later years and are excluded.

## 3. Methodology and design choices

| Choice | Reason | Alternative considered |
|---|---|---|
| Out-of-time split by origination year | Production use is always on future loans; a random split leaks economic conditions | Random split (rejected) |
| 24-month window | Captures underwriting-driven early defaults; loans through mid-2024 still have a complete window | 12 months (only 38% of these defaults; misses year-2 failures); lifetime (handled in expected loss) |
| WoE logistic scorecard as champion | Transparent, monotone, adverse-action ready, standard in US retail credit | LightGBM (kept as challenger) |
| Monotone constraints in LightGBM | Risk must move the expected way with FICO, LTV, CLTV, DTI and rate spread | Unconstrained (fails conceptual soundness review) |
| Rate *spread* to the same quarter's median rate, not the raw rate | Raw rate tracks market rates (about 8% in 2000, 3% in 2021) | Raw rate (rejected: era effect) |
| No geography inputs | Proxy risk for race and ethnicity under ECOA / Fair Housing Act | State, MSA or ZIP3 inputs (rejected) |
| IV ≥ 0.02 and sign checks | Standard screens. Dropped: loan purpose, occupancy, first-time buyer, number of units | |
| Platt recalibration on 2005 | Two parameters, stable with about 530 validation defaults | Isotonic (similar result, more overfitting risk) |

**Final scorecard variables (11):** credit score, rate spread, LTV, CLTV, mortgage insurance, number of borrowers, term, DTI, channel, loan amount, property type. Points table: `reports/scorecard_points.csv`.

## 4. Performance

| Period | Default rate | Scorecard AUC / KS | LightGBM AUC / KS | Predicted / actual (scorecard, recalibrated) |
|---|---|---|---|---|
| Development 1999–2004 | 0.95% | 0.862 / 0.57 | 0.878 / 0.60 | 1.25 |
| Validation 2005 | 1.07% | 0.817 / 0.50 | 0.821 / 0.51 | 1.00 |
| Crisis 2006–2008 | 3.62% | 0.782 / 0.43 | 0.805 / 0.46 | **0.31** |
| Normal 2009–2017 | 0.57% | 0.823 / 0.50 | 0.831 / 0.51 | 0.90 |
| COVID 2018–2020 | 0.52% | 0.732 / 0.36 | 0.738 / 0.36 | 1.01 |
| Recent 2021–2024 | 1.16% | 0.791 / 0.44 | 0.807 / 0.47 | **0.45** |

**Assessment:** ranking is robust out of time, including in the crisis. The PD level is not robust to regime changes: it underestimates by about 3x in the crisis and about 2x for 2021–2024. LightGBM's gain (0.005–0.023 AUC) doesn't outweigh the scorecard's transparency for the champion role.

## 5. Outcomes analysis: expected loss

- **LGD:** 5.3% on 1999–2004 defaults vs 25.2% on 2006–2008 defaults. **EAD:** 98.1% of the original balance. **Lifetime multiplier:** 2.2x, from 2009–2012 loans.
- **24-month EL backtest without house prices:** close in the development years (0.04–0.07% predicted vs 0.02–0.06% actual). **About 25x too low for 2007 loans** (0.06% vs 1.45%) and 5–8x too low for 2009–2012.
- **House-price component** (FHFA index by 3-digit ZIP): a PD overlay on the 2-year local price change and an LGD model on mark-to-market LTV, both fit on 1999–2005 and post-crisis years with 2006–2008 held out. Given actual prices, the 2007 miss falls to about 4x (0.37% vs 1.45%). Crisis LGD is predicted at 20–23% vs 21–30% actual, crisis PD at 0.49 of actual (was 0.31), and crisis AUC rises from 0.782 to 0.815. Fitting on 1999–2004 alone fails (0.37 of actual), because those years had almost no price declines to learn from.
- **Illustrative CECL reserve, 2021–2024 book:** $60M (0.12% of balance), probability-weighted 60/30/10 across ZIP-level house price scenarios: long-run growth of 4.3% a year ($29M), half a 2007 replay ($90M) and a full 2007 replay ($161M).

## 6. Limitations and compensating controls

| Limitation | Impact | Control / recommendation |
|---|---|---|
| Development years contain no downturn | PD and LGD levels far too low in stress | House-price PD and LGD models fit on post-crisis data, plus scenarios; management overlay when monitoring triggers |
| House prices are the only macro driver | Given actual prices, crisis defaults are still about 2x underpredicted; the severe scenario is likely too mild | Add unemployment to the PD overlay; until then, a qualitative overlay on the severe scenario |
| Sample files (about 3% of loans) | Thin segments are noisy | Re-estimate on the full dataset (pipeline supports it via `config.yaml`) |
| Only approved, Freddie-purchased loans | No reject inference; fair lending tests are on approved loans only | Test on application data, including declines, before underwriting use |
| Rate spread is a lender pricing output | Can't be used as an adverse-action reason | Decision-time variant without it (AUC 0.808 vs 0.823 in normal years) |
| Number of borrowers may proxy marital status | Single-borrower AIR 0.91 | Documented less discriminatory alternative (AIR 0.99, AUC −0.016); decision with the fair lending committee |
| Less accurate in high-minority metros (predicted/actual 0.41 vs 0.54) | Reserves and pricing too low there; largest change on recalibration | Track by metro group; validate with BISG and tract-level data |

## 7. Ongoing monitoring plan

| Metric | Frequency | Watch / act thresholds |
|---|---|---|
| PSI on score and each input vs development sample | Quarterly, at booking | 0.10 / 0.25 |
| 12-month early read: predicted / actual | Quarterly, 1-year lag | below 0.80 / below 0.67 |
| 24-month calibration and AUC | Quarterly, 2-year lag | predicted/actual outside 0.8–1.25; AUC below 0.75 |
| **Whole-book 90+ delinquency rate by calendar month** | Monthly | rise of 25% over 6 months |
| House price index (national and top states) | Monthly | year-over-year decline |
| Adverse impact ratio by metro group and borrower count | Quarterly | below 0.90 review / below 0.80 escalate |

**Backtest of this plan:** booking-time PSI wouldn't have flagged the 2006–2007 loans (score PSI 0.01–0.02). Whole-book delinquency rose from 0.38% to 0.55% during 2007, 6–12 months before the lagged performance signals. The 25%-in-6-months trigger would have fired in December 2007, with one borderline earlier alarm after Hurricane Katrina in late 2005. That is why it's in the plan. For 2022–2024, input PSI (rate spread 0.37–0.58, DTI 0.34–0.54) crossed "act" at booking, and the performance reads confirmed it a year later. **Current status: recalibration or redevelopment is triggered for 2022+ loans.**

## 8. Change log

| Version | Change |
|---|---|
| 1.0 | Initial development: scorecard champion, LightGBM challenger, Platt recalibration on 2005, EL framework, monitoring and fair lending baseline |
| 1.1 | House prices added: FHFA ZIP3 index, PD overlay and mark-to-market LGD fit with the crisis held out; scenarios became house price paths (replacing crisis-ratio multipliers; weighted reserve $78M → $60M) |
