# Fair lending review

Code: `src/mcr/fairlending.py`, `src/mcr/hmda.py`. Tests: `tests/test_monitoring_fairness.py`.
Run: `python -m mcr.hmda && python -m mcr.fairlending`. The HMDA download is about 860 small public API calls (no account), cached in `data/external/` (3.4 MB), and takes under a minute.

## The legal frame, briefly

- **ECOA / Regulation B** and the **Fair Housing Act** prohibit discrimination in credit on race, color, religion, national origin, sex, marital status, age and other bases.
- **Disparate treatment** means using a protected trait, or a close proxy, directly. The models use no protected attribute and **no geography** (state, MSA and ZIP3 are excluded on purpose).
- **Disparate impact** means a neutral rule that harms a protected group more, without business necessity or when a less discriminatory alternative would serve. This review tests for it.

## What can and can't be tested with this data

Freddie Mac's data has no race, ethnicity, sex, age or marital status. So:

1. **Marital status** uses a direct proxy, the number of borrowers on the loan, which is also a model input.
2. **Race and ethnicity** use a geographic proxy: each metro area's share of mortgage *applicants* who are Black or Hispanic, from public **HMDA 2023** data (CFPB data browser API).

**Limits, stated plainly:**
- **Selection bias.** Every loan here was approved and bought by Freddie Mac. The test shows how the model would treat *approved-quality* borrowers. Applicants who were turned away are invisible, and that is where the largest gaps are (see the context below).
- **Ecological fallacy.** A metro's applicant mix says nothing certain about any one borrower. Real fair lending testing uses BISG (Bayesian Improved Surname Geocoding, which estimates race from surname and census tract). It isn't possible here without names or addresses.
- **Coarse geography.** The data has metro areas and 3-digit ZIP codes, not census tracts. About 12% of 2021–2024 loans fall outside metro areas or don't match HMDA's metro list.
- **Illustrative decision rule.** The test "declines" the riskiest 10% of 2021–2024 loans by scorecard score. A lender's real cut-off and pricing rules would change the numbers.

The **adverse impact ratio (AIR)** is the approval rate of a group divided by the approval rate of the reference group. Below 0.80 (the "four-fifths rule") is the common flag for review, and above 0.90 is usually considered small.

## Context: where mortgage disparities show up (HMDA 2023, all US applications)

| Applicant group | Denial rate |
|---|---|
| White | 23.8% |
| Asian | 23.5% |
| Hispanic or Latino | 34.3% |
| Black or African American | 40.2% |

These are denied / (approved + denied) across all loan types and purposes. The API's two-filter limit means they can't be narrowed to conventional home-purchase loans. Black applicants were denied at 1.7x the rate of White applicants. That gap sits at the *application* stage, which this dataset can't see. Full table: `reports/hmda_2023_national_denial_rates.csv`.

## Result 1: race and ethnicity, by metro-area proxy

Metro areas are grouped by their share of Black or Hispanic applicants. The thirds are loan-weighted: up to 16.5%, 16.5–31.4%, and above 31.4%. The table covers 2021–2024 originations, with the riskiest 10% declined.

| Metro group | Loans | Approval rate | AIR | Actual default | Predicted / actual | AUC |
|---|---|---|---|---|---|---|
| Low share (reference) | 50,778 | 89.4% | 1.00 | 1.0% | 0.54 | 0.804 |
| Middle third | 49,355 | 92.0% | 1.03 | 1.0% | 0.46 | 0.792 |
| High share | 50,014 | 90.8% | **1.02** | 1.2% | **0.41** | 0.786 |
| Outside metros / unmatched | 20,030 | 84.5% | 0.95 | 1.8% | 0.40 | 0.765 |

Full tables: `reports/fairlending_area.csv` and `reports/fairlending_area_lda.csv`.

**Findings:**
- **No adverse impact in approvals.** Loans in high-minority metros were approved at the same rate as in low-minority metros (AIR 1.02). Removing number of borrowers doesn't change this.
- **The model is less accurate in high-minority metros, in the optimistic direction.** It under-predicts default more there (predicted/actual 0.41 vs 0.54) and ranks slightly less well (AUC 0.786 vs 0.804). Under-prediction doesn't hurt approval odds, but it matters elsewhere. Reserves and pricing for those areas would be too low, and if the model is recalibrated, those areas would see the largest PD increase. This should be watched in monitoring and checked again with tract-level data before any recalibration.
- **Rural and unmatched areas** have the lowest approval rate (AIR 0.95) and the highest actual default rate (1.8%). The gap follows real risk, not a protected trait, but it's worth tracking.

## Result 2: marital status, by number of borrowers

| Group | Loans | Approval rate | AIR | Actual default | Predicted / actual | AUC |
|---|---|---|---|---|---|---|
| 2+ borrowers (reference) | 76,380 | 94.9% | 1.00 | 0.7% | 0.48 | 0.820 |
| 1 borrower | 93,797 | 86.0% | **0.91** | 1.5% | 0.44 | 0.757 |

**Finding:** single borrowers are approved less often (AIR 0.91, above the 0.80 flag but not trivial), and they really do default at twice the rate. That is the business-necessity argument: a second borrower usually means a second income.

### Less discriminatory alternative: the same scorecard without number of borrowers

| | With number of borrowers | Without |
|---|---|---|
| AUC, 2021–2024 | 0.791 | 0.775 |
| AIR, single vs joint borrowers | 0.91 | **0.99** |
| Predicted default, 1 borrower vs 2+ | 0.7% vs 0.3% | 0.3% vs 0.3% |

Dropping the variable almost removes the approval gap, but costs 0.016 AUC. It also makes the model blind to a real 2x risk difference: single borrowers become *more* under-predicted (predicted/actual 0.21 vs 0.44). This is the classic trade-off between "fairness through unawareness" and accuracy. The decision belongs to the bank's fair lending committee, not the model developer. The developer's job is to document both options. If the variable stays, the bank needs a documented business justification and ongoing AIR monitoring.

## Recommendations

1. Keep geography out of the PD model (as now), and add metro-group and borrower-count AIR to quarterly monitoring.
2. Before production use, rerun with BISG on application data (including declined applicants) and tract-level geography.
3. Document the number-of-borrowers decision with both options above. The decision-time model also drops rate spread (see [calibration_reasons_expected_loss.md](calibration_reasons_expected_loss.md)).
4. Watch calibration in high-minority metro areas separately when recalibrating.
