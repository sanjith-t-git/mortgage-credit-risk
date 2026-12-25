# Mortgage default risk model on Freddie Mac loan-level data

A credit risk model for fixed-rate US mortgages, built the way a bank's credit risk team would build one: a logistic regression scorecard and a gradient-boosting challenger, tested only on years the models never saw, then taken through calibration, adverse-action reason codes, CECL-style expected loss, drift monitoring and a fair lending review.

**[Open the live dashboard](https://sanjith-t-git.github.io/mortgage-credit-risk/)**

[![The live site: a street of pen-drawn buildings, one per year of Florida loans. In 2007 the model expected 14 of every 1,000 loans to default and 121 did, shown in red](docs/website.png)](https://sanjith-t-git.github.io/mortgage-credit-risk/)

**Data:** Freddie Mac Single-Family Loan-Level Dataset, sample files: 1,375,000 loans originated 1999 to mid-2026 (50,000 per year) and 76 million monthly payment records through June 2026.
**Stack:** Python, DuckDB on Parquet, optbinning, scikit-learn, LightGBM, public FHFA house price indexes and HMDA data from the CFPB API.

## Headline results

| Question | Answer |
|---|---|
| Does the model rank risk out of time? | Yes. Trained on 1999–2004 only, it reached AUC **0.82–0.83** on 2009–2017 loans and **0.78–0.81** in the 2008 crisis. |
| Does it get the *level* right in a crisis? | No. It predicted about 1% defaults for 2006–2008 loans against an actual **3.6%**, and recalibrating on 2005 only gets it to 0.31 of actual. |
| How wrong was expected loss in 2007? | **About 25x too low** without house prices: PD was 4x too low and loss severity 5x too low (5% in the training years vs 25% in the crisis). |
| Do house prices fix it? | **Mostly the severity, half the frequency.** Matching each loan to its local FHFA house price index and refitting PD and LGD *without* crisis data, then feeding the actual price path, cuts the 2007 miss to about 4x. Crisis loss severity is predicted at 20–23% (actual 21–30%), and crisis AUC rises from 0.78 to 0.82. The other half of crisis defaults came from things house prices don't capture, such as unemployment. |
| Would monitoring have caught it? | Not from new loans: score PSI stayed at 0.01–0.02 through 2007. Delinquency on the *existing* book rose about 45% during 2007, 6–12 months before origination-based signals. |
| Is the model drifting now? | Yes. 2022–2024 loans default at about 1.5% vs a predicted 0.6%. Rate-spread and DTI PSI were in the "act" zone (above 0.25) when those loans were booked. |
| CECL-style reserve for the 2021–2024 book | **$60M, or 0.12% of balance**, probability-weighted across three ZIP-level house price scenarios: long-run growth, half a 2007 replay, and a full 2007 replay (the baseline alone is $29M). |
| Fair lending | No approval gap across metro areas by Black or Hispanic applicant share (adverse impact ratio 1.02). Single borrowers' ratio is 0.91: dropping the variable fixes it but costs 0.016 AUC. |
| Better model? | LightGBM beats the scorecard by 0.005–0.023 AUC in every period, a modest gain that is largest in stress periods. |

![Default rate by origination year](reports/default_rate_by_vintage.png)

## The website

**See it live: https://sanjith-t-git.github.io/mortgage-credit-risk/**

`web/` is an interactive version, drawn like a pen sketch. Each building on the street is one year of loans, and each window is one loan in 1,000 that defaulted: black up to what the model expected, red above it. Pick any state, then score a loan of your own with the real scorecard. For Florida loans made in 2007, the model expected 14 defaults per 1,000 and 121 happened.

The scoring runs in the browser, and tests check it against the Python models. Only group totals are published.

```bash
make web                 # rebuild the site's data from the loan files
cd web && npm install
npm run dev              # or: npm run build, npm test
```

## How it was built

| Step | What | Details |
|---|---|---|
| 1. Data | Raw text → typed, lossless zstd Parquet, one year at a time. Each year passes row-count, per-column, balance-checksum and loan-ID checks before its raw text is deleted (8.3 GB → 524 MB). | `src/mcr/ingest.py` |
| 2. Target | **Default = 90+ days late or a credit-event ending (short sale, REO, note sale) within 24 months of first payment.** Months in COVID forbearance or disaster relief don't count. Loans whose window runs past the data cutoff are excluded, defaulted or not, so recent years aren't biased. | [docs/target_and_split.md](docs/target_and_split.md) |
| 3. Out-of-time split | Train 1999–2004, validate 2005, and test on the crisis (2006–2008), normal years (2009–2017), COVID (2018–2020) and recent years (2021–2024). Never a random split. | same |
| 4. Models | **Scorecard:** monotonic WoE bins, IV screening, sign-checked logistic regression, 600 points at 20:1 odds, 20 points to double the odds. **LightGBM:** monotone constraints on FICO, LTV, CLTV, DTI and rate spread. No geography, and rate *spread* rather than the rate level, which tracks the market. | [docs/models.md](docs/models.md) |
| 5. Calibration | Platt and isotonic recalibration on 2005, with reliability by period. | [docs/calibration_reasons_expected_loss.md](docs/calibration_reasons_expected_loss.md) |
| 6. Reason codes | Scorecard points below maximum and LightGBM tree SHAP, mapped to Reg B style reasons. | same |
| 7. Expected loss | PD × LGD × EAD, from Freddie's realized-loss fields. **House prices** (FHFA index by 3-digit ZIP, public): a PD overlay on the local 2-year price change, and LGD on mark-to-market LTV, both fit with the crisis held out. 24-month backtest by year with actual prices; reserve under house price scenarios; lifetime multiplier from a full post-crisis cycle. | same |
| 8. Monitoring | PSI on the score and inputs, plus 12- and 24-month calibration by origination quarter, with *when* each signal becomes knowable. | [docs/monitoring.md](docs/monitoring.md) |
| 9. Fair lending | Adverse impact ratios by metro-area applicant mix (HMDA 2023) and by number of borrowers, plus a less-discriminatory-alternative test. | [docs/fair_lending.md](docs/fair_lending.md) |
| Model document | Short SR 11-7 style development document: purpose, data, design, performance, limits, monitoring plan. | [MODEL_DOC.md](MODEL_DOC.md) |

![Model performance by origination year](reports/model_performance_by_vintage.png)

![Expected vs actual loss](reports/expected_loss_backtest.png)

## Run it

Needs Python 3.11 and macOS or Linux. On macOS, LightGBM needs OpenMP: `brew install libomp`.

1. **Get the data.** Freddie Mac requires a free account. Register at the [Single-Family Loan-Level Dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), sign in, open the **SFLLD Data** tab and download the files in the **Sample File** column (`sample_1999.zip` … `sample_2026.zip`; 8.3 GB once unzipped). Unzip each into `data/raw/sample_YYYY/` so it holds `sample_orig_YYYY.txt` and `sample_perf_YYYY.txt`. Don't download the "Full Standard Dataset" or `historical_data_YYYY.zip` files unless you have tens of GB free.
2. **Install and run:**
   ```bash
   make setup
   ```
   ```bash
   make all
   ```

`make all` converts the raw files (about 2 minutes, then deletes the raw text after checks), then rebuilds every table and chart in `reports/` and runs the 22 tests. After ingest, a full rebuild takes about 95 seconds on an Apple M2 with 8 GB of memory, peaking at about 2 GB. Results reproduce exactly: row order is fixed, and LightGBM runs in deterministic mode.

**Full dataset (optional).** The pipeline reads paths from `config.yaml`. To run on the full dataset (about 49.5 million loans in the standard dataset) from an external drive, download it there, set `raw_dir` and `parquet_dir` to that drive and `file_prefix: historical_data`, then run `make ingest target`. Ingest and target building stream through DuckDB with a 3 GB memory cap and stop if free disk falls below 10 GB. Model training would need a sample of the full table to fit in 8 GB of memory.

## Repository layout

```
config.yaml            paths, DuckDB memory limit, disk floor
Makefile               setup / all / test
src/mcr/
  schema.py            Freddie Mac file layout (July 2026 edition)
  ingest.py            raw text -> verified Parquet, disk guard
  target.py            default definition, outcomes, out-of-time split
  features.py          origination-time features (no leakage, no geography)
  models.py            scorecard and LightGBM, metrics
  train.py             fit, score every loan, metrics by period and year
  calibrate.py         Platt / isotonic on 2005, reliability
  reasons.py           adverse-action reason codes
  hpi.py               FHFA house price index by ZIP3 and state (public), cached
  house_prices.py      house-price PD overlay and mark-to-market LGD model
  expected_loss.py     LGD, EAD, lifetime multiplier, scenarios, backtest, reserve
  monitoring.py        PSI and calibration by origination quarter
  hmda.py              public HMDA data (CFPB API), cached
  fairlending.py       adverse impact ratios, less discriminatory alternative
  report_*.py          charts
  web_export.py        data for the website
web/                   the website, with tests against the Python models
tests/                 22 tests: ingest checks, target logic, scaling, monotonicity,
                       calibration, reason codes, LGD, house prices, PSI, adverse impact ratio
reports/               every result table (CSV) and chart (PNG)
docs/                  write-ups for each step
```

Loan-level data is not in this repository (`data/` is git-ignored), in line with Freddie Mac's terms of use. Only aggregate results are published.

## Limitations

- The **sample files** hold about 3% of the loans in Freddie Mac's standard dataset. Year-level results are stable (about 50,000 loans and roughly 190–2,450 defaults per year), but thin segments are noisy.
- Only **conforming, fixed-rate loans that Freddie Mac bought** are included. This is not the full mortgage market, and it shows nothing about declined applicants.
- **Expected loss and the scenarios are illustrative.** House prices are the only macro driver: unemployment isn't modeled, which is why the house-price model still explains only half of crisis defaults and the severe scenario is probably too mild.
- **The fair lending review uses proxies** (metro-area applicant mix, number of borrowers). It is not BISG and has no data on applicants who were turned down.

## License

The code is under the [MIT License](LICENSE). The loan data belongs to Freddie Mac and is not included.
