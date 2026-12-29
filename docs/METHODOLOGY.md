# Kiva Loans Microfinance Analytics: full methodology

> The detailed write-up behind the short [README](../README.md): method, every result, tests, and known limitations.

Funding-risk model on 671,205 Kiva microloans: which loans are at risk of not being funded, and does that risk fall hardest on the poorest regions? The model is chosen on a validation slice at the end of the training period; on an out-of-time test set of the 129,017 most recent loans, the chosen LightGBM reaches 0.374 PR-AUC on the at-risk minority class, explained with SHAP.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](#tech-stack)
[![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat)](#tech-stack)
[![tests](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml)

## Question

**Which loans are at risk of not getting fully funded, and does that risk fall hardest on the poorest regions?** This notebook analyzes 671k+ real microloans from Kiva's public dataset (Kaggle's "Data Science for Good: Kiva Crowdfunding"). It runs exploratory analysis, text mining of loan-use descriptions, and a geospatial join against a region-level poverty index, then builds a funding-risk classification model explained with SHAP, a days-to-fund regression, and a final synthesis flagging regions that are both poverty-deep and funding-at-risk. All findings are correlational, not causal; this is a single-snapshot dataset.

## Project Structure

```
Kiva-Loans-Microfinance-Analytics/
├── build_notebook.py                         # writes the notebook (edit this, not the .ipynb)
├── Kiva_Loans_Microfinance_Analytics.ipynb   # the guided notebook, run end to end
├── src/
│   ├── features.py                           # leakage guard, funding target, gender parsing
│   └── impact.py                             # funding-shortfall capture (section 3B)
├── tests/
│   ├── test_features.py                      # leakage guard, target, gender parsing; no dataset needed
│   ├── test_impact.py                        # shortfall arithmetic behind the business-impact table
│   └── test_readme_numbers.py                # numbers in the technical notes and README against the results
├── figs/
│   ├── geo_funding_vs_poverty.png            # Step 1.49 province map
│   ├── pr_curve.png                          # Step 2.15 precision-recall curve, at-risk class
│   ├── shap_summary.png                      # Step 3.4 SHAP summary plot
│   ├── shap_beeswarm.png                     # Step 3.5 SHAP direction
│   ├── calibration.png                       # Step 2.27 reliability diagram
│   └── shortfall_capture.png                 # Step 3.12 shortfall captured by risk ranking
├── outputs/
│   └── results.json                          # every headline number, with package versions and git commit
├── docs/METHODOLOGY.md                       # this file
├── .github/workflows/ci.yml                  # runs the tests on every push
├── conftest.py                               # puts src/ on sys.path for the tests
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

The notebook is generated: `build_notebook.py` writes it, so edit the builder, run
`python build_notebook.py`, then execute the notebook end to end so the outputs,
figures and results file match the code. It has three parts:
**1. Prepare Data** (1A import with a `wrangle` function per CSV file, 1B to 1E
exploration of the loans, the outcome, the text and poverty by place, 1F the
leakage guard and the date split), **2. Build Model** (2A baseline, 2B iterate on a
validation slice, 2C evaluate once on the test period, then over time, by segment,
by borrower group on the review list and for calibration, 2D a second model for days
to fund) and **3. Communicate Results** (3A SHAP drivers, 3B the province priority
list and business impact, 3C the results file), closing with the
answers, limitations and next steps. Each numbered step has one
instruction, a small code cell and its printed output. The notebook opens by inspecting the raw
files and cleaning them, with a table of what was found, what was done about it and why.

The logic the conclusions rest on lives in `src/features.py` and
`src/impact.py`, so the notebook and the test suite exercise the same code rather
than two copies that drift apart.

## Quick Start

1. Download the three source CSVs (see Dataset below) into `./data`.
2. `pip install -r requirements.txt`
3. `python -m pytest` to check the leakage guard and feature logic. This needs no data and takes a few seconds.
4. Rebuild and execute the notebook end to end (`python build_notebook.py`, then the command under Running it below). This overwrites the stored outputs with the new run's.
5. Sections 2A to 2C (funding-risk model) have the headline result, section 3A explains it with SHAP, and section 3B has the province-priority synthesis and business impact; `outputs/results.json` holds every headline number with the package versions and git commit of the run.

## Features

- **Exploratory analysis** across loan amount, sector, country, and borrower gender composition, then the outcome itself: the unfunded share by loan term, amount, repayment schedule, borrower group and sector, before any model (sections 1B and 1C).
- **Text mining** of the free-text `use` field via TF-IDF, producing coherent per-sector vocabulary (section 1D).
- **Geospatial join** against Kiva's region-level Multidimensional Poverty Index, with coverage reported and mis-keyed coordinates removed (section 1E).
- **Leakage-checked feature engineering**: outcome-dependent columns (`funded_time`, `disbursed_time`, `lender_count`, `funded_amount`) explicitly excluded because they aren't knowable at posting time (section 1F).
- **Censoring-aware target and out-of-time evaluation**: loans whose outcome was not yet known are excluded, and models are scored on loans posted after the training period (sections 1C and 1F).
- **Funding-risk classification** (Logistic Regression, Random Forest, LightGBM, and LightGBM with a time trend), chosen on a validation slice and evaluated on minority-class PR-AUC, because the majority-class number looks good regardless of whether the model works, with the full precision-recall curve (sections 2A to 2C).
- **SHAP ranking and direction**: mean |SHAP| ranking plus a beeswarm and banded SHAP values showing which way term and amount push the score (section 3A).
- **Performance by segment**: ROC-AUC, PR-AUC and lift within borrower groups, repayment schedules, sectors and countries (Step 2.20).
- **Calibration**: isotonic calibration on the validation slice, judged by Brier score and a reliability diagram on the test period (Steps 2.22 to 2.27).
- **Days-to-fund regression** on funded loans (section 2D).
- **Province-priority synthesis** combining funding-risk and poverty ranks into a relative priority index, checked against the actual unfunded share (section 3B).
- **Results file** with provenance, checked against the README by a test (section 3C).

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| ML | scikit-learn, LightGBM |
| Explainability | SHAP |
| Text mining | scikit-learn TF-IDF |
| Geospatial / visualization | Plotly, Kaleido, Matplotlib, Seaborn |
| Notebook | Jupyter, nbformat, nbclient |

## Dataset

Kaggle's "Data Science for Good: Kiva Crowdfunding" dataset: 671,205 real microloans
(`kiva_loans.csv`), joined against Kiva's region-level Multidimensional Poverty Index
(`kiva_mpi_region_locations.csv`). Not included in this repo (see `.gitignore`).
Download from:
https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding

## Methodology

- **EDA (section 1B):** loan amounts are right-skewed (median $500, mean $842, max
  $100,000); the three largest sectors are Agriculture (180,302 loans), Food (136,657),
  and Retail (124,494); the top countries by volume are the Philippines (160,441),
  Kenya (75,825), and El Salvador (39,875); borrower gender composition skews female
  (median 100% female borrowers per loan among loans with at least one parsed borrower).
- **Text mining (section 1D):** TF-IDF (30 terms, 1-2 grams, `min_df=50`) on the free-text
  `use` field shows the common vocabulary. This exploratory vocabulary is fitted on
  all loans and is not a model input; the model's term-presence flags are refitted
  on training loans only (Step 1.55). Per-sector vocabulary is coherent and
  non-degenerate (Agriculture -> farm/fertilizer/seeds,
  Food -> fish/rice/ingredients, Personal Use -> drinking/filter/solar/water).
- **Geospatial + MPI join (section 1E):** each loan's `country` + `region` is joined
  against Kiva's region-to-MPI lookup table. Coverage is low: only **7.6%** of loans
  matched (50,955 / 671,205), so every MPI-dependent result describes only that
  matched subset, not the full dataset (see Known Limitations). Before the join, 94
  of the 892 located regions are flagged as mis-keyed in the upstream file: a region
  whose latitude or longitude sits more than five robust standard deviations (and at
  least 10 degrees) from its country's median is dropped from the map, for example
  Brazil / Rondônia at -17.8, 31.0, which is in Zimbabwe. Their MPI values, which
  the model uses, are kept. The same file stores some names mis-encoded upstream
  ("Maranhðo", "Rondðnia" for Maranhão and Rondônia); the file is valid UTF-8, so
  this is a defect in the source, and the names are printed as stored.
- **Does funding risk fall hardest on the poorest regions? (Steps 1.42 and 1.43):** across the
  75 regions with at least 20 settled loans and a known MPI (48,590 loans, 7.5% of
  settled loans), the correlation between MPI and the share of loans fully funded is
  0.303 (Pearson) and 0.375 (Spearman). Both are positive: in this matched subset,
  poorer regions were funded slightly more often, not less. The correlation is
  ecological, so it does not show that poorer borrowers are favoured.
- **A wider test of question 2 (Steps 1.44 to 1.46):** loans name towns while the
  MPI is published by province, which is why the exact join reaches only 7.6%.
  Kiva's own link from loan regions to MPI provinces (`mpi_region` in
  `loan_themes_by_region.csv`, the most common link per loan region) gives 70.9% of
  loans a poverty score. Across 240 provinces in 47 countries with at least 20
  settled loans (70.6% of settled loans) the correlation with the share fully
  funded is weak, 0.081 (Pearson) and 0.121 (Spearman). By poverty fifth the share
  fully funded is 92.1%, 97.1%, 96.2%, 95.8% and 93.0% from least to most poor:
  higher risk at both ends, not concentrated on the poorest. Kiva assigned the
  link by nearest point, so a few regions land in a neighbouring province.
- **Censoring-aware target (Step 1.27):** the snapshot ends 2017-07-26 and Kiva
  loans fundraise for weeks, so a loan posted near that date with no `funded_time`
  is "not funded yet", not "not funded". The notebook prints the funded rate by
  posting age: 93.5% for loans posted more than 90 days before the snapshot, 89.3% at
  46 to 60 days, 74.0% at 31 to 45 days, 34.8% at 15 to 21 days and 16.4% in the
  final week. Loans posted within 60 days of the snapshot (26,122, or 3.9%) are
  excluded, leaving 645,083 loans with a settled outcome, 6.4% of them not funded.
- **Feature engineering with an explicit leakage check (Steps 1.50 to 1.52):** `funded_time`,
  `disbursed_time`, `lender_count`, and `funded_amount` are excluded because they can
  be filled in after posting and give away the result. The guard runs
  before and after one-hot encoding. The model matrix has 306 columns: posting-time
  loan and borrower fields, the MPI join with an `MPI_missing` flag, TF-IDF
  term-presence flags, and `months_since_start`, a time-trend column (months since
  the first loan in the data) used only by the time-trend candidate.
- **Time-based split, preprocessing fitted on earlier loans (Steps 1.53 to 1.57):** the
  earliest 80% of settled loans by posting date (516,066, up to 2016-10-27) form the
  training period and the most recent 20% (129,017) the test period. The training
  period is split again by date: a fit slice (412,853 loans, up to 2016-04-23) and a
  validation slice (103,213 loans). The TF-IDF vocabulary and the `MPI` and
  `pct_female` medians are fitted on the fit slice for model selection and on the
  whole training period for the final model.
- **Funding-risk model + SHAP (sections 2A to 2C and 3A):** Logistic Regression, Random Forest,
  LightGBM, and LightGBM with the time-trend column are fitted on the fit slice and
  compared on the validation slice by minority-class PR-AUC, since the notebook's
  actual question, which loans are at risk of *not* being funded, is about the
  minority class. The winner is refitted on the whole training period and scored
  once on the test period; the other candidates are refitted and scored for
  reference only. All use balanced class weights, so their outputs are ranking
  scores, not calibrated probabilities. The chosen model is explained with SHAP.
- **Days-to-fund regression (section 2D):** among settled loans that did get funded, a
  Random Forest regresses `days_to_fund = funded_time - posted_time` on the same
  posting-time features, with the same date cut-off separating train and test, and is
  compared with a naive forecast that gives every test loan the training-period
  median.
- **Outcome EDA (section 1C):** the settled-loan target is defined in `wrangle` (Step 1.14) and
  examined before any model. The unfunded share rises from 0.3% in the shortest-term
  sixth of loans (8 months or less) to 15.6% in the longest (over 18 months), and
  from 0.1% for loans of $225 or less to 14.6% above $1,250, against 6.4% overall.
  Bullet loans go unfunded 13.7% of the time and irregular schedules 2.2%; all-male
  loans 14.5%, all-female 3.9%; Housing (11.3%) and Transportation (10.1%) are the
  riskiest sectors. These are one-variable rates, not adjusted for each other.
- **Precision-recall curve and SHAP direction (Steps 2.15 and 3.6):** the at-risk
  class reaches 42.9% precision at 25% recall, 32.6% at 50% and 24.4% at 75%. Banded
  SHAP values show terms of 8 months or less adding +2.23 to the log-odds of funding
  and loans of $225 or less adding +2.39, while terms over 11 months and amounts over
  $975 pull the score down; the time trend pushes every test loan towards not
  funded, because a tree model holds it at its last training level.
- **Performance by segment (Step 2.20):** ROC-AUC is used to compare segments
  because PR-AUC and lift depend on each segment's unfunded share (lift can be at
  most 1 divided by that share). The model ranks worst where risk is highest: 0.850
  within all-male loans against 0.930 within all-female loans, 0.870 for bullet
  loans against 0.954 for irregular schedules, and 0.725 in Pakistan and 0.754 in
  Lebanon, the weakest countries.
- **Calibration (Steps 2.22 to 2.27):** the final model trained on the validation slice, so
  calibration uses the selection-stage version of the chosen model: isotonic
  regression maps its validation scores to outcomes and is applied to its test
  scores. Raw test scores averaged 5.0% (actual 4.6%, Brier 0.0345); calibrated
  scores averaged 7.8% (Brier 0.0371), because the validation slice had 9.6%
  unfunded. The final model, same specification trained to a later date, averages
  22.4% while ranking test loans almost identically (rank correlation 0.959): with a
  time trend, where training ends moves the score scale.
- **Synthesis (section 3B):** the chosen model's test-period scores are averaged by
  province, using the poverty score from Kiva's region link, for the 154 provinces in
  42 countries with at least 30 test loans. Because the scores are not calibrated,
  they are not multiplied by MPI. Each province gets a percentile rank on poverty
  (higher MPI ranks higher) and on funding risk (lower mean score ranks higher), and
  the relative priority index is the product of the two: 1 is the poorest and
  riskiest province in the table. The model's province ranking agrees with the actual
  unfunded share at a rank correlation of 0.674.

## Results

All figures are from the executed notebook and `outputs/results.json`, on the
out-of-time test set (129,017 loans posted after 2016-10-27, of which 5,957, or 4.6%,
were not funded). The validation slice had 9.6% not funded.

| Model | Validation PR-AUC, at-risk | Test PR-AUC, at-risk | Test PR-AUC, funded |
|---|---:|---:|---:|
| **LightGBM + time trend (chosen)** | **0.4902** | **0.3742** | 0.9958 |
| LightGBM | 0.4860 | 0.3859 | 0.9958 |
| Random Forest | 0.3951 | 0.2857 | 0.9941 |
| Logistic Regression | 0.3293 | 0.2366 | 0.9875 |

- **Funding-risk model:** LightGBM with the time-trend column is chosen on the
  validation slice, ahead of plain LightGBM by 0.004. On the test period it has
  PR-AUC 0.3742 and ROC-AUC 0.9196; at the default score threshold of 0.5 its
  precision on the at-risk class is 0.19 and its recall 0.86. Plain LightGBM scores
  0.3859 on the test period; the order of the two swaps between validation and test,
  so the difference between them is within the noise of one window. The published
  figure stays with the model chosen before the test set was scored. The
  majority-class PR-AUC sits close to its floor (0.954, the funded share of the test
  set) and is reported for completeness only.
- **MPI join coverage: 7.6%** (50,955 / 671,205 loans matched to a region-level MPI
  score). Across the 75 regions with at least 20 settled loans and a known MPI, the
  correlation between MPI and the share of loans fully funded is 0.303 (rank
  correlation 0.375).
- **Top SHAP drivers of funding risk** (chosen model, mean |SHAP value| on 1,000 test
  loans, in log-odds): `term_in_months` 1.552, `loan_amount` 1.341,
  `months_since_start` 0.675, `post_month` 0.392, `pct_female` 0.224, `n_female`
  0.188, `sector_Education` 0.160, `sector_Retail` 0.150, `country_Cambodia` 0.090,
  `sector_Arts` 0.076, `country_Kenya` 0.071, `sector_Food` 0.066.
- **Days-to-fund regression:** MAE 7.04 days against 8.08 days for the naive
  training-median forecast (10.2 days), R² = 0.248, on 604,019 settled funded loans
  (123,059 in the test period; mean days-to-fund 14.7, standard deviation 14.5).
  Scored out of time, the regression explains a quarter of the variance, so it gives
  a rough expected fundraising time rather than a forecast to plan around.
- **Business impact (section 3B):** the test period's loans fell $5,797,550 short of
  full funding. Reviewing loans riskiest first reaches 57.5% of that shortfall at 5% of
  loans, 75.9% at 10%, 92.9% at 20% and 97.7% at 30%; the loans flagged at the default
  threshold (26,388, or 20.5%) cover 93.2%.
- **Priority-provinces finding:** 154 provinces in 42 countries qualify (at least 30
  test loans with a linked poverty score). The highest relative priority index goes
  to Moyamba, Sierra Leone (MPI 0.569, index 0.90, 21.4% of 42 test loans unfunded),
  then Mopti, Mali (MPI 0.594, 22.6% of 239 unfunded), Bobonaro and Ermera in
  Timor-Leste (no unfunded test loans among 53 and 47) and Sikasso, Mali. The
  Timor-Leste entries show the list is a review queue rather than an allocation rule.
  (Superseded 2026-10-11: the earlier exact-join table of 57 regions, led by
  Timor-Leste / Viqueque and Baucau, Nigeria / Kaduna and Guatemala / Quiche, covered
  only the 7.6% of loans with an exact MPI match.)

## Known Limitations

**Censoring is handled, not eliminated.** Excluding loans posted within 60 days of
the snapshot removes the loans whose outcome was plainly unknown (the funded rate
recovers to 96.4% at 61 to 90 days). A few older loans may still have been
fundraising, so the at-risk class can hold a small residue of them.

**The leakage guard checks names, not meaning.** `assert_no_leakage` is a name check
over feature columns. It would not catch a renamed derived feature or a groupby
target encoding, and it never inspects the target definition, which is why the
censoring above had to be measured separately.

**The test period is one stretch of time.** Scoring on the latest 20% is the honest
form for a model that will score future loans, but it is a single out-of-time
window, and the validation slice before it had twice the unfunded share. The
walk-forward test (Step 2.17) retrains the chosen model before each of four later
windows of about 64,500 loans: at-risk PR-AUC runs from 0.394 to 0.503, between 4.8
and 14.3 times the random baseline, as the unfunded share falls from 8.3% to 2.9%.
The published 0.374 is at the cautious end. The model choice itself is still made
once, on one validation slice.

**Trend and season.** Under a time split, month of posting can stand in for a
platform-wide trend. The time-trend candidate gives the model that trend directly;
it ranks third in the SHAP table, behind term and amount, with posting month fourth.
A tree model cannot extrapolate the trend past the training period, so the column
can only hold the latest level steady for test loans.

**Scores are not probabilities, and calibration did not transfer.** Balanced class
weights move the scores towards 0.5, and with a time trend the score scale also
shifts with where training ends. Calibration learned on the validation slice
over-predicted the test period, where the unfunded share halved (Steps 2.22 to 2.27).
The scores rank loans and provinces, which is how they are used.

**Segment comparisons are noisy at the edges.** Segments with fewer than 50 unfunded
test loans are dropped, but those just above the bar still carry wide uncertainty,
and lift is not comparable across segments with different unfunded shares; ROC-AUC
is the comparison used.

**Days-to-fund is truncated in the test period.** Only loans funded by the snapshot
have a days-to-fund value, and the most recent loans had the least time to fund
slowly, so the test target is biased towards short fundraising times. The
regression and its baseline share that bias.

**94 region coordinates in the upstream file are wrong.** The rule in section 1E
removes them from the map; their MPI values, which come from the same rows, are
kept on the assumption that the coordinates rather than the poverty scores were
mis-keyed. Sierra Leone / Port Loko and Timor-Leste / Aileu are among the dropped
points.

**MPI join coverage sits at just 7.6%** (50,955 / 671,205 loans). Most loans
could not be matched to a region-level MPI score, most likely because
`kiva_loans.csv`'s free-text `region` field (entered inconsistently by field
partners) doesn't standardize against the MPI lookup table's `region` field
well enough for an exact string join. The results built on the exact join, the
Step 1.43 correlation and the `MPI` feature in the section 2B model, describe only
that small, non-random subset. Kiva's own region-to-province link raises coverage
to 70.9% and is used to re-test question 2, to draw the section 1E map and to build
the section 3B priority table; as a model input it was tested under a rule fixed
beforehand (adopt for a validation PR-AUC gain of at least 0.005) and rejected,
because validation PR-AUC fell from 0.4902 to 0.4880 (Step 2.9, decided before the test period was scored).

**The section 1E MPI correlation is an ecological one.** The 0.303 figure is
computed across 75 regions, between a region's MPI and its share of settled loans
fully funded. It says nothing about whether any individual poorer borrower is more
or less likely to be funded.

**Correlational, not causal**, throughout: nothing here establishes that any
feature *causes* funding success or delay. And the text mining is English-only:
TF-IDF was fit on the raw `use` field without language detection, so
non-English descriptions contribute noise to the term list.

## Running it

Requires: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `lightgbm`,
`shap`, `plotly` (with `kaleido` for static map export), and `jupyter`/`nbconvert`.

```bash
pip install -r requirements.txt

# the tests: no dataset, a few seconds
python -m pytest

# the notebook
jupyter nbconvert --to notebook --execute Kiva_Loans_Microfinance_Analytics.ipynb \
  --output Kiva_Loans_Microfinance_Analytics.ipynb --ExecutePreprocessor.timeout=3600
```

The tests take seconds and need nothing. The last recorded run of the notebook
took 22 minutes end to end and peaked at 5.3 GB of memory (both written to
`outputs/results.json`; an earlier run on a machine short of memory took 96 minutes),
most of it the 671,205-row loan table, the two encoded model matrices and the
scaled copy the logistic regression needs.

`kiva_loans.csv`, `kiva_mpi_region_locations.csv` and `loan_themes_by_region.csv`
(see Dataset above) go in `./data`; the notebook reads them with plain `pd.read_csv`
calls, so a missing file fails at the loading step with the path in the error.

## Tests

```bash
python -m pytest        # about 2 seconds
```

The tests do not re-check the model's score. They check the things whose failure
would leave the score looking perfectly reasonable:

| What is tested | Why it can break silently |
|---|---|
| **The leakage guard** (`assert_no_leakage`) | `funded_time`, `disbursed_time`, `lender_count` and `funded_amount` can all be filled in after a loan is posted. (`disbursed_time` is usually earlier, but a blank one nearly always means the loan fell short.) A model using them to predict funding is reading the answer off the back of the card, and the symptom is a *better* PR-AUC, not an error. Each leaky column is tested individually, so a newly added one cannot pass by hiding behind one already caught, and suffixed derivatives like `lender_count_log` are caught too, since one-hot encoding and binning rename columns. The guard runs twice in the notebook, before and after encoding. |
| **The funding target** (`mark_fully_funded`) | One line, and every figure in the project hangs off it. The test that matters is the overfunded loan: Kiva loans occasionally close slightly above the amount requested, and an equality test rather than `>=` would label those as failures. |
| **Borrower gender parsing** (`parse_gender_counts`) | `borrower_genders` is a comma-separated list because group loans are normal on Kiva, so the parsing has to count borrowers rather than rows. Missing values and unrecognised labels are counted as neither, not folded into one side, because the female share is a headline figure. A row that cannot be parsed gets `pct_female = NaN`, never 0, since 0 would assert an all-male loan and the model reads that column. |

A leaked column does not break a model; it improves the score, so nothing
downstream would flag it. The guard is therefore executed in the notebook, not
described in a comment.

Three more tests cover a bug this repo actually hit. The feature-name constants
were tuples at first, and pandas reads a tuple as one compound key, so
`df[POSTING_TIME_FEATURES]` raised `KeyError` with all fourteen names as the key
instead of selecting fourteen columns. The message looks like missing data rather
than a type mistake, and it surfaced part-way through a full notebook run. The
constants are lists now, and the three call sites that depend on that are each
tested: column selection, list concatenation for the model matrix, and
`pd.get_dummies(columns=...)`.

`tests/test_impact.py` checks the shortfall arithmetic behind the business-impact
table, and `tests/test_readme_numbers.py` checks every number quoted in
`docs/TECHNICAL_NOTES.md`, and the README's headline figures, against `outputs/results.json`, which the notebook writes at the end of
each run, so a stale README figure fails the build.

Every test builds its own small frame or reads the committed results file, so CI
runs them without the ~200MB of Kiva CSVs. The analysis itself stays a local step.

## Roadmap

- [x] EDA, text mining, geospatial/MPI join
- [x] Leakage-checked funding-risk model (LightGBM, SHAP)
- [x] Days-to-fund regression
- [x] Region-priority synthesis
- [x] Drop loans posted within 60 days of the snapshot and restate the PR-AUC
- [x] Fit imputation and TF-IDF on the training period only
- [x] Time-based train/test split
- [x] Remove mis-keyed MPI coordinates before mapping
- [x] Choose the model on a validation slice; write results.json with provenance
- [x] Walk-forward evaluation over four later windows
- [x] Improve MPI coverage beyond 7.6%: Kiva's region-to-province link reaches 70.9% (question 2 re-tested; rejected as a model input by the challenger rule)
- [ ] Language detection for non-English `use` text before TF-IDF

## License

MIT. See [`LICENSE`](../LICENSE).

## Credits

Author: **Alven Yuka**, CPA Finalist. Built on the [Kiva Loans / MPI dataset](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) (Kaggle).

