# Kiva Microloan Funding Risk

A model that flags, on the day a microloan is posted on Kiva, the loans most likely to go unfunded, so a platform's partner-support team or an impact funder knows where to look first.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](#how-to-run)
[![tests](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml)

![Chart of the share of the funding shortfall reached as more of the riskiest loans are reviewed: 58% at 5% of loans, 76% at 10%, 93% at 20%](figs/shortfall_capture.png)

## What this project does

Kiva is a crowdfunding site for microloans. A field partner in a developing country posts a small loan for a
borrower, say a farmer who needs money for seed, and members of the public chip in a few dollars each until the
loan is funded. Some loans never reach their target. I call those "unfunded": the loan closed with less money
raised than it asked for. The borrower may then miss a planting season, and the field partner has to cover the gap
or cancel. A platform or impact funder can help a few loans (feature them, add matching funds, talk to the partner
about the terms) but not all of them. What I built gives them a ranked list on posting day, and the four questions
below test whether that list is worth using.

The ranking is for whoever decides, each day, which new loans get that help: a platform's partner-support team or an
impact funder's matching-fund desk. They cannot look at every loan, so they work down the list from the riskiest end
as far as their time allows. A loan they skip that then falls short costs a borrower money; a loan they review that
would have been funded anyway costs only their time.

The data is the public Kiva dataset on Kaggle: 671,205 loans posted up to 26 Jul 2017. Details are in "Data". You can
read the whole analysis, outputs included, in the notebook:
[open it in nbviewer](https://nbviewer.org/github/alvenyuka/Kiva-Loans-Microfinance-Analytics/blob/main/Kiva_Loans_Microfinance_Analytics.ipynb).

## The questions and what I found

I trained on the earlier loans and scored the most recent 129,017, which I kept out of training and out of the
choice of model. All figures are in `outputs/results.json`.

**1. Can we tell on the day a loan is posted whether it will fall short?** Partly: about eight times better than a
random ranking. Only 4.6% of test loans went unfunded. The model's PR-AUC is 0.374, against the 0.046 a random
ranking scores. PR-AUC is a score from 0 to 1 for how well a model puts the loans that went unfunded near the top of
its ranking. That is one test period; step 8 repeats the test over four later windows. Steps 2 to 6.

**2. If the team can only review 10% of new loans, how much of the shortfall do they reach?** 76%. In the test period
loans fell $5,797,550 short of what they asked for. The riskiest 10% (12,902 loans) hold $4,402,525 of it. That list
holds 62% of the loans that went unfunded (its recall), and 28.7% of the loans on it went unfunded (its precision).
Reviewing 10% at random would reach about 10% of the shortfall. Step 11 and the table below.

**3. What happens at the model's default cut-off?** At 0.5 it catches 86% of unfunded loans at a precision of 19.4%:
about one flagged loan in five goes unfunded, so it is a review queue, not a verdict. The 26,388 flagged loans (20.45%
of the test set) hold 93.2% of the shortfall. A 0.5 cut-off flags far more than the 4.6% that go unfunded because I
trained with `class_weight="balanced"`, which gives the unfunded loans, taken together, the same total weight as all
the funded loans and pushes scores up. Step 7.

**4. For loans that do get funded, can we say how long it will take?** Only roughly. A second model is off by 7.04
days on average, against 8.08 days for a guess of the training-period median. The R² is 0.25, so it explains about a
quarter of the variation in days to fund. Step 12.

| Loans reviewed, riskiest first | Loans | Shortfall reached | Share of shortfall | Unfunded loans reached (recall) | Reviewed loans that went unfunded (precision) |
|---|---:|---:|---:|---:|---:|
| 5% | 6,451 | $3,334,700 | 58% | 40% | 37.3% |
| **10%** | **12,902** | **$4,402,525** | **76%** | **62%** | **28.7%** |
| 20% | 25,803 | $5,384,850 | 93% | 85% | 19.7% |
| 30% | 38,705 | $5,664,000 | 98% | 95% | 14.5% |

Shortfall is the requested amount minus the amount funded, per loan, in US dollars. The table comes from
`src/impact.py`, run on the test period; the precision column divides its count of unfunded loans reached by the
loans reviewed. It measures money borrowers did not receive through Kiva, not a loss to the platform.

| Model | Validation PR-AUC | Test PR-AUC |
|---|---:|---:|
| **LightGBM + time trend (chosen)** | **0.490** | **0.374** |
| LightGBM | 0.486 | 0.386 |
| Random forest | 0.395 | 0.286 |
| Logistic regression | 0.329 | 0.237 |

Validation PR-AUC is the score on a slice of the training period held back to choose between models, and test
PR-AUC is the score on the later loans kept untouched. Logistic regression, random forest and LightGBM are three
standard ways to learn a loan's risk from its features. Logistic regression weights each feature and adds them
up, a random forest averages many decision trees, and LightGBM adds trees one at a time, each fixing the errors
of the last.

## Choices I made

Each line is a decision I made, the option I turned down, and why.

- **Loans too recent to judge left out, not counted as failures.** The data is a snapshot, and a loan posted just before it may still be raising money.
- **Trained on earlier loans and tested on later ones, not a random shuffle.** The model is scored on loans posted after the ones it learned from, the way it would be used.
- **The model chosen on validation, not on the test period.** Plain LightGBM scores higher on the test period, but picking it for that would make the test set a second validation set, so both are reported.
- **Scores used as a ranking, not as probabilities.** Calibration made the probabilities worse on a later period, so the review list uses the order of loans.
- **Only facts known when a loan is posted, not fields filled in after funding.** Funded time, disbursed time, lender count and funded amount exist only after funding, and a guard in `src/features.py` stops the run if any reaches the model.

## How I built it

The steps follow the order of the work; the notebook section for each is in brackets. All of it is in
`Kiva_Loans_Microfinance_Analytics.ipynb`, a guided build written by `build_notebook.py`: numbered steps, each with
one instruction, one small code cell commented line by line, its printed output and a check that stops the run if the
step went wrong.

1. **Load and clean the data** (Prepare Data, sections 1A and 1B). Three CSV files, each read by a `wrangle` function
   so the cleaning lives in one place. `wrangle` reads the loans, parses the borrower genders (many loans are
   group loans), adds the target, and attaches two poverty scores to each loan (defined in step 4). A loan is "fully funded" when it
   raised at least what it asked for.
2. **Define "at risk"** (section 1C). The data is a snapshot, so a loan posted a week before the end may still be
   raising money. Among loans in their first week, only 16% are funded, against 94% for the oldest loans.
   Counting those as failures would be wrong, so I drop loans posted within 60 days of the snapshot (26,122 loans,
   3.9%). Of the 645,083 that remain, 6.4% are unfunded. The **base rate** is the share of loans in a group that
   have the outcome you are looking for: 4.6% of test loans were unfunded.
3. **A baseline** (section 2A). A model that gives every loan the same score. It sets the number any real model has
   to beat. **Recall** is the share of all unfunded loans that were flagged. **Precision** is the share of flagged
   loans that really went unfunded. **PR-AUC** is the area under the precision-recall curve: rank loans from
   riskiest to safest and walk down the list, noting precision and recall at each step. A random model scores the
   base rate, so on the validation slice the baseline scores 0.0962.
4. **Features, including a poverty score** (sections 1D to 1F, `src/features.py`). Only facts known when a loan is
   posted: amount, term, repayment schedule, sector, country, borrower gender mix, posting month and weekday, words
   from the loan's stated purpose, and the poverty score of its region (the Multidimensional Poverty Index, MPI,
   from 0 to 1, higher is poorer). There are two versions. The **exact** score matches a loan's country and region
   name to the poverty file and reaches 50,955 loans (7.6%). The **linked** score goes through Kiva's own table
   `loan_themes_by_region.csv`, which assigns each region to a poverty province, and reaches 70.9% of loans. The
   model uses the exact score, for the reason given after step 12. A guard in `src/features.py` raises an error if a column that only exists after
   funding (funded time, disbursed time, lender count, funded amount) reaches the model.
5. **Split by date** (section 1F). Models fit on the earliest 80% of loans by posting date (516,066 loans), and the
   latest 20% (129,017) is the test set. Inside the training period, the last 103,213 loans form a validation
   slice used to choose between models. Text vocabulary and missing-value medians are learned only from the loans
   each stage trains on.
6. **Four models, chosen on validation** (section 2B). Logistic regression, random forest, LightGBM, and LightGBM with a time-trend column (months since the
   first loan). The last one scored best on validation (0.490). Plain LightGBM scores higher on the test period
   (0.386), but picking it for that reason would make the test set a second validation set, so I kept the choice
   made on validation and report both.
7. **The precision-recall curve and the threshold** (section 2C). A **threshold** is the score above which a loan is
   flagged. Moving it trades recall for precision: catching a quarter of unfunded loans comes with 42.9%
   precision, half with 32.6%, three quarters with 24.4%.

   ![Precision-recall curve for the at-risk class: precision falls from the top left as recall rises, staying well above the 4.6% base rate](figs/pr_curve.png)

   *Notice how far the curve stays above the 4.6% base rate. Where to cut is a choice about how many loans a
   team can review.*
8. **Check it over time** (section 2C). Walk-forward validation trains on everything before a cut-off, scores the
   next block of loans, then moves the cut-off on. Over four later windows of about 64,508 loans, PR-AUC runs from
   0.394 to 0.503, between 4.8 and 14.3 times the random score as the unfunded share falls from 8.3% to 2.9%.
9. **Calibration** (section 2C). A model is calibrated when its scores can be read as probabilities. A calibrator
   must learn from loans the model did not train on, and the final model trained on the validation slice, so I
   tested calibration on the earlier version of the chosen model, the one fitted before that slice. Isotonic
   regression, which learns a staircase from score to probability, made its Brier score (the average squared gap
   between predicted probability and outcome; lower is better) worse on the test period, from 0.0345 to 0.0371
   (a constant forecast scores 0.0465). Its scores averaged 5.0% against 4.6% actual, and 7.8% once calibrated.
   The reported model, trained up to 27 Oct 2016, ranks loans almost the same way (rank correlation 0.959) but
   its scores average 22.4% against 4.6% actual, because the balanced class weights and the time trend move the
   whole scale. That is why its scores are used as a ranking only, not as probabilities.

   ![Calibration curve of the model's scores against the share of loans that actually went unfunded](figs/calibration.png)

   *The scores rank loans well but are not probabilities, so the review list uses the order, not the values.*
10. **What drives the risk** (section 3A). SHAP splits each score into the push from each feature. Loan term and
    loan amount lead, ahead of the time trend and posting month. Short, small loans are funded more often: the
    shortest-term sixth of loans goes unfunded 0.3% of the time, the longest-term sixth 15.6%.

    ![Top features by mean absolute SHAP value: loan term and loan amount lead](figs/shap_summary.png)

    *Term and amount move the score about twice as much as the time trend and far more than country or sector, and
    they are the two a field partner can change.*
11. **Money impact** (section 3B, `src/impact.py`). Rank test loans by risk and measure the shortfall reached by
    reviewing the top slices. This gives the table in "Results".
12. **Days to fund** (section 2D). A regression on funded loans, which predicts a number rather than a yes or no.
    **MAE** (mean absolute error) is the average gap between prediction and truth, here 7.04 days against 8.08 for
    the median guess.

Does the risk fall hardest on the poorest regions? Mostly no. The linked score (70.9% of loans) lets this be
checked well beyond the 7.6% the exact score reaches. By poverty fifth, the share fully funded is 92.1%, 97.1%, 96.2%,
95.8% and 93.0% from least poor to poorest, so risk is somewhat higher at both ends and not concentrated on the
poorest. The notebook also tried the linked score in the model under a rule set beforehand (adopt only if
validation PR-AUC improves by a margin fixed in advance). It fell from 0.4902 to 0.4880, so the model keeps the exact score.

![World map of poverty-index provinces, coloured by the share of loans fully funded and sized by number of settled loans](figs/geo_funding_vs_poverty.png)

*Most provinces are funded more than 90% of the time. There is no broad region where funding fails.*

## Problems I hit

- **Recent loans looked like failures.** Charting funded rate by loan age showed 16% funded in the first week and
  94% for the oldest loans, which can only mean loans still raising money. I excluded loans within 60 days of the
  snapshot and tested out of time (commit "Exclude censored loans, test out of time and fit preprocessing on train only").
- **The default PR-AUC scores the wrong class.** The target codes "funded" as 1, and `average_precision_score`
  scores label 1, so by default it measured how well the model finds funded loans. Their floor is about 95%, so
  it looks excellent whatever the model does. The notebook flips labels and scores to score the unfunded class
  and prints both (funded class 0.9958 against the headline 0.3742).
- **A leakage guard I had only written in prose.** Funded time, disbursed time, lender count and funded amount are filled in only because
  a loan was funded, and leaking them raises the score instead of raising an error. The guard now runs before and
  after one-hot encoding (turning each category into its own 0/1 column), since encoding renames columns, and is covered by tests (commit "Extract the leakage guard into tested code").
- **Calibration made things worse.** Fitting it on a validation slice where 9.6% of loans went unfunded
  over-predicted a test period where 4.6% did: mean calibrated score 7.8%, Brier 0.0345 to 0.0371. My first
  notebook check asserted that calibration lowers the Brier score, which calibration does not guarantee on a
  later period. I replaced it with checks that hold: calibrated values stay between 0 and 1, and the model's
  order of loans is kept (commit "Check what calibration guarantees, not that it must improve the Brier score").
  The review list uses ranks.
- **The first poverty join reached 7.6% of loans.** Loan regions are towns and the poverty index is by province, so
  an exact match failed for most loans. That is why I added the linked score, and why I tested whether it helped
  the model (it did not). The poverty file also had bad map points: Herat in Afghanistan sat in South-East Asia.
  `find_misplaced` drops points far from the rest of their country and keeps the MPI values (94 points flagged).

## Data

| Source | Terms | Size | Period |
|---|---|---:|---|
| [Data Science for Good: Kiva Crowdfunding](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) on Kaggle: `kiva_loans.csv`, `kiva_mpi_region_locations.csv`, `loan_themes_by_region.csv` | Kaggle's terms for the "Data Science for Good: Kiva Crowdfunding" dataset | 671,205 loans | snapshot ends 26 Jul 2017 |

The CSVs are not committed: put them in `data/`. The test period is the 129,017
loans posted after 27 Oct 2016, 4.6% of them unfunded. The exact poverty score covers 50,955 loans (7.6%).

## Limits

- **Correlation only.** Nothing here shows that loan term or amount causes funding failure. The poverty link is
  measured across provinces, not borrowers, through a link Kiva assigned by nearest point.
- **One validation slice picked the model.** Its unfunded share (9.6%) was higher than the test period's (4.6%),
  and the two LightGBM models swap order between them.
- **Weaker where risk is highest.** By ROC-AUC (the chance a random unfunded loan is ranked riskier than a random
  funded one), the model scores 0.850 on all-male loans against 0.930 on all-female loans. Check this before the
  score decides who gets help.
- **Scores rank, they are not probabilities** (see step 9).
- **Days to fund is truncated.** Recent loans still raising money have no value, so the target leans towards fast
  funding.
- **A few loans older than 60 days may still have been fundraising.**
- **The recorded run is from 25 Oct 2026**, 30 minutes and 4.3 GB of memory at peak.

## How to run

The recorded run's Python and package versions are in `outputs/results.json`. Main libraries: pandas, scikit-learn, LightGBM, SHAP.

```bash
pip install -r requirements.txt
python -m pytest              # no dataset needed
# put the three CSV files in ./data, then:
python build_notebook.py      # writes the notebook from its source
jupyter nbconvert --to notebook --execute Kiva_Loans_Microfinance_Analytics.ipynb --output Kiva_Loans_Microfinance_Analytics.ipynb --ExecutePreprocessor.timeout=3600
```

The notebook writes `outputs/results.json` and the charts in `figs/`. `tests/test_readme_numbers.py` reads every
number on this page in order and checks each one against that file, the executed notebook, or a short list of fixed
numbers (step and section numbers, the 60-day rule), so a mistyped figure anywhere fails the tests.

## Project structure

```
build_notebook.py                         writes the notebook; edit this, not the .ipynb
Kiva_Loans_Microfinance_Analytics.ipynb   the guided analysis, executed end to end
src/features.py                           leakage guard, funding target, gender parsing
src/impact.py                             funding-shortfall capture
outputs/results.json                      every figure above, package versions, git commit
tests/                                    tests for the logic above, and for this README
figs/                                     charts used here
docs/METHODOLOGY.md                       longer method notes
```

## License

MIT. See [`LICENSE`](LICENSE). Data: [Data Science for Good: Kiva Crowdfunding](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) (Kaggle).

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
