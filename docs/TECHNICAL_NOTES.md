# Technical notes

The method, the scores and the problems behind the [README](../README.md). Every current figure comes from `outputs/results.json` or the notebook's output.

## Data

[Data Science for Good: Kiva Crowdfunding](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) on Kaggle, three files:

- `kiva_loans.csv`: 671,205 loans posted from January 2014 to 26 July 2017.
- `kiva_mpi_region_locations.csv`: the Multidimensional Poverty Index (MPI) by region, from 0 to 1, where higher is poorer. Only 984 of its 2,772 rows have a score.
- `loan_themes_by_region.csv`: Kiva's link from loan regions to scored provinces.

## The target

A loan fell short if it raised less than it asked for. The data stops on one day, so recent loans may still be raising money: 16% of loans in their last week look funded, against 94% of the oldest. I left out the 26,122 loans posted in the last 60 days. Of the 645,083 that remain, 6.4% fell short.

In 93% of loans the borrower was paid before the loan was posted, and in 91% of those that fell short. When a loan falls short, that partner is left carrying it. Loans with no partner listed are the exception: 2.0% of loans, but 21% of the missing money, nearly all in Kenya and the United States. These shares count every loan in the file, including recent ones still raising money. They look like loans made straight to the borrower, though the file does not say so.

## The split

By posting date, never at random.

| Part | Loans | Posted | Fell short |
|---|---:|---|---:|
| Fit | 380,699 | up to 60 days before validation | 6.4% |
| Validation | 68,452 | from 23 April 2016, up to 60 days before the test | 10.3% |
| Train | 481,305 | up to 60 days before the test | 6.7% |
| Test | 129,017 | from 27 October 2016 | 4.6% |

Models learn from the fit loans and are compared on the validation loans. The chosen one is then trained again on the train loans. The 60-day gaps are there because a loan posted just before a period starts would not have a result yet.

## What the model sees

Only what is known on posting day: amount, months to repay, repayment schedule, sector, activity, country, number and gender of borrowers, month and weekday, the length of the loan's description and its 30 most common words, and the region's poverty score. That makes 305 columns. Where no gender is recorded, the number of borrowers is 0 and the share of women gets the typical value. The word list and the fill-in values come from the training loans only.

Four columns can be filled in after posting: funded time, disbursed time, lender count and funded amount. Disbursed time is usually earlier, but a blank one nearly always means the loan fell short. `assert_no_leakage` in `src/features.py` stops the run if any of the four, or a column built from one, reaches the model. It checks names, so it would not catch a leak under a new name.

## Scores

Average precision (PR-AUC) for the loans that fell short. A random order scores the share that fell short.

| Option | Validation | Test |
|---|---:|---:|
| Random order | 0.103 | 0.046 |
| Largest and longest first | 0.242 | 0.184 |
| Logistic regression | 0.342 | 0.227 |
| Random forest | 0.400 | 0.271 |
| **LightGBM (chosen)** | **0.499** | **0.372** |
| LightGBM + time trend | 0.490 | 0.369 |

The time trend is the number of months since the first loan. That version reaches 77.4% of the missing money in the top 10% of the test, against 75.2% for the chosen one. I had already chosen on validation, so I did not switch. ROC-AUC on the test is 0.916 (0.5 is a coin toss, 1 is perfect).

LightGBM breaks ties by column order, so each LightGBM score is the average of five fits with the columns shuffled. On the validation loans, single fits range from 0.496 to 0.501 without the trend and from 0.481 to 0.495 with it. On the test, the chosen model's single fits range from 0.371 to 0.373.

Three ways to order the test loans, which were $5,797,550 short in total. "Weighted" is the model's score times the loan amount.

| Loans checked | Money: model | Money: weighted | Money: simple sort | Fell short: model | Fell short: weighted | Fell short: simple sort |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 55.4% | 67.6% | 57.2% | 36.7% | 33.4% | 23.9% |
| 10% | 75.2% | 83.6% | 72.7% | 28.7% | 27.8% | 20.0% |
| 20% | 91.1% | 95.1% | 85.0% | 19.4% | 19.5% | 14.5% |
| 30% | 97.3% | 98.3% | 93.6% | 14.4% | 14.4% | 12.2% |

On the validation loans the weighted list also reached more money in the top 10%: 69.1%, against 65.0% for the plain model and 58.2% for the simple sort. The idea came from a late check of the finished model, after I had seen test results, so it still needs newer loans to confirm it.

"Money" is the amount asked for minus the amount raised. [Kiva's 2019 FAQ](https://www-0.kiva.org/blog/field-partner-updates-faq) describes a change from a rule that every loan had to reach its full target. On loans under that rule, lenders get their money back if the target is missed, so the partner receives nothing. This data ends in 2017, so the real gap is probably larger than the figures here.

## Checks

**Is the gain real?** I drew the test weeks again at random 200 times, with the same trained model. In 95% of the draws the plain model's gain over the simple sort was between -1.4 and +6.5 points of money, so it could be nothing. Its list was cleaner by 6.3 to 11.5 points. The weighted list gained 9.6 to 13.0 points of money. The draws reuse the same seven months, so they do not replace a test on newer loans.

**Ranking each week on its own.** This is closer to how a team would work.

| Top 10% of each week | Missing money reached | List that fell short |
|---|---:|---:|
| Model | 72.3% | 26.7% |
| Weighted | 80.8% | 25.8% |
| Simple sort | 70.4% | 18.8% |

**Loans that may still have been open.** Some loans fund after more than 60 days. Without test loans posted 90 days or less before the end of the data, average precision goes from 0.372 to 0.419 and the plain model reaches 76.8% of the money. Part of that rise may come from a different share of loans falling short.

**Later periods.** Retrained before each of four later periods, with the same 60-day gap. The last two are the test loans again, and the first two overlap the validation loans.

| Period starts | Fell short | Model | Simple sort |
|---|---:|---:|---:|
| 4 March 2016 | 8.3% | 0.474 | 0.190 |
| 5 July 2016 | 8.2% | 0.461 | 0.228 |
| 27 October 2016 | 6.4% | 0.445 | 0.217 |
| 20 February 2017 | 2.9% | 0.329 | 0.150 |

**Borrower groups.** With one list of the riskiest 10%, ordered by the plain score. I did not check the weighted list this way.

| Group | Test loans | Fell short | ROC-AUC | Short loans found | List that fell short |
|---|---:|---:|---:|---:|---:|
| All female | 94,915 | 2.4% | 0.929 | 53.5% | 24.3% |
| All male | 22,521 | 12.0% | 0.843 | 73.2% | 31.7% |
| Mixed | 11,434 | 7.7% | 0.868 | 51.7% | 29.1% |
| Unknown | 147 | 56.5% | 0.831 | 57.8% | 87.3% |

**Scores as chances.** The models weight both outcomes equally, which pushes scores up: the final model averages 16.9% where 4.6% fell short. I tried isotonic calibration (learning from past results what each score is really worth) on the earlier version of the model, the one that had not seen the validation loans. Its average score went from 15.9% to 6.1%, and its Brier error (lower is better) from 0.0755 to 0.0362. It still runs a little high, because the validation period had twice the share of loans falling short. The usual cut-off of 0.5 would flag 18,565 loans, and 23.7% of them fell short. I rank instead.

## Poverty

Matching region names gives a poverty score to 7.6% of loans, because loans name towns and the index names provinces. Kiva's link reaches 70.9%. By fifth, from least poor to poorest, the share funded is 92.1%, 97.1%, 96.2%, 95.8% and 93.0%. Across 240 provinces the rank correlation between poverty and share funded is 0.12. These are averages for places, so they do not describe individual borrowers.

I tried the wider score in the model, under a rule set beforehand: switch for a validation gain of at least 0.005. It went from 0.4995 to 0.5007, so I did not.

## Days to fund

For loans that were funded, a random forest is wrong by 7.10 days on average. Always guessing the typical 10.3 days is wrong by 8.08. R-squared is 0.23. Only loans funded before the data ends have a value, so recent slow loans are missing from it.

## Problems I ran into

- **One fit was not enough.** Until December 2026 this project reported LightGBM with the time trend at 0.374 on the test and 76% of the missing money, from a single fit. Then I found that the order of the columns alone could move the score by more than 0.01, which is more than the 0.004 that had separated the two models. I now average five fits.
- **I used results I could not have known.** The training and validation loans used to run right up to the test period. There is now a 60-day gap.
- **Recent loans looked like failures.** The table of funded share by age gave it away. My first version counted them, and split at random, and its score was too good.
- **The leakage check was only a sentence.** A leaked column makes the score better, so nothing complains. It is now code that runs each time, with tests.
- **A tuple is not a list.** pandas read my tuple of column names as one long name and raised a `KeyError` that looked like missing data. There is a test for it.

## Limits

- One dataset, ending in July 2017.
- Patterns, not causes.
- I have seen test scores from earlier versions of this project, including while fixing the first two problems above. The model is chosen on validation loans only, but the test is no longer untouched.
- The word features assume English.
- Kiva linked regions to provinces by the nearest point, so some links are wrong.
- The local partner is known on posting day and probably matters. It is not in the model yet. Loans with no partner would need to be a group of their own.

## Reproducing it

The notebook is written by `build_notebook.py`, so edit that file. The recorded run is from 31 December 2026 and took 28 minutes and 5.1 GB of memory. Package versions are in `outputs/results.json`.

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute Kiva_Loans_Microfinance_Analytics.ipynb --output Kiva_Loans_Microfinance_Analytics.ipynb --ExecutePreprocessor.timeout=3600
```

`tests/` covers the leakage check, the target, the gender counts and the money arithmetic, and compares the numbers in both documents with the results file. None of it needs the data.
