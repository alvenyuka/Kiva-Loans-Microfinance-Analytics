# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Figures come from
the `outputs/results.json` of the version described.

## [Unreleased]

### Changed

- **The headline figures change.** The riskiest 10% of loans hold 75% of the missing money (was 76%), and average
  precision on the test is 0.372 (was 0.374). As before, 28.7% of the loans on that list fell short.
- The chosen model is LightGBM without the time trend, which scores slightly higher on validation now that
  there is a 60-day gap and each score averages five fits.
- The notebook is shorter: 48 cells instead of 214. It opens with inspection and cleaning. The world map, the province
  priority index and the word lists by sector are gone.
- `docs/METHODOLOGY.md` is merged into `docs/TECHNICAL_NOTES.md`, and `outputs/results.json` has shorter key names.
- plotly and kaleido are no longer needed.

### Added

- A list that multiplies the score by the loan amount: 84% of the missing money in the top 10%.
- A comparison with a simple sort by amount times months, which needs no model: 73%.
- Checks on repeated draws of the test weeks, on weekly lists, and without the newest test loans.

### Fixed

- Training and validation loans ran right up to the test period, so some of their results would not have been known yet.
  There is now a 60-day gap.
- LightGBM's score depended on the order of the columns. Each score is now the average of five shuffled fits.
- The text said a borrower may go without when a loan falls short. In 93% of loans the borrower was paid first, so the
  gap mostly falls on the local partner. Loans with no partner listed are the exception.

## [1.1.0] - 2026-10-25

- The notebook is written by `build_notebook.py`, as a longer step-by-step version. No model result changed.

## [1.0.0] - 2026-10-22

The first tagged version: the state of the project after the work from July to
October 2026.

### Added

- Funding-risk model: four candidates (logistic regression, random forest,
  LightGBM, LightGBM with a time trend) chosen on a validation slice and scored
  once on the most recent 20% of settled loans. Test PR-AUC for the at-risk
  class is 0.374 against a 4.6% base rate.
- Funding-shortfall impact (`src/impact.py`): reviewing the riskiest 10% of test
  loans reaches 76% of the $5.8M shortfall.
- Walk-forward check over four later windows, a segment table ranked by ROC-AUC,
  a calibration test, SHAP drivers and a province priority list.
- Days-to-fund regression: MAE 7.04 days against 8.08 for the median guess.
- Poverty analysis on the exact region join and on Kiva's region link.
- Leakage guard, funding target and gender parsing in `src/features.py`, with
  tests, including one that lists the four post-funding columns (funded time,
  disbursed time, lender count, funded amount) the guard keeps out of the model.
- `tests/test_readme_numbers.py`: every number in the README's prose, tables and
  image descriptions is read in order and compared with an expected list. Each
  entry is formatted from `outputs/results.json` at the printed precision, found
  in the executed notebook's output, or listed as a fixed design or wording
  number with its reason, so a mistyped figure anywhere fails. The test also
  checks that no sentence quotes a recall figure without its precision, that the
  fairness gap stays in Limits, and that the run named in the README is the one
  in the results file.
- `outputs/results.json` with the run's git commit, package versions and run time.
- CI on Python 3.11 and 3.13, installing pinned test dependencies from
  `requirements-test.txt`.
- This changelog and a pull request template.

### Fixed

- Loans posted within 60 days of the end of the data are excluded, because
  their outcome was not yet known.
- PR-AUC is reported for the at-risk class; the default scored the funded class.
- The README's calibration and PR-AUC explanations, and the poverty-score
  definitions.
- The README says who acts on the ranking (a partner-support team or a
  funder's matching-fund desk working down the list) and quotes the precision
  next to every recall figure: the riskiest 10% of test loans hold 62% of the
  unfunded loans at 28.7% precision, and the shortfall table gains a precision
  column.
- The README's opening line names the partner-support team or impact funder as
  the user of the ranking (on Kiva, lenders are members of the public), and the
  leakage sentences name all four post-funding columns, disbursed time included.

[1.0.0]: https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/releases/tag/v1.0.0
