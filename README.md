# Kiva Microloan Funding Risk

People lend a few dollars each on Kiva to fund small loans around the world, and some of those loans never raise the full amount. I built a list that ranks new loans by that risk on the day they are posted.

[![tests](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml)

![Line chart: checking 10% of loans reaches 75% of the missing money with the model, 84% when its score is multiplied by the loan amount, and 73% with a simple sort](figs/shortfall_capture.png)

In a test on 129,017 later loans, checking the riskiest 10% reached **75% of the missing money**. Multiplying the risk score by the loan amount raised that to **84%**: $4,849,250 out of $5,797,550.

The [notebook](https://nbviewer.org/github/alvenyuka/Kiva-Loans-Microfinance-Analytics/blob/main/Kiva_Loans_Microfinance_Analytics.ipynb) shows every step with its output.

## Could a spreadsheet do this?

Partly. Longer and larger loans fall short more often, so I also tried sorting by amount times months, with no model at all.

| Checking the top 10% of loans | Missing money reached | Loans on the list that fell short |
|---|---:|---:|
| Random order | about 10% | 4.6% |
| Largest and longest first | 73% | 20.0% |
| My model | 75% | 28.7% |
| My model, times the loan amount | 84% | 27.8% |

The plain model does not clearly beat the simple sort on money. It does give a cleaner list: for the same 12,902 loans checked, about 1,100 more really needed help. To reach the most money, use the weighted version.

## Who is out of pocket?

You might expect it to be the borrower. The dates say otherwise. In 93% of loans the borrower was paid *before* the loan appeared on Kiva. A local partner, often a small lender, pays first and is refunded by Kiva's lenders. If a loan falls short, that partner is left carrying it.

The real gap is probably larger than the missing money I count, which is only the part not raised. [Kiva's 2019 FAQ](https://www-0.kiva.org/blog/field-partner-updates-faq) says the rule until then was that a loan had to reach its full target, and that lenders on such loans get their money back if it does not.

The exception is loans with no partner listed. They are only 2% of loans but hold 21% of the missing money (counting recent loans that were still open), and there the borrower may go without.

## Which loans fall short?

![Two bar charts: the share of loans that fell short rises from 0.3% to 15.6% with length, and from 0.1% to 14.6% with size](figs/term_and_amount.png)

Being in a poor region is not the main pattern. Where a region has a poverty score, the poorest fifth of loans (93.0% funded) and the least poor fifth (92.1%) both did a little worse than the ones in between.

## How I built the model

1. **Inspected the loans.** No loan was repeated and none asked for an impossible amount. But only 16% of loans in their last week looked funded, against 94% of the oldest. Many of the new ones were still raising money, so their result was not known yet.
2. **Cleaned them.** That is why I left out the 26,122 newest loans. I kept those with no gender recorded, because they fall short more often and dropping them would hide some of the risk.
3. **Limited what the model sees.** It gets only facts known on posting day, such as the amount, length, sector, country, borrowers and description. Four columns that can be filled in later, such as the number of lenders, would give the answer away. The run stops if one gets in.
4. **Split by date.** The model learns from older loans and is tested on the latest 20%.
5. **Compared the options.** I chose on a separate set of earlier loans, called validation, and not on the test. The score says how well an option puts the loans that fell short at the top of the list (average precision, where 1 is perfect). LightGBM adds up many small decision trees, and the time trend version is also told how far into the data a loan was posted. Before the test, I trained each option again on all the earlier loans, up to 60 days before it.

| Option | Validation | Test |
|---|---:|---:|
| Random order | 0.103 | 0.046 |
| Largest and longest first | 0.242 | 0.184 |
| Logistic regression | 0.342 | 0.227 |
| Random forest | 0.400 | 0.271 |
| **LightGBM (chosen)** | **0.499** | **0.372** |
| LightGBM + time trend | 0.490 | 0.369 |

Compare the options within a column, not across. Random order scores the share of loans that fell short, and that was 10.3% in validation but 4.6% in the test.

6. **Tried to break it.** I redrew the test weeks 200 times. The cleaner list and the weighted list's extra money held up, but the plain model's gain in money could be zero. These are the same seven months, so newer loans are still the real test. Ranking each week on its own, as a team would, gave slightly lower results in the same order.

This is what moves the chosen model's score most:

![Bar chart of what moves the score: months to repay and loan amount matter most, then the month of the year and the share of women](figs/shap_summary.png)

## Choices I made

- **I left out loans posted in the last 60 days instead of counting them as failures.** Otherwise the model would learn that recent loans are bad loans.
- **I tested on later loans, not a random sample.** I also left a 60-day gap before the test, because on that day nobody would know how the newest loans turned out.
- **I averaged five fits rather than trusting one.** Shuffling the order of the columns moved one model's score by more than 0.01. The earlier version I published had picked its model by a gap of 0.004, so the figures here replace it.

## Limits

- **It misses women's loans.** The plain list finds 73% of men's loans that fell short, but only 53% of women's. I did not check the weighted list this way. The model also uses gender to rank, so anyone using it should decide whether that is acceptable.
- **The score is not a chance.** The scores average 16.9% when 4.6% of loans fell short. Use the order.
- **The weighted list is a late idea.** I added it after seeing test results, so it needs a check on newer loans.
- I had seen test scores from earlier versions of this project, so the test is not completely fresh.
- The data ends in July 2017 and shows patterns, not causes. A shorter loan might still not get funded.

## How to run it

Put the three CSV files from [Kaggle](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) in `data/`.

```bash
pip install -r requirements.txt
python -m pytest           # tests, no data needed
python build_notebook.py   # writes the notebook; then open it and run all cells
```

Model scores, extra checks and the problems I ran into are in the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT, see [LICENSE](LICENSE). Data: [Kiva, through Kaggle](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding).

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
