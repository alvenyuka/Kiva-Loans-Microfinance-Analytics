# Kiva Microloan Funding Risk

Some small loans posted on Kiva never raise the full amount. This project predicts which ones, on the day they are posted, using 671,205 past loans.

[![tests](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Kiva-Loans-Microfinance-Analytics/actions/workflows/ci.yml)

![Line chart: reviewing the riskiest 10% of loans reaches 76% of the missing money, and the riskiest 20% reaches 93%](figs/shortfall_capture.png)

## The problem

Kiva is a website where ordinary people lend a few dollars each to small borrowers around the world. A farmer might ask for money to buy seed. A local partner usually pays the farmer first, and Kiva's lenders then pay the partner back. If too few people chip in, the partner is left with less money to lend to the next farmer.

Kiva's team could help by featuring a loan or finding matching funds, but not for every loan. This project tells them which ones to look at first.

## What I found

I trained on older loans and tested on the 129,017 most recent ones. Only 4.6% of those missed their target.

**1. If the team checks only the riskiest 10% of loans, how much of the missing money is there?** Most of it. Those loans hold 76% of the money borrowers failed to raise: $4,402,525 out of $5,797,550. Checking the same number at random would reach about 10%. Simply putting the largest and longest loans first reaches 73%, but only 20.0% of those loans went unfunded, against 28.7% on the model's list.

**2. Is every loan on the list really in trouble?** No. In that riskiest 10%, 28.7% went unfunded. The rest were funded anyway, so the list says where to look, not what will happen.

**3. What makes a loan risky?** Mostly its length and its size. Among the shortest loans, 0.3% went unfunded. Among the longest, 15.6% did.

**4. Are the poorest regions funded least?** Not only them. Both the poorest fifth (93.0% funded) and the least poor fifth (92.1%) did worse than the regions in between (95.8% to 97.1%).

| Loans checked, riskiest first | Share of the missing money reached | Checked loans that went unfunded |
|---|---:|---:|
| 5% | 58% | 37.3% |
| **10%** | **76%** | **28.7%** |
| 20% | 93% | 19.7% |

## How I built it

1. I inspected the loans. None were repeated and none had an impossible amount, but about one in twelve had no region, and some regions were placed at the wrong point on the map.
2. I cleaned them. I dropped the wrong map points, then matched the loans to a poverty index by region where one was given.
3. I removed loans posted in the last 60 days of the data. Many were still raising money, so calling them failures would be wrong.
4. I trained on the earliest 80% of loans and tested on the rest.
5. I compared four models, from a simple formula that weighs each fact (logistic regression) to LightGBM, which combines many small decision trees, using a separate slice of the training loans.
6. I ranked the test loans by risk and added up the missing money each slice of the list would reach.

The [notebook](https://nbviewer.org/github/alvenyuka/Kiva-Loans-Microfinance-Analytics/blob/main/Kiva_Loans_Microfinance_Analytics.ipynb) shows each step with its output.

![Bar chart of what drives the prediction: loan length and loan amount matter most](figs/shap_summary.png)

## Choices I made

- **The model sees only what is known on posting day, not everything in the file.** Some columns, such as the number of lenders, are filled in later. Using them would be cheating.
- **I kept the model I chose first instead of the one that won the final test.** Another version scored slightly higher there, but switching after seeing the answer would be unfair.
- **The team gets a ranked list rather than a percentage chance.** The order is useful, but the raw scores are too high to read as real chances.

## Limits

- It shows patterns, not causes. Shortening a loan may not get it funded.
- It ranks loans to men less well than loans to women. That needs checking before anyone relies on it.
- The data ends on 26 Jul 2017, so today's Kiva may look different.

## How to run it

Put the three CSV files from [Kaggle](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding) in `data/`.

```bash
pip install -r requirements.txt
python -m pytest           # runs the tests, no data needed
python build_notebook.py   # writes the notebook, then open it and run all cells
```

## Where things are

Start with `Kiva_Loans_Microfinance_Analytics.ipynb`. The results are in `outputs/results.json`. For the model comparison, metrics and problems I fixed, see the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT, see [LICENSE](LICENSE). Data: Kiva, through Kaggle.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
