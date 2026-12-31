"""Write Kiva_Loans_Microfinance_Analytics.ipynb. Edit this file, not the notebook.

    python build_notebook.py
    jupyter nbconvert --to notebook --execute Kiva_Loans_Microfinance_Analytics.ipynb \
        --output Kiva_Loans_Microfinance_Analytics.ipynb --ExecutePreprocessor.timeout=3600
"""
import nbformat as nbf

NOTEBOOK = "Kiva_Loans_Microfinance_Analytics.ipynb"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Kiva loans: which ones will fall short?

Kiva is a website where people lend a few dollars each to small borrowers around the world. Most loans raise the full amount. Some
do not. If Kiva's team could spot those on the day they are posted, it could feature them or find matching money.

The team cannot check every loan, so I built a ranking: riskiest first, work down as far as time allows.

**Result.** I tested on 129,017 later loans. The riskiest 10% on my list hold 75% of all the money that borrowers failed to raise.
Multiplying the score by the loan amount lifts that to 84%. Sorting by size and length, with no model, gets 73%.
""")

code("""
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="IProgress not found")
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
import shap

sys.path.insert(0, "src")
from features import CATEGORICAL_COLUMNS, POSTING_TIME_FEATURES, add_borrower_features, assert_no_leakage, mark_fully_funded
from impact import funding_shortfall, shortfall_capture

RUN_STARTED = time.time()
SEED = 42
sns.set_theme(style="ticks")
""")

md("""
## Inspecting the data

One row is one loan. `loan_amount` is what was asked for, `funded_amount` is what lenders gave.
""")

code("""
loans = pd.read_csv("data/kiva_loans.csv", parse_dates=["posted_time", "disbursed_time", "funded_time"])
print(f"{len(loans):,} loans, posted {loans['posted_time'].min().date()} to {loans['posted_time'].max().date()}")
loans[["loan_amount", "funded_amount", "term_in_months", "sector", "country", "region", "borrower_genders", "use"]].head()
""")

code("""
gaps = loans.isna().sum()
print(gaps[gaps > 0].sort_values(ascending=False).to_string())

reached_target = loans["funded_amount"] >= loans["loan_amount"]
no_gender = loans["borrower_genders"].isna()
print(f"\\nreached the target: {reached_target[no_gender].mean():.1%} of loans with no gender recorded, "
      f"{reached_target[~no_gender].mean():.1%} of the rest")
print("country with no code:", loans.loc[loans["country_code"].isna(), "country"].unique()[0])
""")

md("""
The gaps are not random. Loans with no gender recorded fall short more often, so dropping them would remove some of the loans I am
looking for. The missing country code is Namibia: its code is "NA", which pandas reads as an empty cell.

Next, values that cannot be right.
""")

code("""
print("repeated loan ids:            ", loans["id"].duplicated().sum())
print("asked for zero or less:       ", (loans["loan_amount"] <= 0).sum())
print("raised more than they asked:  ", (loans["funded_amount"] > loans["loan_amount"]).sum())
print("funded before being posted:   ", (loans["funded_time"] < loans["posted_time"]).sum())
print("largest loan and longest term:", loans["loan_amount"].max(), "dollars,", loans["term_in_months"].max(), "months")

paid_first = loans["disbursed_time"] < loans["posted_time"]
print(f"\\nborrower already had the money when the loan was posted: {paid_first.mean():.1%}")
print(f"the same, among loans that fell short:                   {paid_first[~reached_target].mean():.1%}")

missing_money = (loans["loan_amount"] - loans["funded_amount"]).clip(lower=0)
no_partner = loans["partner_id"].isna()
no_partner_money = missing_money[no_partner].sum() / missing_money.sum()
print(f"\\nloans with no partner listed: {no_partner.mean():.1%} of loans, {no_partner_money:.0%} of the missing money")
print("where they are:", loans.loc[no_partner, "country"].value_counts().head(2).to_dict())
""")

md("""
This changed how I see the problem. **In 93% of loans the borrower already had the money before the loan appeared on Kiva.** A local
partner, such as a microfinance bank, pays the borrower first, and Kiva's lenders then refund the partner. When a loan falls short,
that partner is left carrying it. The gap may be the whole loan: [Kiva's 2019 FAQ](https://www-0.kiva.org/blog/field-partner-updates-faq)
says the rule until then was that a loan had to reach its full target, and that lenders on such loans get their money back if it does not.

There is an exception. Loans with no partner listed are only 2% of all loans but hold 21% of the missing money, counting recent
loans that were still open. Nearly all are in Kenya and the United States. They look like loans made straight to the borrower, who may then go without. The file does not say so directly.

Kiva also publishes a poverty score for each region (the Multidimensional Poverty Index: 0 to 1, higher is poorer), and a table that
links loan regions to scored provinces.
""")

code("""
poverty = pd.read_csv("data/kiva_mpi_region_locations.csv")
region_links = pd.read_csv("data/loan_themes_by_region.csv")
print(f"poverty file: {len(poverty):,} rows, {poverty['MPI'].notna().sum()} with a score")
print(f"link file:    {len(region_links):,} rows, {region_links['mpi_region'].notna().sum():,} linked to a province")

# Afghanistan lies between about 29 and 39 degrees north
poverty.loc[poverty["region"] == "Herat", ["country", "region", "MPI", "lat", "lon"]]
""")

md("""
Most rows in the poverty file are empty. Some map points are also wrong: this one puts Herat, in Afghanistan, in South-East Asia. I
join on names and never use the map points, so I left them alone.

One check matters more than the others. The data stops on 26 July 2017. A loan posted the week before may still be raising money.
""")

code("""
days_visible = (loans["posted_time"].max() - loans["posted_time"]).dt.days
age_band = pd.cut(days_visible, [-1, 7, 14, 21, 30, 45, 60, 90, 10_000],
                  labels=["0-7", "8-14", "15-21", "22-30", "31-45", "46-60", "61-90", ">90"])
funded_by_age = reached_target.groupby(age_band, observed=True).agg(["mean", "size"])
funded_by_age.columns = ["share_funded", "loans"]
funded_by_age.index.name = "days between posting and the end of the data"
funded_by_age.round(3)
""")

md("""
Only 16% of loans in their last week look funded, against 94% of the oldest ones. The new loans did not fail. They had not finished.
Counting them as failures would teach a model that recent loans are bad loans.

## Cleaning it

| What I found | What I did | Why |
|---|---|---|
| Loans posted in the last 60 days were often still open | Left them out: 26,122 loans | Their result is not known yet |
| 4,221 loans have no gender recorded | Kept them. The number of borrowers is 0 and the female share gets the typical value | They fall short more often |
| 56,800 loans have no region | Kept them, with no poverty score | They are still loans |
| 4,232 loans have no description | Treated it as empty text | The word features need a value |
| 2 loans raised more than they asked for | Counted them as funded | They reached the target |
| 3 funded loans have no funding date, and 1 has a date before posting | Kept them | I decide who fell short from the amounts, not the date |
| Some poverty map points are in the wrong country | Nothing | I join on names |
""")

code("""
SETTLED_AFTER_DAYS = 60

loans = add_borrower_features(loans)          # counts the men and women in "female, female, male"
loans["fell_short"] = 1 - mark_fully_funded(loans)
loans["use"] = loans["use"].fillna("")
loans["use_len"] = loans["use"].str.len()
loans["post_month"] = loans["posted_time"].dt.month
loans["post_dow"] = loans["posted_time"].dt.dayofweek
first_loan = loans["posted_time"].min()
loans["months_since_start"] = (loans["posted_time"] - first_loan).dt.days / 30.4375

# Poverty score 1: the loan's region has the same name as a scored region
exact_scores = poverty[["country", "region", "MPI"]].drop_duplicates(["country", "region"])
loans = loans.merge(exact_scores, on=["country", "region"], how="left", validate="many_to_one")

# Poverty score 2: Kiva's own link from the loan's region to a province
province_scores = poverty.dropna(subset=["MPI", "LocationName"]).drop_duplicates("LocationName").set_index("LocationName")["MPI"]
# Where a region is linked to several provinces, take the most common one
link_counts = region_links.groupby(["country", "region", "mpi_region"]).size().reset_index(name="times")
link_counts = link_counts.sort_values(["times", "mpi_region"], ascending=[False, True])
linked = link_counts.drop_duplicates(["country", "region"]).rename(columns={"mpi_region": "province"}).drop(columns="times")
loans = loans.merge(linked, on=["country", "region"], how="left", validate="many_to_one")
loans["MPI_linked"] = loans["province"].map(province_scores)

print(f"loans with a poverty score: {loans['MPI'].notna().mean():.1%} by matching names, "
      f"{loans['MPI_linked'].notna().mean():.1%} through Kiva's link")
n_all_loans = len(loans)
settled = loans[days_visible.to_numpy() > SETTLED_AFTER_DAYS].copy()
print(f"loans kept: {len(settled):,} of {n_all_loans:,}, of which {settled['fell_short'].mean():.1%} fell short")
""")

md("""
## Which loans fall short?

Before any model, the plain rates.
""")

code("""
settled["term_band"] = pd.qcut(settled["term_in_months"], 6, duplicates="drop")
settled["amount_band"] = pd.qcut(settled["loan_amount"], 6, duplicates="drop")
by_term = settled.groupby("term_band", observed=True)["fell_short"].mean()
by_amount = settled.groupby("amount_band", observed=True)["fell_short"].mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, rates, label in [(axes[0], by_term, "Months to repay"), (axes[1], by_amount, "Loan amount (US dollars)")]:
    band_names = []
    for band in rates.index:
        band_names.append(f"up to {band.right:,.0f}")
    bars = ax.bar(band_names, rates * 100, color="#2b6cb0")
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
    ax.axhline(settled["fell_short"].mean() * 100, color="#718096", ls="--", lw=1)
    ax.set(xlabel=label)
    ax.tick_params(axis="x", rotation=20)
axes[0].set_ylabel("Loans that fell short (%)")
fig.suptitle("Longer and larger loans fall short more often (dashed line: all loans)")
plt.tight_layout()
plt.savefig("figs/term_and_amount.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Length and size matter a great deal. Loans of 8 months or less almost never fall short (0.3%). Loans of more than 18 months do 15.6%
of the time. This is already enough for a simple rule, sort by amount times months, and any model has to beat it.
""")

code("""
def borrower_group(table):
    group = pd.Series("mixed", index=table.index)
    group[(table["n_female"] > 0) & (table["n_male"] == 0)] = "all female"
    group[(table["n_male"] > 0) & (table["n_female"] == 0)] = "all male"
    group[table["n_borrowers"] == 0] = "unknown"
    return group


settled["borrower_group"] = borrower_group(settled)
rates_by_group = {}
for column in ["borrower_group", "repayment_interval", "sector"]:
    rates = settled.groupby(column, observed=True)["fell_short"].agg(["mean", "size"])
    rates = rates[rates["size"] >= 1000].sort_values("mean", ascending=False)
    rates.columns = ["fell_short", "loans"]
    rates_by_group[column] = rates["fell_short"]
    print(rates.head(5).to_string(formatters={"fell_short": "{:.1%}".format, "loans": "{:,}".format}), "\\n")

one_gender = settled[settled["borrower_group"].isin(["all female", "all male"])]
by_amount_and_group = one_gender.pivot_table(index="amount_band", columns="borrower_group", values="fell_short", observed=True)
print((by_amount_and_group * 100).round(1).to_string())
""")

md("""
Loans to men fall short 14.5% of the time, loans to women 3.9%. That is a raw gap. It does not prove that lenders prefer women,
because the two groups also borrow for different things. It is not only about size, though: in every band of loan amount above, men's
loans fall short more often. "Bullet" loans, repaid in one go at the end, are also risky.

Are the poorest places left behind? I split the loans into five equal groups by the poverty score of their province.
""")

code("""
poverty_fifth = pd.qcut(settled["MPI_linked"], 5, labels=["least poor", "2", "3", "4", "poorest"])
funded_by_fifth = 1 - settled.groupby(poverty_fifth, observed=True)["fell_short"].mean()

provinces = settled.dropna(subset=["MPI_linked"]).groupby(["country", "province"], observed=True).agg(
    loans=("id", "size"), poverty=("MPI_linked", "first"), fell_short=("fell_short", "mean")).reset_index()
provinces = provinces[provinces["loans"] >= 20]
poverty_rank_corr = provinces["poverty"].corr(1 - provinces["fell_short"], method="spearman")

print((funded_by_fifth * 100).round(1).to_string())
print(f"\\nrank correlation between poverty and share funded, across {len(provinces)} provinces: {poverty_rank_corr:.2f}")
""")

md("""
Not in particular. The poorest fifth (93.0% funded) and the least poor fifth (92.1%) both do worse than the middle. Across provinces
the link is close to zero. These are averages for places, so they say nothing about how poor each borrower is.

## Setting up a fair test

The model should learn from the past and be tested on the future, the way it would be used. So I split by date: the latest 20% of
loans are the test, and the last fifth of what remains, the validation loans, are for choosing between models.

There is a catch. On the day the test period starts, loans posted in the 60 days before it are still open. Nobody would know yet which
ones fall short, so I must not learn or choose anything from them. I leave a 60-day gap before the validation loans and before the test.
""")

code("""
posted = settled["posted_time"]
gap = pd.Timedelta(days=SETTLED_AFTER_DAYS)
test_start = posted.quantile(0.8)
val_start = posted[posted <= test_start].quantile(0.8)

is_test = posted > test_start
is_val = (posted > val_start) & (posted <= test_start - gap)
is_fit = posted <= val_start - gap        # what I could learn from when the validation period starts
is_train = posted <= test_start - gap     # and when the test period starts
y = settled["fell_short"]

for name, rows in [("fit", is_fit), ("validation", is_val), ("train", is_train), ("test", is_test)]:
    print(f"{name:11s} {rows.sum():>8,} loans, {posted[rows].min().date()} to {posted[rows].max().date()}, "
          f"{y[rows].mean():.1%} fell short")
""")

md("""
The share that falls short moves around: 10.3% in the validation period, 4.6% in the test period. That will matter later.

The model may only use what is known on the day a loan is posted. Four columns can be filled in afterwards and would give the answer
away: the amount funded, the number of lenders, the funding date and the payout date. `assert_no_leakage` stops the notebook if any of
them gets in.
""")

code("""
# Turn the loans into numbers. The word list and the fill-in values are learned from learn_rows only.
def build_matrix(learn_rows):
    words = TfidfVectorizer(max_features=30, stop_words="english", ngram_range=(1, 2), min_df=50)
    words.fit(settled.loc[learn_rows, "use"])
    word_names = []
    for word in words.get_feature_names_out():
        word_names.append("use_word_" + word.replace(" ", "_"))
    word_flags = (words.transform(settled["use"]) > 0).toarray().astype("int8")
    word_table = pd.DataFrame(word_flags, columns=word_names, index=settled.index)

    X = pd.concat([settled[POSTING_TIME_FEATURES + ["months_since_start"]], word_table], axis=1)
    X = pd.get_dummies(X, columns=CATEGORICAL_COLUMNS, drop_first=True)
    X["MPI_missing"] = X["MPI"].isna().astype("int8")
    X["MPI"] = X["MPI"].fillna(X.loc[learn_rows, "MPI"].median())
    X["pct_female"] = X["pct_female"].fillna(X.loc[learn_rows, "pct_female"].median())
    assert_no_leakage(X.columns)
    return X


X_early = build_matrix(is_fit)
print(f"{X_early.shape[1]} columns, counting the time trend that only one model will get")
""")

md("""
## Choosing a model

I score each option by average precision (also called PR-AUC): how well it puts the loans that fell short at the top of the list. A list in
random order scores the share that fell short, 0.103 here. A perfect list scores 1. Accuracy would be useless, because calling every
loan safe is already right about 90% of the time.
""")

code("""
def make_model(name):
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=SEED)
    return lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, class_weight="balanced",
                              random_state=SEED, verbosity=-1)


# Only one candidate is told how far into the data a loan was posted
def columns_for(name, X):
    if name == "LightGBM + time trend":
        return list(X.columns)
    return list(X.columns.drop("months_since_start"))


# LightGBM breaks ties by the order of the columns, so I fit it five times with the columns shuffled and average the five
def fit_models(name, X, learn):
    columns = columns_for(name, X)
    repeats = 5 if name.startswith("LightGBM") else 1
    shuffler = np.random.default_rng(SEED)
    fits = []
    for repeat in range(repeats):
        if repeats > 1:
            columns = list(shuffler.permutation(columns))
        model = make_model(name)
        model.fit(X.loc[learn, columns], y[learn])
        fits.append((model, columns))
    return fits


def average_risk(fits, X, rows):
    total = 0
    for model, columns in fits:
        total = total + model.predict_proba(X.loc[rows, columns])[:, 1]
    return total / len(fits)


# The lowest and highest score among the single fits
def score_range(fits, X, rows):
    scores = []
    for one_fit in fits:
        scores.append(average_precision_score(y[rows], average_risk([one_fit], X, rows)))
    return min(scores), max(scores)


CANDIDATES = ["Logistic regression", "Random forest", "LightGBM", "LightGBM + time trend"]
amount_times_term = settled["loan_amount"] * settled["term_in_months"]

val_score = {"Random order": y[is_val].mean(),
             "Largest and longest first": average_precision_score(y[is_val], amount_times_term[is_val])}
early_fits = {}
single_fits = {}
for name in CANDIDATES:
    early_fits[name] = fit_models(name, X_early, is_fit)
    val_score[name] = average_precision_score(y[is_val], average_risk(early_fits[name], X_early, is_val))
    if len(early_fits[name]) > 1:
        single_fits[name] = score_range(early_fits[name], X_early, is_val)
        print(f"{name}: single fits score {single_fits[name][0]:.3f} to {single_fits[name][1]:.3f}")

chosen = max(CANDIDATES, key=val_score.get)
print("chosen:", chosen)
pd.Series(val_score, name="average precision, validation loans").round(3).to_frame()
""")

md("""
LightGBM, which adds up many small decision trees, is clearly ahead. Telling it the date did not help the score, so I keep the version
without.

Look at the single fits. The only thing I changed between them is the order of the columns, and with the date included the score moves
by more than 0.01. An earlier version of this project trusted one fit and picked its model by a gap of only 0.004. That is why I average five.

The poverty score in this model covers only 7.6% of loans. Would the wider one, through Kiva's link, help? I decided beforehand to
switch only for a gain of at least 0.005.
""")

code("""
X_wider = X_early.copy()
X_wider["MPI_missing"] = settled["MPI_linked"].isna().astype("int8")
X_wider["MPI"] = settled["MPI_linked"].fillna(settled.loc[is_fit, "MPI_linked"].median())
wider_risk = average_risk(fit_models(chosen, X_wider, is_fit), X_wider, is_val)
wider_poverty_score = average_precision_score(y[is_val], wider_risk)
print(f"validation: {val_score[chosen]:.4f} with the narrow poverty score, {wider_poverty_score:.4f} with the wider one")

# Kept for later: what this earlier model says about the validation and test loans
early_val_risk = average_risk(early_fits[chosen], X_early, is_val)
early_test_risk = average_risk(early_fits[chosen], X_early, is_test)
del X_early, X_wider
""")

md("""
The gain is far too small, so I kept the model as it was. That fits what the plain rates showed about poverty.

One more choice. The model knows which loans are likely to fall short, but not that missing $5,000 matters more than missing $100.
What if I multiply its score by the loan amount?
""")

code("""
val_loans = settled[is_val]
val_orders = {"model": early_val_risk, "model x amount": early_val_risk * val_loans["loan_amount"],
              "simple sort": amount_times_term[is_val]}
val_money = {}
for name, order in val_orders.items():
    top = shortfall_capture(order, val_loans["loan_amount"], val_loans["funded_amount"], review_shares=(0.10,))
    val_money[name] = top["shortfall_covered_pct"][0]
    print(f"{name:15s} money reached in the top 10%: {val_money[name]:.1%}, "
          f"fell short: {top['unfunded_loans_covered'][0] / top['loans_reviewed'][0]:.1%}")
""")

md("""
It reaches more money (69.1% against 65.0%), but fewer of the loans on it fell short. So I report both lists. I should say that the
idea came late, from a check of the finished model, after I had already seen test results.

## How good is the list?

I now train on all the training loans and rank the test loans.
""")

code("""
X = build_matrix(is_train)
test_score = {"Random order": y[is_test].mean(),
              "Largest and longest first": average_precision_score(y[is_test], amount_times_term[is_test])}
candidate_money = {}
for name in CANDIDATES:
    fits = fit_models(name, X, is_train)
    candidate_risk = average_risk(fits, X, is_test)
    test_score[name] = average_precision_score(y[is_test], candidate_risk)
    top = shortfall_capture(candidate_risk, settled.loc[is_test, "loan_amount"], settled.loc[is_test, "funded_amount"],
                            review_shares=(0.10,))
    candidate_money[name] = top["shortfall_covered_pct"][0]
    if name == chosen:
        risk = candidate_risk
        final_model, final_columns = fits[0]
        single_tests = score_range(fits, X, is_test)

roc_auc = roc_auc_score(y[is_test], risk)
print(f"chosen model, single fits: {single_tests[0]:.3f} to {single_tests[1]:.3f}; ROC-AUC {roc_auc:.3f}")
for name, money in candidate_money.items():
    print(f"money reached in the top 10%, {name}: {money:.1%}")
pd.DataFrame({"validation": val_score, "test": test_score}).round(3)
""")

md("""
My choice scores 0.372, about eight times a random list and twice the simple sort. The five single fits stay within 0.371 to 0.373,
so this number does not depend on luck with the columns. The version with the date scores about the same and reaches a little more
money, 77.4%. I am not switching to it now, because picking a winner on the test would make the test meaningless.

Average precision means little to someone running a team. Money does.
""")

code("""
test_loans = settled[is_test]
shortfall = funding_shortfall(test_loans["loan_amount"], test_loans["funded_amount"])
model_list = shortfall_capture(risk, test_loans["loan_amount"], test_loans["funded_amount"])
simple_list = shortfall_capture(amount_times_term[is_test], test_loans["loan_amount"], test_loans["funded_amount"])
weighted_risk = risk * test_loans["loan_amount"]
weighted_list = shortfall_capture(weighted_risk, test_loans["loan_amount"], test_loans["funded_amount"])

print(f"{len(test_loans):,} test loans were short by ${shortfall.sum():,.0f} in total")
print(f"riskiest 10%: {model_list['loans_reviewed'][1]:,} loans, ${model_list['shortfall_covered_usd'][1]:,.0f} of it\\n")
comparison = pd.DataFrame({
    "loans checked": model_list["review_share"],
    "money reached, model": model_list["shortfall_covered_pct"],
    "money reached, model x amount": weighted_list["shortfall_covered_pct"],
    "money reached, simple sort": simple_list["shortfall_covered_pct"],
    "fell short, model's list": model_list["unfunded_loans_covered"] / model_list["loans_reviewed"],
    "fell short, model x amount": weighted_list["unfunded_loans_covered"] / weighted_list["loans_reviewed"],
    "fell short, simple list": simple_list["unfunded_loans_covered"] / simple_list["loans_reviewed"],
    "of all short loans, model": model_list["unfunded_loans_covered_pct"],
})
(comparison * 100).round(1).add_suffix(" (%)")
""")

code("""
shares = np.arange(1, 101) / 100
model_curve = shortfall_capture(risk, test_loans["loan_amount"], test_loans["funded_amount"], review_shares=shares)
simple_curve = shortfall_capture(amount_times_term[is_test], test_loans["loan_amount"], test_loans["funded_amount"],
                                 review_shares=shares)
weighted_curve = shortfall_capture(weighted_risk, test_loans["loan_amount"], test_loans["funded_amount"], review_shares=shares)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(shares * 100, model_curve["shortfall_covered_pct"] * 100, color="#2b6cb0", lw=2, label="My model")
ax.plot(shares * 100, weighted_curve["shortfall_covered_pct"] * 100, color="#2f855a", lw=1.5, label="My model x loan amount")
ax.plot(shares * 100, simple_curve["shortfall_covered_pct"] * 100, color="#dd6b20", lw=1.5, label="Largest and longest first")
ax.plot([0, 100], [0, 100], color="#a0aec0", ls="--", lw=1, label="Random order")
at_ten = model_curve["shortfall_covered_pct"][9] * 100
weighted_at_ten = weighted_curve["shortfall_covered_pct"][9] * 100
ax.scatter([10, 10], [at_ten, weighted_at_ten], color=["#2b6cb0", "#2f855a"], zorder=3)
ax.annotate(f"check 10% of loans:\\n{at_ten:.0f}% with the model,\\n{weighted_at_ten:.0f}% when weighted\\nby loan amount",
            (10, at_ten), xytext=(15, 43), fontsize=10, arrowprops={"arrowstyle": "-", "color": "#4a5568"})
ax.set(xlabel="Loans checked, riskiest first (%)", ylabel="Missing money reached (%)", xlim=(0, 100), ylim=(0, 102))
ax.set_title(f"Where the missing ${shortfall.sum() / 1e6:.1f} million is", loc="left")
ax.legend(loc="lower right", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("figs/shortfall_capture.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Checking 10% of loans reaches 75% of the missing money with the plain model and 84% with the weighted one. The simple sort reaches 73%.

The model also saves the team's time. On its list 28.7% of loans really fell short, against 20.0% on the simple one. For the same
12,902 loans checked, that is about 1,100 more that needed help.

## Would it hold up?

One good test can be luck, so I tried to break it. First, is the gain over the simple sort real, or just these seven months? I drew
the test weeks again at random, 200 times, and compared the two lists each time.

I also ranked each week's loans on their own. A real team works on this week's loans and cannot wait to rank seven months at once. And
I scored the test again without its newest loans, in case some of them were still open after 60 days.
""")

code("""
amounts = test_loans["loan_amount"].to_numpy()
raised = test_loans["funded_amount"].to_numpy()
simple_order = amount_times_term[is_test].to_numpy()
orders = {"model": risk, "model x amount": weighted_risk.to_numpy(), "simple sort": simple_order}


def money_and_precision(order, rows):
    top = shortfall_capture(order[rows], amounts[rows], raised[rows], review_shares=(0.10,))
    return top["shortfall_covered_pct"][0], top["unfunded_loans_covered"][0] / top["loans_reviewed"][0]


week = test_loans["posted_time"].dt.tz_localize(None).dt.to_period("W").astype(str).to_numpy()
rows_by_week = []
for one_week in np.unique(week):
    rows_by_week.append(np.flatnonzero(week == one_week))

draw = np.random.default_rng(SEED)
money_gains, precision_gains, weighted_money_gains = [], [], []
for repeat in range(200):
    picked = draw.integers(0, len(rows_by_week), len(rows_by_week))
    rows = np.concatenate([rows_by_week[number] for number in picked])
    model_money, model_precision = money_and_precision(risk, rows)
    simple_money, simple_precision = money_and_precision(simple_order, rows)
    money_gains.append(model_money - simple_money)
    precision_gains.append(model_precision - simple_precision)
    weighted_money_gains.append(money_and_precision(orders["model x amount"], rows)[0] - simple_money)

gain_ranges = {"money": np.percentile(money_gains, [2.5, 97.5]), "precision": np.percentile(precision_gains, [2.5, 97.5]),
               "money, model x amount": np.percentile(weighted_money_gains, [2.5, 97.5])}
for name, (low, high) in gain_ranges.items():
    print(f"gain over the simple sort, {name}: {low * 100:+.1f} to {high * 100:+.1f} points in 95% of the draws")

days_known = (loans["posted_time"].max() - test_loans["posted_time"]).dt.days.to_numpy()
older_rows = np.flatnonzero(days_known > 90)
other_ways = {}
for name, order in orders.items():
    # The top 10% of each week, together
    on_weekly_list = np.zeros(len(order), dtype=bool)
    for rows in rows_by_week:
        riskiest = np.argsort(-order[rows], kind="stable")[:round(0.10 * len(rows))]
        on_weekly_list[rows[riskiest]] = True
    older_money, older_precision = money_and_precision(order, older_rows)
    other_ways[name] = {"weekly_money": shortfall[on_weekly_list].sum() / shortfall.sum(),
                        "weekly_fell_short": (shortfall[on_weekly_list] > 0).mean(),
                        "older_than_90_money": older_money, "older_than_90_fell_short": older_precision}
older_average_precision = average_precision_score(y[is_test].to_numpy()[older_rows], risk[older_rows])
print(f"\\naverage precision without loans under 91 days old: {older_average_precision:.3f}")
(pd.DataFrame(other_ways).T * 100).round(1).add_suffix(" (%)")
""")

md("""
The plain model's gain in money could be zero (-1.4 to +6.5 points). Its cleaner list held up in the draws, and so did the extra money
from the weighted list (+9.6 to +13.0 points). The draws reuse the same trained model and the same seven months, so newer loans are
still the real test.

Week by week, all three lists do a little worse, and the order stays the same: 80.8% of the money for the weighted list, 72.3% for the
plain model and 70.4% for the simple sort. Without the newest loans, both model lists reach slightly more money (76.8% and
84.5%), so those loans were not flattering the model.

Next, time: retrain before each of four later periods and score each one.
""")

code("""
edges = list(posted.quantile([0.6, 0.7, 0.8, 0.9, 1.0]))
periods = []
for start, end in zip(edges[:-1], edges[1:]):
    before = posted <= start - gap
    during = (posted > start) & (posted <= end)
    X_period = build_matrix(before)
    period_risk = average_risk(fit_models(chosen, X_period, before), X_period, during)
    score = average_precision_score(y[during], period_risk)
    periods.append({"from": start.date(), "to": end.date(), "loans": during.sum(), "fell_short": y[during].mean(),
                    "average_precision": score, "simple_sort": average_precision_score(y[during], amount_times_term[during]),
                    "times_better_than_random": score / y[during].mean()})
del X_period
periods = pd.DataFrame(periods)
periods.round(3)
""")

md("""
In every period the model scores about twice as high as the simple sort. The periods are not new evidence, though: the last two are the
test loans again, and the first two overlap the validation loans.

Does it work equally well for everyone?
""")

code("""
review_size = model_list["loans_reviewed"][1]
checks = pd.DataFrame({"group": test_loans["borrower_group"], "fell_short": y[is_test], "risk": risk})
checks["on_list"] = False
riskiest = np.argsort(-risk, kind="stable")[:review_size]
checks.iloc[riskiest, checks.columns.get_loc("on_list")] = True

group_rows = []
for group, rows in checks.groupby("group"):
    short = rows["fell_short"] == 1
    group_rows.append({"group": group, "loans": len(rows), "fell_short": short.mean(),
                       "roc_auc": roc_auc_score(rows["fell_short"], rows["risk"]),
                       "short_loans_found": rows.loc[short, "on_list"].mean(),
                       "list_precision": rows.loc[rows["on_list"], "fell_short"].mean()})
group_check = pd.DataFrame(group_rows).set_index("group")
group_check.round(3)
""")

md("""
Not equally, at least for the plain list, which is the one I checked. The list finds 73% of the men's loans that fell short, but only 53% of the women's. Loans to women rarely fall short, so
they sit low on a shared list, and many of the few in trouble get missed. The model is also less good at ordering the men's loans
among themselves (ROC-AUC 0.843 against 0.929 for women's).

Last, can the score be read as a chance, so that "0.2" means one in five? I tried the usual fix, isotonic calibration, which learns
from the validation loans how to turn scores into chances. I used the earlier model here, because the final one has already seen those
loans.
""")

code("""
calibrator = IsotonicRegression(out_of_bounds="clip")
calibrator.fit(early_val_risk, y[is_val])
calibrated_risk = calibrator.predict(early_test_risk)

error_raw = brier_score_loss(y[is_test], early_test_risk)
error_calibrated = brier_score_loss(y[is_test], calibrated_risk)
print(f"really fell short:                      {y[is_test].mean():.1%}")
print(f"average score, final model:             {risk.mean():.1%}")
print(f"average score, earlier model:           {early_test_risk.mean():.1%}   (Brier error {error_raw:.4f})")
print(f"average score, earlier model corrected: {calibrated_risk.mean():.1%}   (Brier error {error_calibrated:.4f})")

flagged = risk > 0.5
print(f"\\nflagged by a cut-off of 0.5: {flagged.sum():,} loans, {y[is_test][flagged].mean():.1%} of them fell short, "
      f"{flagged[y[is_test] == 1].mean():.0%} of all short loans")
""")

md("""
Not as it comes. The final model's scores average 16.9% when 4.6% of loans fell short. The fix brings the earlier model down to 6.1%,
which is much closer and still a little high, because more loans were falling short in the period it learned from. So I use the order
of the list. Anyone who needs real chances should correct the scores first, and again as new results come in.

## What drives the score, and how long funding takes

SHAP splits each score into a push from every column. I use the first of the five fits.
""")

code("""
sample = X.loc[is_test, final_columns].sample(n=1000, random_state=SEED)
shap_values = shap.TreeExplainer(final_model).shap_values(sample)
drivers = pd.Series(np.abs(shap_values).mean(axis=0), index=sample.columns).sort_values(ascending=False)

labels = {"term_in_months": "Months to repay", "loan_amount": "Loan amount", "months_since_start": "Date posted (trend)",
          "post_month": "Month of the year", "pct_female": "Share of women", "n_female": "Number of women",
          "sector_Education": "Sector: education", "sector_Retail": "Sector: retail", "country_Cambodia": "Country: Cambodia"}
top = drivers.head(8).rename(index=labels).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.8))
bars = ax.barh(top.index, top, color="#2b6cb0")
ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
ax.set(xlabel="Average push on the score, up or down")
ax.set_title("Length and size drive the ranking", loc="left")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("figs/shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Length and size again, as in the plain rates. The month of posting comes next, then the share of women.

A smaller side question: for loans that do get funded, how many days will it take?
""")

code("""
days_to_fund = (settled["funded_time"] - settled["posted_time"]).dt.total_seconds() / 86400
was_funded = (settled["fell_short"] == 0) & (days_to_fund >= 0)
no_trend = columns_for("Random forest", X)

typical_days = days_to_fund[was_funded & is_train].median()
actual_days = days_to_fund[was_funded & is_test]
forest = RandomForestRegressor(n_estimators=150, max_depth=10, n_jobs=-1, random_state=SEED)
forest.fit(X.loc[was_funded & is_train, no_trend], days_to_fund[was_funded & is_train])
predicted_days = forest.predict(X.loc[was_funded & is_test, no_trend])

days_error = mean_absolute_error(actual_days, predicted_days)
days_error_simple = mean_absolute_error(actual_days, np.full(len(actual_days), typical_days))
days_r2 = r2_score(actual_days, predicted_days)
print(f"always guessing {typical_days:.1f} days: wrong by {days_error_simple:.2f} days on average")
print(f"random forest:              wrong by {days_error:.2f} days on average (R-squared {days_r2:.2f})")
""")

md("""
Only roughly. The model is about one day better than always guessing the typical wait. I would not plan around it.

## What I would tell Kiva's team

- **If the goal is the money, use the score times the loan amount.** The top 10% reaches about four fifths of what is missing.
- **If the goal is to help as many loans as possible, use the plain score.** More of the loans on that list need help.
- **If you want something today, sort by amount times months.** It needs no model.
- **Talk to partners about length and size.** I cannot promise that a shorter loan would get funded,
  because this data shows patterns, not causes.
- **Look at loans to women separately.** One shared list misses almost half of the ones that fall short. A second list for them would
  take checks away from other loans, and I have not tested that trade. The model also uses the borrower's gender, so decide whether
  you are comfortable with that.
- **Do not read the raw score as a chance.** Use the order.
- **Test it on newer loans first.** This data ends in July 2017.

With more time I would add the local partner behind each loan. It is known on posting day, and some partners may simply be better at
getting loans funded.
""")

code("""
git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
changed = subprocess.run(["git", "status", "--porcelain", "--", "src", "tests", "build_notebook.py"],
                         capture_output=True, text=True).stdout.strip()
packages = {}
for package in ["numpy", "pandas", "scikit-learn", "lightgbm", "shap", "matplotlib", "seaborn"]:
    packages[package] = version(package)
memory = psutil.Process().memory_info()
peak_memory = getattr(memory, "peak_wset", memory.rss)   # Windows reports the peak, other systems the current use


def by_label(series):
    out = {}
    for label, value in series.items():
        out[str(label)] = float(value)
    return out


candidates = {}
for name in test_score:
    candidates[name] = {"validation_pr_auc": float(val_score[name]), "test_pr_auc": float(test_score[name])}

saved_ranges = {}
for name, (low, high) in gain_ranges.items():
    saved_ranges[name] = {"low": float(low), "high": float(high)}

results = {
    "provenance": {
        "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "runtime_minutes": round((time.time() - RUN_STARTED) / 60),
        "peak_memory_gb": round(peak_memory / 1e9, 1),
        "git_commit": git_commit,
        "uncommitted_code_changes": changed != "",
        "python": platform.python_version(),
        "packages": packages,
    },
    "data": {
        "loans": n_all_loans,
        "snapshot_end": str(loans["posted_time"].max().date()),
        "settled_after_days": SETTLED_AFTER_DAYS,
        "recent_loans_excluded": n_all_loans - len(settled),
        "settled_loans": len(settled),
        "settled_fell_short_share": float(settled["fell_short"].mean()),
        "funded_rate_by_age_days": by_label(funded_by_age["share_funded"]),
        "borrower_paid_before_posting_share": float(paid_first.mean()),
        "no_partner_share_of_missing_money": float(no_partner_money),
        "poverty_score_share_by_name": float(loans["MPI"].notna().mean()),
        "poverty_score_share_by_link": float(loans["MPI_linked"].notna().mean()),
    },
    "split": {
        "fit_loans": int(is_fit.sum()), "validation_loans": int(is_val.sum()),
        "train_loans": int(is_train.sum()), "test_loans": int(is_test.sum()),
        "gap_days": SETTLED_AFTER_DAYS, "validation_starts": str(val_start.date()), "test_starts": str(test_start.date()),
        "fell_short_share": {"fit": float(y[is_fit].mean()), "validation": float(y[is_val].mean()),
                             "test": float(y[is_test].mean())},
        "feature_columns": len(final_columns),
    },
    "plain_rates": {
        "by_term_band": by_label(by_term), "by_amount_band": by_label(by_amount),
        "by_borrower_group": by_label(rates_by_group["borrower_group"]),
        "by_repayment": by_label(rates_by_group["repayment_interval"]),
        "by_sector": by_label(rates_by_group["sector"]),
    },
    "poverty": {
        "share_funded_by_fifth": by_label(funded_by_fifth),
        "provinces": len(provinces), "rank_correlation": float(poverty_rank_corr),
        "validation_pr_auc_with_wider_score": float(wider_poverty_score),
    },
    "models": {"candidates": candidates, "chosen": chosen, "test_roc_auc": float(roc_auc),
               "single_fits_validation": single_fits, "single_fits_test": single_tests,
               "money_reached_at_10pct": by_label(pd.Series(candidate_money)),
               "mean_abs_shap": by_label(drivers.head(12))},
    "shortfall": {
        "test_total_usd": float(shortfall.sum()),
        "model": model_list.to_dict(orient="records"),
        "model_times_amount": weighted_list.to_dict(orient="records"),
        "amount_times_term": simple_list.to_dict(orient="records"),
        "validation_money_at_10pct": by_label(pd.Series(val_money)),
        "gain_over_simple_sort_95pct": saved_ranges,
        "other_ways": other_ways, "pr_auc_older_than_90_days": float(older_average_precision),
    },
    "later_periods": by_label(periods.set_index("from")["average_precision"]),
    "later_periods_fell_short": by_label(periods.set_index("from")["fell_short"]),
    "later_periods_simple_sort": by_label(periods.set_index("from")["simple_sort"]),
    "later_periods_times_random": by_label(periods.set_index("from")["times_better_than_random"]),
    "borrower_groups": group_check.to_dict(orient="index"),
    "calibration": {"brier_raw": float(error_raw), "brier_calibrated": float(error_calibrated),
                    "mean_score_final_model": float(risk.mean()), "mean_score_earlier_model": float(early_test_risk.mean()),
                    "mean_score_calibrated": float(calibrated_risk.mean())},
    "days_to_fund": {"typical_days": float(typical_days), "error_simple": float(days_error_simple),
                     "error_model": float(days_error), "r2": float(days_r2)},
}
with open("outputs/results.json", "w", encoding="utf-8") as results_file:
    json.dump(results, results_file, indent=2)
print(f"saved outputs/results.json after {results['provenance']['runtime_minutes']} minutes, "
      f"{results['provenance']['peak_memory_gb']} GB of memory")
""")

# Number the cells so a rebuild gives a clean git diff
for number, cell in enumerate(cells):
    cell["id"] = f"cell-{number:03d}"
notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python"}}
nbf.write(notebook, NOTEBOOK)
print(f"wrote {NOTEBOOK} with {len(cells)} cells")
