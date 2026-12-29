"""Generate Kiva_Loans_Microfinance_Analytics.ipynb.

This script is the source of the notebook: edit it, regenerate, and execute the
notebook. Never edit the .ipynb by hand.

    python build_notebook.py
    jupyter nbconvert --to notebook --execute Kiva_Loans_Microfinance_Analytics.ipynb \
        --output Kiva_Loans_Microfinance_Analytics.ipynb --ExecutePreprocessor.timeout=3600

The notebook has three parts: Prepare Data, Build Model and Communicate Results.

The tested logic stays in src/: the borrower parsing, the funding target and
the leakage guard (src/features.py) and the shortfall arithmetic
(src/impact.py) are imported, tried on a small example first, then used on the
real data. The notebook writes outputs/results.json, which tests/ checks the
README against.
"""
import nbformat as nbf

NOTEBOOK = "Kiva_Loans_Microfinance_Analytics.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    # Two markdown blocks in a row become one cell: the reading of a result and the next step's heading
    if cells and cells[-1]["cell_type"] == "markdown":
        cells[-1]["source"] = cells[-1]["source"] + "\n\n" + text.strip()
    else:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


def step(number, title, instruction, term=None, meaning=None):
    # A step heading: what to do and why, plus a definition where the step needs a new term
    text = f"### Step {number}: {title}\n\n{instruction.strip()}"
    if term:
        text += f"\n\n**{term[0].upper() + term[1:]}** {meaning.strip()}"
    md(text)


# =====================================================================
# OPENING
# =====================================================================
md("""
# Kiva Microloan Funding Risk: which new loans will fall short?

**The business question.** Kiva is a crowdfunding site for microloans. A field partner (a local lender such as a
microfinance institution) posts a small loan for a borrower, and members of the public fund it a few dollars at a
time. Some loans never reach their target. The partner has usually paid the borrower already (Step 1.4), so it then has
less money to lend to the next person. Can the loans that will fall short be spotted on the day they are posted, and
does that risk fall hardest on the poorest regions?

**Who acts on the answer.** A platform's partner-support team, or an impact funder's matching-fund desk, can help a
few loans each day (feature them, add matching money, ask the partner to change the terms) but not all of them. This
notebook builds a ranking they can work down from the riskiest end as far as their time allows. Missing a loan that
then falls short costs the partner money; reviewing a loan that would have been funded anyway costs only staff time.

**The data.** 671,205 Kiva loans posted up to 26 Jul 2017, from Kaggle's "Data Science for Good: Kiva Crowdfunding"
dataset, plus Kiva's regional poverty file and its link from loan regions to poverty-index provinces.

**The finished result.**

- The chosen model scores a test PR-AUC of 0.374 for the at-risk class, against a base rate of 4.6%: about eight
  times what a random ranking scores (Step 2.12).
- Reviewing the riskiest 10% of test loans reaches 76% of the $5,797,550 they fell short; that list holds 62% of the
  loans that went unfunded at a precision of 28.7% (Step 3.11).
- The model ranks all-male loans less well than all-female loans (ROC-AUC 0.850 against 0.930), a gap to check before
  the score decides who gets help (Step 2.20).
- Poverty is only weakly related to funding: the least poor and the poorest fifths of loans are both funded a little
  less often than the middle (Step 1.47).

All findings are correlational, not causal: this is one snapshot of the platform. Every number above is printed by a
cell below and written to `outputs/results.json`.
""")

md("""
---
# Part 1: Prepare Data
""")


step("1.1", "Load the libraries and settings", """
Everything the notebook uses, one random seed, and one style for the charts.
""")

code('''
# sys: lets Python find the project's own modules in src/
import sys
# time: the clock that measures how long the whole notebook takes
import time
# warnings: hides two harmless start-up messages from SHAP in Step 1.1
import warnings
# Path: builds file paths that work on Windows, macOS and Linux
from pathlib import Path

# LightGBM: the gradient-boosting library behind two of the four candidate models
import lightgbm as lgb
# Matplotlib: the charts
import matplotlib.pyplot as plt
# NumPy: arrays and maths
import numpy as np
# pandas: tables
import pandas as pd
# Plotly Express: the province map in Step 1.49
import plotly.express as px
# seaborn: one consistent chart style
import seaborn as sns
# Image and display: show the saved map as a picture, which GitHub can render
from IPython.display import Image, display

# The reliability curve used to judge calibration in Step 2.27
from sklearn.calibration import calibration_curve
# Two tree ensembles: a classifier for funding risk and a regressor for days to fund
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
# TF-IDF: turns loan descriptions into word columns
from sklearn.feature_extraction.text import TfidfVectorizer
# Isotonic regression: the calibrator tried in Step 2.23
from sklearn.isotonic import IsotonicRegression
# Logistic regression: the simplest of the four candidates
from sklearn.linear_model import LogisticRegression
# The scores used to compare models and forecasts
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             mean_absolute_error, precision_recall_curve, r2_score, roc_auc_score)
# make_pipeline chains the scaler and the logistic regression into one model
from sklearn.pipeline import make_pipeline
# StandardScaler puts every feature on the same scale before the logistic regression
from sklearn.preprocessing import StandardScaler

# SHAP warns that the notebook has no progress-bar widgets
warnings.filterwarnings("ignore", message="IProgress not found")
# SHAP notes the output format of LightGBM's binary classifier
warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
# SHAP mentions that NumPy's global random generator was seeded
warnings.filterwarnings("ignore", message="The NumPy global RNG was seeded")
# Imported after the filters, so its start-up warnings stay hidden
import shap

# The start time, used for the run time in the results file (Step 3.13)
RUN_STARTED = time.time()
# One seed for every model below
RANDOM_STATE = 42
# NumPy's own random draws repeat on every run
np.random.seed(RANDOM_STATE)
# Print up to 30 columns of a table before abbreviating
pd.set_option("display.max_columns", 30)
# Let printed tables run 200 characters wide
pd.set_option("display.width", 200)
# A light grid behind every chart
sns.set_theme(style="whitegrid", context="notebook")

# Let Python find the modules in the src folder next to this notebook
sys.path.insert(0, str(Path.cwd() / "src"))

# From src/features.py: the column lists, the borrower parsing, the target and the leakage guard
from features import (
    CATEGORICAL_COLUMNS,     # columns one-hot encoded before modelling
    LEAKY_COLUMNS,           # columns that only exist after a loan is funded
    POSTING_TIME_FEATURES,   # everything known when a loan is posted
    LeakageError,            # the error the leakage guard raises
    add_borrower_features,   # parses borrower_genders into counts
    assert_no_leakage,       # raises if a leaky column reaches the model
    mark_fully_funded,       # the target: funded_amount >= loan_amount
)
# From src/impact.py: the business-impact arithmetic used in Part 3
from impact import funding_shortfall, shortfall_capture
''')

md("""
## 1A. Inspect and clean the raw data

### Inspect: what is in the files, and what is wrong with them?
""")

step("1.2", "Read the loans exactly as they come", """
Nothing is cleaned yet. Only the three time columns are read as dates.
""")

code("""
raw_loans = pd.read_csv("data/kiva_loans.csv", parse_dates=["posted_time", "disbursed_time", "funded_time"])
raw_loans.info(show_counts=True)
raw_loans.head()
""")

md("""
Each row is one loan. `loan_amount` is what was asked for and `funded_amount` is what lenders put in. `borrower_genders` lists
one entry per borrower, so a group loan reads "female, female, male".
""")

step("1.3", "Count the gaps", """
Which columns are missing values, and do the loans with gaps behave differently from the rest?
""")

code("""
missing_counts = raw_loans.isna().sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
print(missing_counts.to_string())
print("countries with no country code:", list(raw_loans.loc[raw_loans["country_code"].isna(), "country"].unique()))

reached_target = raw_loans["funded_amount"] >= raw_loans["loan_amount"]
no_gender = raw_loans["borrower_genders"].isna()
print(f"loans that reached their target: {reached_target[no_gender].mean():.1%} without a gender, "
      f"{reached_target[~no_gender].mean():.1%} with one")
""")

md("""
- The missing country code is Namibia. Its code is "NA", which pandas reads as "not available". Nothing is really missing.
- `funded_time` is empty for loans that never reached their target, as expected.
- Loans without a borrower gender reached their target less often. So a gap here says something about the loan, and dropping
  those rows would hide some of the loans I am looking for.
""")

step("1.4", "Look for values that cannot be right", """
Repeated loans, impossible amounts, and dates in the wrong order.
""")

code("""
print("repeated loan ids:               ", int(raw_loans["id"].duplicated().sum()))
print("identical apart from the id:     ", int(raw_loans.drop(columns="id").duplicated().sum()))
print("asks for zero or less:           ", int((raw_loans["loan_amount"] <= 0).sum()))
print("raised nothing at all:           ", int((raw_loans["funded_amount"] == 0).sum()))
print("raised more than it asked for:   ", int((raw_loans["funded_amount"] > raw_loans["loan_amount"]).sum()))
print("funded before it was posted:     ", int((raw_loans["funded_time"] < raw_loans["posted_time"]).sum()))
print("reached target, no funding date: ", int((reached_target & raw_loans["funded_time"].isna()).sum()))
paid_out_first = (raw_loans["disbursed_time"] < raw_loans["posted_time"]).mean()
print(f"paid to the borrower before it was posted: {paid_out_first:.1%}")
paid_out_first_short = (raw_loans["disbursed_time"] < raw_loans["posted_time"])[~reached_target].mean()
print(f"the same, for loans that fell short:       {paid_out_first_short:.1%}")
raw_loans[["loan_amount", "funded_amount", "term_in_months", "lender_count"]].describe()
""")

md("""
Only a handful of rows are odd, but the last line changes how I read the whole project. **In 93% of loans the borrower already
had the money before the loan appeared on Kiva,** and it is almost as common (91%) among loans that fell short. The local partner
pays first and Kiva's lenders fill the gap afterwards. So falling short usually does not mean the borrower got nothing. My
reading is that the partner is left with less money to lend next. The data does not show that part.
""")

step("1.5", "Read the poverty file",
     "Read the regional poverty file in full with `pd.read_csv`; it is small.",
     "what is the MPI?",
     "The Multidimensional Poverty Index, published by the Oxford Poverty and Human Development Initiative (OPHI) "
     "with the UNDP, scores a region from 0 to 1 on deprivations in health, education and living standards; "
     "higher means poorer.")

code("""
# One row per region, with its MPI and a map point
raw_mpi = pd.read_csv("data/kiva_mpi_region_locations.csv")
# How many rows actually carry a poverty score
mpi_scored = raw_mpi["MPI"].notna().sum()

# The table's size, and the scored rows
print(raw_mpi.shape, "| rows with an MPI score:", mpi_scored)
# Show the columns the analysis uses
raw_mpi[["LocationName", "country", "region", "MPI", "lat", "lon"]].head()
""")

md("""
Only 984 of the 2,772 rows carry an MPI score; the rest are empty rows in the upstream file. `LocationName` names a
province together with its country ("Badakhshan, Afghanistan"), which is the key Kiva's region link uses.
""")

step("1.6", "Read Kiva's region link file",
     "Read `loan_themes_by_region.csv`, where Kiva links the region written on a loan to a poverty-index province "
     "(column `mpi_region`).")

code("""
# Kiva's link table, read in full (about 5 MB)
raw_themes = pd.read_csv("data/loan_themes_by_region.csv")
# Rows that name a poverty-index province
themes_linked = raw_themes["mpi_region"].notna().sum()

# The table's size, and the rows with a link
print(raw_themes.shape, "| rows with a linked province:", themes_linked)
# Show the three columns the link uses
raw_themes[["country", "region", "mpi_region"]].head()
""")

step("1.7", "Write a function that finds misplaced map points",
     "Write `find_misplaced`, which flags a region whose map point lies far from the rest of its country, and try "
     "it on four made-up points.")

code("""
# Flag a region whose point is far from its country's other points
def find_misplaced(mpi):
    # The map point of every region
    coords = mpi[["lat", "lon"]]
    # Each country's median point, repeated on every row of that country
    country_median = coords.groupby(mpi["country"]).transform("median")
    # How far each region sits from its country's median point
    offset = (coords - country_median).abs()
    # The robust standard deviation of that distance within each country
    spread = offset.groupby(mpi["country"]).transform("median") * 1.4826
    # The limit: five robust standard deviations, and never less than 10 degrees
    limit = np.maximum(10, 5 * spread)
    # True where the point is beyond the limit in latitude or in longitude
    return (offset["lat"] > limit["lat"]) | (offset["lon"] > limit["lon"])


# Four made-up regions of one country: three at the same spot and one 50 degrees away
toy_points = pd.DataFrame({"country": ["A", "A", "A", "A"], "lat": [0.0, 0.0, 0.0, 50.0], "lon": [0.0, 0.0, 0.0, 50.0]})
# Which of the four the function flags
toy_flags = find_misplaced(toy_points)
# The flags, one per made-up region
print(list(toy_flags))
""")

md("""
The 10-degree minimum stops a country whose regions sit close together from flagging every small offset.
""")

step("1.8", "Find the misplaced points in the poverty file",
     "Keep one row per country and region, then run `find_misplaced` on it.")

code("""
# One row per country and region, with its MPI and map point
mpi_regions = raw_mpi[["country", "region", "MPI", "lat", "lon"]].drop_duplicates(subset=["country", "region"])
# True for the regions whose map point is far from the rest of their country
misplaced = find_misplaced(mpi_regions)
# How many points were flagged
n_misplaced = int(misplaced.sum())
# How many regions have a map point at all
n_located = int(mpi_regions["lat"].notna().sum())

# The flag series and the three counts
print(f"regions: {len(mpi_regions):,}, with a map point: {n_located}, flagged: {n_misplaced}")
""")

md("""
94 of the 892 regions with a map point are flagged; Step 1.40 lists some of them.

### What I found, and what I did about it

| What I found | What I do | Why |
|---|---|---|
| 56,800 loans have no region | Keep the loans, leave their poverty score empty | They are still loans. I say how many the poverty results cover |
| 4,221 loans have no borrower gender | Keep, with an unknown female share | They fall short more often, so dropping them would hide risk |
| 4,232 loans have no description | Use an empty text | The text steps need a value in every row |
| Namibia has no country code | Nothing | I use the country name, which is complete |
| 2 loans raised more than they asked for | Count them as funded | They reached their target |
| 4 loans have a funding date that is missing or too early | Keep | I use the amounts, not this date, to decide who reached the target |
| 94 regions sit far from their own country | Blank the map point, keep the poverty score | The location is wrong, not the score |
| Loans posted near the end of the data | Leave them out of the outcome | They were still raising money. Step 1.27 measures this |
""")

md("""
### Clean: turn the raw files into one table
""")

step("1.9", "Set the column types and the two constants",
     "Choose a type for each loan column, and name the censoring window and the time-trend column.")

code("""
# The type to read each loan column as: repeated text as category, numbers as compact integers and floats
LOAN_DTYPES = {
    "id": "int32",
    "activity": "category",
    "sector": "category",
    "country_code": "category",
    "country": "category",
    "region": "category",
    "currency": "category",
    "partner_id": "float32",
    "term_in_months": "float32",
    "lender_count": "int32",
    "repayment_interval": "category",
}
# The four timestamp columns, parsed as dates
TIMESTAMPS = ["posted_time", "disbursed_time", "funded_time", "date"]
# A loan's outcome counts as known 60 days after it was posted (Step 1.27 shows why)
CENSOR_DAYS = 60
# The name of the time-trend feature: months since the first loan in the data
TREND_COLUMN = "months_since_start"

# How many columns get a set type, and the two constants
print(len(LOAN_DTYPES), "columns typed | CENSOR_DAYS:", CENSOR_DAYS, "| TREND_COLUMN:", TREND_COLUMN)
""")

step("1.10", "Write `wrangle_mpi` for the poverty file",
     "Fold the poverty cleaning into one function that returns the exact-join lookup, one cleaned map point per "
     "province, and each province's MPI.")

code("""
# Read and clean the poverty file; return the lookup, the province points and the province scores
def wrangle_mpi(filepath):
    # Read the poverty file
    raw = pd.read_csv(filepath)

    # 1. Exact-join lookup: one row per country and region
    lookup = raw[["country", "region", "LocationName", "MPI", "lat", "lon"]].drop_duplicates(subset=["country", "region"])

    # 2. Blank out the map points that are mis-keyed upstream; keep their MPI values
    lookup.loc[find_misplaced(lookup), ["lat", "lon"]] = np.nan

    # 3. One cleaned point per poverty-index province ("Punjab, Pakistan"), for the province map
    province_coords = (lookup.dropna(subset=["LocationName", "lat"]).drop_duplicates("LocationName")
                       .set_index("LocationName")[["lat", "lon"]])

    # 4. Each province's MPI, for Kiva's region link in wrangle_link
    mpi_by_location = (raw.dropna(subset=["MPI", "LocationName"])
                       .drop_duplicates("LocationName")
                       .set_index("LocationName")["MPI"])

    # The lookup no longer needs the province name
    return lookup.drop(columns="LocationName"), province_coords, mpi_by_location


""")

step("1.11", "Run `wrangle_mpi`",
     "Build the three poverty tables and look at each one's size.")

code("""
# The exact-join lookup, the province map points and the province MPI scores
mpi_lookup, province_coords, mpi_by_location = wrangle_mpi("data/kiva_mpi_region_locations.csv")

# The size of each of the three results
print("mpi_lookup", mpi_lookup.shape, "| province_coords", province_coords.shape, "| mpi_by_location", mpi_by_location.shape)
# Show the start of the lookup
mpi_lookup.head()
""")

step("1.12", "Write `wrangle_link` for Kiva's region link",
     "Write a function that gives each loan region the poverty-index province Kiva links it to most often, and "
     "that province's MPI.")

code("""
# Read Kiva's link file; return one linked province and its MPI per loan region
def wrangle_link(filepath, mpi_by_location):
    # Read only the three columns the link needs
    themes = pd.read_csv(filepath, usecols=["country", "region", "mpi_region"])
    # Drop rows that name no province
    themes = themes.dropna(subset=["mpi_region"])

    # 1. The most common poverty-index province for each loan region
    rows = []
    for (country, region), group in themes.groupby(["country", "region"]):
        most_common = group["mpi_region"].mode().iloc[0]
        rows.append({"country": country, "region": region, "mpi_region": most_common})
    link = pd.DataFrame(rows)

    # 2. That province's MPI ("Punjab, Pakistan" -> its MPI)
    link["MPI_linked"] = link["mpi_region"].map(mpi_by_location)

    # Keep the four columns the loans table will receive
    return link[["country", "region", "mpi_region", "MPI_linked"]]

""")

step("1.13", "Run `wrangle_link`",
     "Build the link table and count the loan regions that reach a poverty score through it.")

code("""
# One row per loan region: its linked province and that province's MPI
link = wrangle_link("data/loan_themes_by_region.csv", mpi_by_location)
# Loan regions whose linked province has a score
regions_with_linked_mpi = link["MPI_linked"].notna().sum()

# The table's size, and the regions with a score
print(link.shape, "| loan regions with a linked MPI:", regions_with_linked_mpi)
# Show the start of the link table
link.head()
""")

step("1.14", "Write `wrangle` for the loans file",
     "Fold everything so far into one function with seven numbered blocks: read, borrowers, target, censoring, "
     "text, poverty and calendar.")

code("""
# Read the loans and add every column the analysis needs
def wrangle(filepath, mpi_lookup, link):
    # 1. Read the loans: repeated text as category, the four timestamps as dates
    df = pd.read_csv(filepath, dtype=LOAN_DTYPES, parse_dates=TIMESTAMPS)
    df["funded_amount"] = df["funded_amount"].astype("float32")
    df["loan_amount"] = df["loan_amount"].astype("float32")
    n_loans = len(df)

    # 2. Borrowers: counts of male and female borrowers, and the female share
    df = add_borrower_features(df)

    # 3. Target: 1 if funded_amount >= loan_amount
    df["fully_funded"] = mark_fully_funded(df)

    # 4. Censoring: days from posting to the end of the data; the outcome is known after CENSOR_DAYS
    df["age_days"] = (df["posted_time"].max() - df["posted_time"]).dt.days
    df["settled"] = df["age_days"] > CENSOR_DAYS

    # 5. Text: empty string for a missing description, and its length
    df["use"] = df["use"].fillna("")
    df["use_len"] = df["use"].str.len().astype("int32")

    # 6. Poverty: the exact-join MPI, then the MPI through Kiva's region link
    df = df.merge(mpi_lookup, on=["country", "region"], how="left", validate="many_to_one")
    df = df.merge(link, on=["country", "region"], how="left", validate="many_to_one")

    # 7. Calendar: month and weekday of posting, and months since the first loan (the time trend)
    df["post_month"] = df["posted_time"].dt.month.astype("int8")
    df["post_dow"] = df["posted_time"].dt.dayofweek.astype("int8")
    df[TREND_COLUMN] = ((df["posted_time"] - df["posted_time"].min()).dt.days / 30.4375).astype("float32")

    # The joins must add columns, never rows
    assert len(df) == n_loans, "a join added rows"
    return df

""")

step("1.15", "Build the loan table",
     "Run `wrangle` on the full loans file; this is the slowest cell in Part 1 (about a minute).")

code("""
# Read and clean every loan
df = wrangle("data/kiva_loans.csv", mpi_lookup, link)
# The table's memory footprint in megabytes
df_megabytes = df.memory_usage(deep=True).sum() / 1e6

# The loan table's size and memory use
print(df.shape, f"{df_megabytes:.1f} MB")
# Show the first five loans after cleaning
df.head()
""")

md("""
Each row is one loan. The first twenty columns come straight from the CSV; the rest were added by `wrangle`: the
borrower counts, the target and censoring flags, the description length, the two poverty scores with their map
point, and the calendar features.
""")

step("1.16", "Name the censoring variables",
     "Give the settled flag, the loan age and the last posting date their own names, since many later steps use "
     "them.")

code("""
# True when the outcome is known: posted more than CENSOR_DAYS before the snapshot
settled = df["settled"]
# Days between posting and the snapshot
age_days = df["age_days"]
# The last posting date in the data
snapshot_end = df["posted_time"].max()

# The settled flag's length, the snapshot date and the settled count
print(settled.shape, "| snapshot ends:", snapshot_end.date(), f"| settled: {settled.sum():,}")
""")

# ---------------------------------------------------------------------
# 1B. Explore the loans
# ---------------------------------------------------------------------
md("""
## 1B. Explore the loans

How large are the loans, what are they for, and where do they go?
""")

step("1.17", "Summarise the loan amounts",
     "Print the count, mean, spread and percentiles of `loan_amount`.")

code(r"""
# Summary statistics of the amount each loan asked for
amount_summary = df["loan_amount"].describe()

# Show the eight statistics
amount_summary
""")

step("1.18", "Plot the distribution of loan amounts",
     "Draw the raw amounts capped at the 99th percentile, and the amounts on a log scale, side by side.")

code(r"""
# The 99th percentile: 99% of loans ask for this much or less
amount_cap = df["loan_amount"].quantile(0.99)
# Two empty charts side by side for the amounts
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: amounts, with everything above the cap drawn at the cap
axes[0].hist(df["loan_amount"].clip(upper=amount_cap), bins=50)
# Name the left chart and its axes
axes[0].set(title="Loan amount distribution (99th pct clipped)", xlabel="Loan amount (USD)", ylabel="Number of loans")
# Right: log(1 + amount), which pulls in the long tail
axes[1].hist(np.log1p(df["loan_amount"]), bins=50)
# Name the right chart and its axes
axes[1].set(title="log1p(loan_amount)", xlabel="log(1 + loan amount in USD)", ylabel="Number of loans")
# Stop the two charts' labels from overlapping
plt.tight_layout()
# Draw the histograms
plt.show()

# The cap used on the left chart
print(f"99th percentile of loan_amount: ${amount_cap:,.0f}")
""")

md("""
The amounts are right-skewed: the median loan is $500, the mean $842 is pulled up by a long tail, and the largest is
$100,000. On the log scale the shape is close to symmetric.
""")

step("1.19", "Count loans by sector",
     "Count the loans in each of the 15 sectors.")

code(r"""
# Loans per sector, largest first
top_sectors = df["sector"].value_counts().head(15)

# Show the fifteen sectors
top_sectors
""")

step("1.20", "Plot loans by sector",
     "Show the sector counts as a horizontal bar chart, largest at the top.")

code(r"""
# An empty chart for the sectors
fig, ax = plt.subplots(figsize=(9, 6))
# One bar per sector; sorting smallest first puts the largest at the top
top_sectors.sort_values().plot(kind="barh", ax=ax)
# Name the sector chart and its axes
ax.set(title="Loan count by sector", xlabel="Number of loans", ylabel="Sector")
# Keep the sector names inside the figure
plt.tight_layout()
# Draw the sector bars
plt.show()
""")

md("""
Agriculture (180,302 loans), Food (136,657) and Retail (124,494) together hold about two thirds of all loans; the
smallest sectors, Entertainment and Wholesale, have fewer than 1,000 each.
""")

step("1.21", "Count loans by country",
     "Count the loans in the 15 largest countries.")

code(r"""
# Loans per country, the 15 largest
top_countries = df["country"].value_counts().head(15)

# Show the fifteen countries
top_countries
""")

step("1.22", "Plot loans by country",
     "Show the country counts as a horizontal bar chart.")

code(r"""
# An empty chart for the countries
fig, ax = plt.subplots(figsize=(9, 6))
# One bar per country, the largest at the top
top_countries.sort_values().plot(kind="barh", ax=ax)
# Name the country chart and its axes
ax.set(title="Loan count by country (top 15)", xlabel="Number of loans", ylabel="Country")
# Keep the country names inside the figure
plt.tight_layout()
# Draw the country bars
plt.show()
""")

md("""
Lending is concentrated. The Philippines alone has 160,441 loans, about one in four and more than twice Kenya's
75,825; the top five countries hold about half of all loans. Any country-level result is dominated by these few.
""")

step("1.23", "Look at the borrower counts",
     "Summarise the borrower counts that `wrangle` read from `borrower_genders`.")

code(r"""
# Loans where no borrower could be parsed (genders missing)
no_parsed_borrower = (df["n_borrowers"] == 0).sum()
# The female share of the middle loan
median_female_share = df["pct_female"].median()

# The two figures
print(f"loans with 0 parsed borrowers: {no_parsed_borrower:,} | median female share per loan: {median_female_share:.2%}")
# Summarise the four borrower columns
df[["n_male", "n_female", "n_borrowers", "pct_female"]].describe()
""")

md("""
The 4,221 loans with no parsed borrower are exactly the ones whose `borrower_genders` is missing (Step 1.3). Most
loans have a single female borrower, so the median female share is 100%.
""")

step("1.24", "Count the repayment schedules",
     "Count how many loans are repaid monthly, irregularly, in one bullet payment, or weekly.",
     "what is a bullet loan?",
     "A loan repaid in one sum at the end of its term rather than in instalments; farmers often repay after the "
     "harvest.")

code(r"""
# Loans per repayment schedule
repayment_counts = df["repayment_interval"].value_counts()

# Show the four schedules
repayment_counts
""")

step("1.25", "Count the loans posted each month",
     "Group the loans by calendar month of posting.")

code(r"""
# Loans posted per calendar month
monthly = df.set_index("posted_time").resample("MS").size()

# The result's length, and the first and last months
print(monthly.shape, "| first:", monthly.index[0].date(), monthly.iloc[0],
      "| last:", monthly.index[-1].date(), monthly.iloc[-1])
""")

step("1.26", "Plot the schedules and the monthly volume",
     "Draw the two counts side by side.")

code(r"""
# Two empty charts side by side for schedules and months
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: one bar per repayment schedule
repayment_counts.plot(kind="bar", ax=axes[0])
# Name the schedule chart and its axes
axes[0].set(title="Repayment interval", xlabel="Repayment interval", ylabel="Number of loans")
# Right: a line of loans posted per month
monthly.plot(ax=axes[1])
# Name the monthly chart and its axes
axes[1].set(title="Loans posted per month", xlabel="Month posted", ylabel="Loans posted per month")
# Keep the two charts from overlapping
plt.tight_layout()
# Draw the bar chart and the line
plt.show()
""")

md("""
Most loans are repaid monthly, then on an irregular schedule; bullet loans are a smaller group and weekly loans are
rare. Volume grew from about 12,000 loans a month in early 2014 to about 18,000 by 2017, with a dip every January. The
sharp drop at the end is not real: the data stops partway through July 2017, so the last month holds only 3,706
loans.
""")

# ---------------------------------------------------------------------
# 1C. Explore the outcome
# ---------------------------------------------------------------------
md("""
## 1C. Explore the outcome: which loans go unfunded?

Both questions are about whether a loan gets funded, so the outcome is examined before any model is built. A model's
later findings should first show up here as plain differences in funding rates; if the model leans on a feature that
shows no difference here, that is worth questioning.
""")

step("1.27", "Measure the censoring",
     "Tabulate the funded rate by how many days before the end of the data each loan was posted.",
     "what is right-censoring?",
     "The data is a snapshot taken on one day, so a loan posted a week earlier may still be raising money: it is "
     "\"not funded yet\", not \"not funded\", and its true outcome is cut off (censored).")

code(r"""
# The band of each loan's age at the snapshot
age_band = pd.cut(age_days, [-1, 7, 14, 21, 30, 45, 60, 90, 10**6],
                  labels=["0-7", "8-14", "15-21", "22-30", "31-45", "46-60", "61-90", ">90"])
# The funded rate and the number of loans in each age band
censoring = df.groupby(age_band, observed=True)["fully_funded"].agg(funded_rate="mean", loans="size")

# The table's size, and the snapshot date it is measured from
print(censoring.shape, f"| snapshot ends {snapshot_end.date()}")
# The funded rate by days between posting and snapshot
print(censoring.to_string(float_format="{:.3f}".format))
""")

md("""
Loans posted in the last three weeks show funded rates between 15% and 35%, against more than 90% for loans older
than 60 days. Counting them as "not funded" would fill the at-risk class with loans that were still raising money, so
from here on only **settled** loans, posted more than 60 days before the end of the data, are used for the outcome.
""")

step("1.28", "Count the settled loans",
     "Count the loans excluded as too recent, and the share of settled loans that went unfunded.",
     "what is a base rate?",
     "The share of loans that have the outcome you are looking for; a model that guesses at random finds unfunded "
     "loans at exactly this rate, so every model is judged against it.")

code(r"""
# Loans too recent to have a known outcome
recent_excluded = (~settled).sum()
# The share of settled loans that were not fully funded
settled_unfunded_share = 1 - df.loc[settled, "fully_funded"].mean()

# The excluded count and its share of all loans
print(f"Excluded {recent_excluded:,} loans ({(~settled).mean():.1%}) posted within {CENSOR_DAYS} days of the snapshot.")
# The settled count and how many of them fell short
print(f"Settled loans: {settled.sum():,}, of which {settled_unfunded_share:.1%} not fully funded")
""")

step("1.29", "Build the outcome table",
     "Keep the settled loans and the columns this section compares, and add a `not_funded` column so the at-risk "
     "outcome reads as 1.")

code(r"""
# Settled loans, with the columns compared below
outcome = df.loc[settled, ["fully_funded", "term_in_months", "loan_amount", "sector",
                           "repayment_interval", "n_male", "n_female"]].copy()
# 1 for a loan that went unfunded
outcome["not_funded"] = 1 - outcome["fully_funded"]
# The unfunded share across all settled loans: the reference line in later charts
overall_unfunded = outcome["not_funded"].mean()

# The table's size, and the overall unfunded share
print(outcome.shape, f"| not fully funded, all settled loans: {overall_unfunded:.1%}")
# Show the first settled loans
outcome.head()
""")

step("1.30", "Cut loan term and amount into bands",
     "Cut each of the two columns into six bands of roughly equal size.")

code(r"""
# Six bands of loan term
outcome["term_band"] = pd.qcut(outcome["term_in_months"], 6, duplicates="drop")
# Six bands of loan amount
outcome["amount_band"] = pd.qcut(outcome["loan_amount"], 6, duplicates="drop")

# How many loans fall in each term band
outcome["term_band"].value_counts(sort=False)
""")

step("1.31", "Tabulate the unfunded share by band",
     "Average `not_funded` within each band of term and of amount.")

code(r"""
# Unfunded share and loan count per term band
by_term = outcome.groupby("term_band", observed=True)["not_funded"].agg(not_funded_share="mean", loans="size")
# Unfunded share and loan count per amount band
by_amount = outcome.groupby("amount_band", observed=True)["not_funded"].agg(not_funded_share="mean", loans="size")

# The term table
print(by_term.to_string(float_format="{:.3f}".format))
# The amount table
print(by_amount.to_string(float_format="{:.3f}".format))
""")

step("1.32", "Plot the unfunded share by term and by amount",
     "Draw both tables as bar charts with the overall share as a dashed line.")

code(r"""
# Draw one band table as bars, with the all-loan share as a dashed line
def plot_unfunded_share(ax, table, xlabel):
    # One bar per band, as a percentage
    (table["not_funded_share"] * 100).plot(kind="bar", ax=ax, color="#2b6cb0")
    # The share across all settled loans
    ax.axhline(overall_unfunded * 100, color="#a0aec0", ls="--", lw=1, label="All settled loans")
    # Name the horizontal axis after the banded column, and the vertical axis after the share
    ax.set(xlabel=xlabel, ylabel="Not fully funded (%)")
    # Tilt the band labels so they do not collide
    ax.tick_params(axis="x", rotation=30)
    # A legend without a box
    ax.legend(frameon=False)


# Two charts side by side, sharing one vertical scale
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
# Left: the term bands
plot_unfunded_share(axes[0], by_term, "Loan term (months)")
# Right: the amount bands
plot_unfunded_share(axes[1], by_amount, "Loan amount (USD)")
# Title the term chart
axes[0].set_title("Unfunded share by loan term")
# Title the amount chart
axes[1].set_title("Unfunded share by loan amount")
# Keep the tilted labels inside the figure
plt.tight_layout()
# Draw both band charts
plt.show()
""")

md("""
**What the outcome shows.** The two strongest drivers the model finds later (section 3A) are already visible here.
Loans of 8 months or less almost never go unfunded (0.3%), while loans longer than 18 months go unfunded 15.6% of the
time, about two and a half times the 6.4% average. Amount runs the same way: 0.1% for loans of $225 or less, 14.6%
above $1,250. Each chart looks at one variable at a time, so it cannot say how much of the term effect is really an
amount effect; the model weighs them together, and SHAP in section 3A separates them.
""")

step("1.33", "Label each loan's borrower group",
     "Group borrowers as all female, all male, mixed (group loans with both), or unknown (genders missing).")

code(r"""
# all female / all male / mixed / unknown, from the parsed gender counts
def borrower_group(frame):
    # Start every loan as "mixed"
    group = pd.Series("mixed", index=frame.index)
    # No parsed borrower: unknown
    group[frame["n_male"] + frame["n_female"] == 0] = "unknown"
    # Only women
    group[(frame["n_male"] == 0) & (frame["n_female"] > 0)] = "all female"
    # Only men
    group[(frame["n_female"] == 0) & (frame["n_male"] > 0)] = "all male"
    return group


# Label every settled loan
outcome["borrower_group"] = borrower_group(outcome)
# Settled loans in each borrower group
group_counts = outcome["borrower_group"].value_counts()
# Show the four group sizes
group_counts
""")

step("1.34", "Compare the repayment schedules",
     "Write `unfunded_by`, which tabulates the unfunded share for any column, and apply it to the repayment "
     "schedule.")

code(r"""
# The unfunded share, loan count and relative rate for each value of one column
def unfunded_by(col, min_loans=1000):
    # Unfunded share and loan count per value of col
    table = outcome.groupby(col, observed=True)["not_funded"].agg(not_funded_share="mean", loans="size")
    # Drop groups too small to trust
    table = table[table["loans"] >= min_loans]
    # Each group's share relative to all settled loans
    table["vs_overall"] = table["not_funded_share"] / overall_unfunded
    return table.sort_values("not_funded_share", ascending=False)


# The schedule table
by_schedule = unfunded_by("repayment_interval")
# Show the schedule table with three decimals
print(by_schedule.to_string(float_format="{:.3f}".format))
""")

step("1.35", "Compare the borrower groups",
     "Apply `unfunded_by` to the borrower groups from Step 1.33.")

code(r"""
# The borrower-group table
by_group = unfunded_by("borrower_group")
# Show the borrower-group table with three decimals
print(by_group.to_string(float_format="{:.3f}".format))
""")

step("1.36", "Compare the sectors",
     "Apply `unfunded_by` to the sectors.")

code(r"""
# The sector table
by_sector = unfunded_by("sector")
# Show the sector table with three decimals
print(by_sector.to_string(float_format="{:.3f}".format))
""")

md("""
**Schedules, borrowers and sectors.** Bullet loans go unfunded 13.7% of the time, more than twice the average, against
2.2% for irregular schedules. Loans to all-male borrowers go unfunded 14.5% of the time, 2.3 times the average,
against 3.9% for all-female borrowers, who hold 468,410 of the 645,083 settled loans. Housing (11.3%) and
Transportation (10.1%) are the riskiest sectors; Arts and Manufacturing almost always fund.

These are raw rates, one variable at a time. All-male loans may also differ in amount, term or country, so the gap
alone does not show that lenders prefer women. The 4,205 loans with no recorded genders go unfunded 15.9% of the
time, so a missing value carries information here; the model can pick it up through `n_borrowers` being 0.
""")

# ---------------------------------------------------------------------
# 1D. Explore the text
# ---------------------------------------------------------------------
md("""
## 1D. Explore the text: what are these loans for?

`use` is a free-text field ("to buy seasonal, fresh fruits to sell"). This section is exploratory only: the
vocabulary fitted here, on every loan, is not used by the model. The model's text features are refitted on the
training period alone in Step 1.55, so it never learns words from the loans it is tested on.
""")

step("1.37", "Find the words that characterise the descriptions",
     "Fit a 30-term vocabulary of single words and two-word phrases, English stop words removed, each in at least "
     "50 descriptions.",
     "what is TF-IDF?",
     "Term frequency times inverse document frequency: a word scores high in a description when it appears there "
     "but is rare across all descriptions, so filler words score low.")

code(r"""
# A 30-term vocabulary over all loans; exploratory only, not a model input
tfidf_eda = TfidfVectorizer(max_features=30, stop_words="english", ngram_range=(1, 2), min_df=50)
# Learn the vocabulary and score every description: one row per loan, one column per term
eda_matrix = tfidf_eda.fit_transform(df["use"])
# The 30 terms, in alphabetical order
eda_terms = tfidf_eda.get_feature_names_out()

# The matrix's size, and the first 15 terms
print(eda_matrix.shape, "| first 15 terms:", list(eda_terms[:15]))
""")

step("1.38", "Count the loans that use each term",
     "Count how many descriptions contain each vocabulary term.")

code(r"""
# Number of loans containing each term: count the non-zero cells in each column
loans_per_term = pd.Series(np.asarray((eda_matrix > 0).sum(axis=0)).ravel(), index=eda_terms, name="loans_using_term")
# The exploratory matrix is no longer needed
del eda_matrix

# Show the ten most used terms
loans_per_term.sort_values(ascending=False).head(10)
""")

md("""
"buy" appears in 388,683 descriptions, more than half of all loans, followed by "purchase" and "sell": most loans pay
for stock or inputs that will be resold or used to earn income.
""")

step("1.39", "Find each large sector's own vocabulary",
     "Fit a small eight-term vocabulary within each of the five largest sectors.")

code(r"""
# sector name -> its eight distinctive terms
sector_terms = {}
# Fit one small vocabulary per large sector and print its terms
for sector in df["sector"].value_counts().head(5).index:
    sector_mask = df["sector"] == sector
    sector_tfidf = TfidfVectorizer(max_features=8, stop_words="english", min_df=10)
    sector_tfidf.fit(df.loc[sector_mask, "use"])
    sector_terms[sector] = list(sector_tfidf.get_feature_names_out())
    print(f"{sector}: {sector_terms[sector]}")
""")

md("""
Each sector's vocabulary is coherent (fertilizer and seeds in Agriculture, canned goods in Retail, water filters and
solar lights in Personal Use), which suggests the text carries information a model can use.
""")

# ---------------------------------------------------------------------
# 1E. Explore poverty and place
# ---------------------------------------------------------------------
md("""
## 1E. Explore poverty and place: the first answer to the poverty question

`wrangle` attached two poverty scores to each loan: `MPI` from an exact match of country and region, and `MPI_linked`
through Kiva's region link. This section checks how many loans each one reaches, then asks of each whether funding
risk falls hardest on the poorest regions.

Some region names in the poverty file are mis-encoded upstream: the file is valid UTF-8, but one placeholder letter
stands in for each accented letter, so it stores "Maranhðo" and "Rondðnia" where the Brazilian states are Maranhão and
Rondônia. The names print as stored rather than being repaired by hand.
""")

step("1.40", "Look at the map points that were dropped",
     "List a few of the regions `find_misplaced` flagged in Step 1.8.")

code(r"""
# A few of the flagged regions with their wrong map points
flagged_examples = mpi_regions.loc[misplaced, ["country", "region", "lat", "lon"]].head(8)

# The examples' size
print(flagged_examples.shape, f"| {n_misplaced} of {n_located} located regions flagged")
# Show the eight examples
print(flagged_examples.to_string(index=False))
""")

md("""
Herat in Afghanistan placed in South-East Asia, or Oruro in Bolivia placed in the Himalayas, are clearly wrong, so
dropping these points loses nothing real.
""")

step("1.41", "Measure the exact join's coverage",
     "Count the loans the exact country-and-region join matched to a poverty score.")

code(r"""
# Share of loans with an exact-join MPI
coverage = df["MPI"].notna().mean()
# Settled loans with an exact-join MPI
settled_with_mpi = df.loc[settled, "MPI"].notna().sum()

# The coverage, the matched count and the settled matched count
print(f"MPI join coverage: {coverage:.1%} of loans | matched: {df['MPI'].notna().sum():,} / {len(df):,} "
      f"| settled with an exact MPI: {settled_with_mpi:,}")
""")

md("""
Only 7.6% of loans match. The free-text `region` field does not line up with the poverty file's region names well
enough for an exact join, so the results built on it (the first look below and the `MPI` model feature) describe a
small, non-random subset. Step 1.44 widens the poverty score to most loans, and the map and the priority table in
section 3B use that wider score.
""")

step("1.42", "Summarise each region with a known MPI",
     "For regions with an exact-join MPI and at least 20 settled loans, count the loans and total amount, and "
     "compute the share fully funded.")

code(r"""
# One row per region with an exact-join MPI
region_summary = (
    df[settled].dropna(subset=["MPI"])
    .groupby(["country", "region"], observed=True)
    .agg(
        n_loans=("id", "count"),
        total_loan_amount=("loan_amount", "sum"),
        pct_fully_funded=("fully_funded", "mean"),
        MPI=("MPI", "first"),
        lat=("lat", "first"),
        lon=("lon", "first"),
    )
    .reset_index()
)
# Keep regions with at least 20 settled loans
region_summary = region_summary[region_summary["n_loans"] >= 20]

# Show the ten poorest regions
region_summary.sort_values("MPI", ascending=False).head(10)
""")

md("""
The poorest regions in the matched set include Port Loko in Sierra Leone (MPI 0.522) and Ermera in Timor-Leste
(0.497); most of them are funded more than 90% of the time. Port Loko has no map point because its coordinates were
among those dropped in Step 1.8.
""")

step("1.43", "Measure how poverty and funding move together across regions",
     "Correlate each region's MPI with its share of loans fully funded, in two ways.")

code(r"""
# Straight-line correlation between poverty and funded share
mpi_corr = region_summary["MPI"].corr(region_summary["pct_fully_funded"])
# Rank correlation between the same two columns
mpi_corr_rank = region_summary["MPI"].corr(region_summary["pct_fully_funded"], method="spearman")
# The share of settled loans these regions hold
region_loan_share = region_summary["n_loans"].sum() / settled.sum()

# How much of the data the regions hold
print(f"Regions: {len(region_summary)}, settled loans: {region_summary['n_loans'].sum():,} ({region_loan_share:.1%})")
# The two correlations
print(f"MPI vs share fully funded: Pearson {mpi_corr:.3f}, Spearman {mpi_corr_rank:.3f}")
""")

md("""
**Does funding risk fall hardest on the poorest regions?** Not in the data that can answer it so far. Across these 75
regions both correlations are positive: in this matched subset, poorer regions were funded slightly more often, not
less. The subset holds only 7.5% of settled loans, and the correlation is ecological, measured across regions rather
than borrowers (see the Limitations), so it does not show that poorer borrowers are favoured. Because the answer rests
on so few loans, the next steps test it on Kiva's region link.
""")

step("1.44", "Measure the linked score's coverage",
     "Count the loans that have a poverty score through Kiva's link.")

code(r"""
# Share of loans with a poverty score through Kiva's link
linked_coverage = df["MPI_linked"].notna().mean()

# The two coverages side by side
print(f"loans with a poverty score: exact join {coverage:.1%}, through Kiva's link {linked_coverage:.1%}")
""")

md("""
Coverage rises from about one loan in thirteen to about seven in ten. The model keeps the exact-join score; this wider
link is used to re-test the poverty question, to draw the map, to build the priority table in section 3B, and in Step
2.9 as a challenger input.
""")

step("1.45", "Summarise each province on the linked score",
     "Group settled loans by their linked province, keeping provinces with at least 20 settled loans.")

code(r"""
# One row per linked province
province_summary = (
    df[settled].dropna(subset=["MPI_linked"])
    .groupby(["country", "mpi_region"], observed=True)
    .agg(n_loans=("id", "count"), pct_fully_funded=("fully_funded", "mean"), MPI=("MPI_linked", "first"))
    .reset_index()
)
# Keep provinces with at least 20 settled loans
province_summary = province_summary[province_summary["n_loans"] >= 20]

# Show the first provinces
province_summary.head()
""")

step("1.46", "Re-test the poverty question by province",
     "Correlate each province's MPI with its funded share, as in Step 1.43.")

code(r"""
# Pearson correlation across provinces
linked_corr = province_summary["MPI"].corr(province_summary["pct_fully_funded"])
# Spearman correlation across provinces
linked_corr_rank = province_summary["MPI"].corr(province_summary["pct_fully_funded"], method="spearman")
# The share of settled loans these provinces hold
linked_share = province_summary["n_loans"].sum() / settled.sum()

# How much of the data the provinces hold
print(f"provinces: {len(province_summary)} in {province_summary['country'].nunique()} countries, {linked_share:.1%} of settled loans")
# The two correlations on the wider score
print(f"poverty vs share fully funded: Pearson {linked_corr:.3f}, Spearman {linked_corr_rank:.3f}")
""")

md("""
Across 240 provinces in 47 countries, holding 70.6% of settled loans, both correlations are close to zero (0.081 and
0.121): on most of the data, poverty says little about whether a loan gets funded.
""")

step("1.47", "Compare funding across poverty fifths",
     "Split settled loans into five equal groups by their province's poverty score, from least to most poor, and "
     "compare funding rates.")

code(r"""
# The poverty fifth of each settled loan's province
poverty_fifth = pd.qcut(df.loc[settled, "MPI_linked"], 5)
# The funded share and loan count in each fifth
funded_by_fifth = df[settled].groupby(poverty_fifth, observed=True)["fully_funded"].agg(
    share_fully_funded="mean", loans="size")
# The five funded shares, least poor first
fifth_shares = list(funded_by_fifth["share_fully_funded"])

# Show the five fifths
funded_by_fifth
""")

md("""
**The wider answer to the poverty question.** The shape is not a line: loans from the least poor fifth and the poorest
fifth are both funded less often (about 92% and 93%) than loans from the middle three fifths (about 96% to 97%). So
funding risk does not fall hardest on the poorest regions alone; it is somewhat higher at both ends. This is still
measured by province, not by borrower, so the ecological caveat applies, but it rests on most of the data rather than
a small, skewed slice.
""")

step("1.48", "Attach a map point to each province",
     "Join the cleaned province map points from Step 1.11, and drop provinces without one.")

code(r"""
# Each province's map point; provinces whose point was dropped in Step 1.8 are left off
map_df = province_summary.join(province_coords, on="mpi_region").dropna(subset=["lat", "lon"])

# The table's size, and how many provinces lost their point
print(map_df.shape, f"| on the map: {len(map_df)} of {len(province_summary)} provinces")
""")

step("1.49", "Map the funded share by province",
     "Draw each province sized by its settled loans and coloured by the share fully funded, and save it as a PNG.")

code(r"""
# One dot per province: size = settled loans, colour = share fully funded
fig = px.scatter_geo(
    map_df,
    lat="lat", lon="lon",
    size="n_loans",
    color="pct_fully_funded",
    hover_name="mpi_region",
    hover_data={"country": True, "MPI": ":.3f", "n_loans": True},
    color_continuous_scale="RdYlGn",
    labels={"pct_fully_funded": "Share fully funded", "n_loans": "Settled loans"},
    title="Share of loans fully funded by province (size = settled loans)",
)
# A world projection, cropped to the latitudes with loans
fig.update_geos(projection_type="natural earth", showcountries=True, countrycolor="#cbd5e0", lataxis_range=[-40, 55])
# The map's size and margins
fig.update_layout(height=520, width=1000, margin=dict(l=10, r=10, t=60, b=10))

# Save and show a static PNG; without kaleido, fall back to the interactive figure
try:
    fig.write_image("figs/geo_funding_vs_poverty.png", scale=2)
    map_saved = True
    display(Image("figs/geo_funding_vs_poverty.png", width=900))
except Exception as export_error:
    map_saved = False
    print(f"Static export skipped (kaleido not available?): {export_error}")
    fig.show()
""")

md("""
Most provinces are funded more than 90% of the time. The map is dominated in size by the Philippines, whose large
provinces are funded almost every time, then by Kenya and Pakistan. The provinces funded less often are mostly small
ones, which fits the weak link between poverty and funding found in Step 1.46: there is no broad region of the map
where funding fails.
""")

# ---------------------------------------------------------------------
# 1F. Split
# ---------------------------------------------------------------------
md("""
## 1F. Split: posting-time features and a split by date

The last stage of preparing the data decides what the model may see, and which loans it learns from and is tested on.
""")

step("1.50", "Build the modelling table",
     "Keep settled loans and posting-time columns only, plus the time trend, the target and the description text.",
     "what is data leakage?",
     "Training on information the model would not have when it is used: `funded_time`, `lender_count` "
     "and `funded_amount` are filled in as lenders pay, so a model given them would be reading the answer. "
     "`disbursed_time` is usually set before posting, but it can be filled in later, and a blank one nearly always "
     "means the loan fell short.")

code(r"""
# Settled loans; posting-time columns, the time trend, the target and the description
model_df = df.loc[settled, POSTING_TIME_FEATURES + [TREND_COLUMN, "fully_funded", "use"]]
# Drop loans missing an amount or a term (there should be none)
model_df = model_df.dropna(subset=["loan_amount", "term_in_months"])

# The table's size, and how many settled loans were dropped
print(model_df.shape, f"| dropped {settled.sum() - len(model_df):,} settled loans with missing core fields")
# Show the first rows of the modelling table
model_df.head()
""")

step("1.51", "Run the leakage guard",
     "Pass the input columns to `assert_no_leakage` from `src/features.py`.")

code(r"""
# The input columns: everything except the target and the raw text
input_columns = model_df.drop(columns=["fully_funded", "use"]).columns
# Raises LeakageError naming any post-outcome column
assert_no_leakage(input_columns)

# The columns the guard keeps out, and how many inputs passed
print(f"Excluded as leakage: {LEAKY_COLUMNS} | guard passed on {len(input_columns)} input columns")
""")

step("1.52", "See the guard catch a leaked column",
     "Add `funded_amount` to the inputs on purpose and read the error a real mistake would raise.")

code(r"""
# The real inputs plus one post-outcome column, added on purpose
leaky_inputs = list(input_columns) + ["funded_amount"]
# Run the guard and keep its message instead of stopping
try:
    assert_no_leakage(leaky_inputs)
    guard_message = "no error raised"
except LeakageError as leak_error:
    guard_message = str(leak_error)

# The error the guard raised
print(guard_message)
""")

md("""
This is the error a real leak raises: the guard names the exact column, and also catches derived names such as
`funded_amount_bucket` that encoding or feature engineering can create. The fix is to remove the named column from the
inputs, never to loosen the guard. Step 1.58 runs it again after encoding for that reason.
""")

step("1.53", "Split the loans by posting date",
     "Put the earliest 80% of settled loans in the training period, split it again 80/20 into a fit slice and a "
     "validation slice, and keep the latest 20% as the test period.",
     "what is a time-based split?",
     "A random split would let the model learn from loans posted after the ones it is tested on, which a real "
     "platform never can; splitting by date tests it the way it would be used, trained on the past and scored on "
     "loans it has not seen.")

code(r"""
# The posting date of every modelling row
posted = df.loc[model_df.index, "posted_time"]
# The training period holds the earliest 80% of settled loans
TRAIN_SHARE = 0.8
# End of the training period
split_date = posted.quantile(TRAIN_SHARE)
# True for loans in the training period
is_train = posted <= split_date
# End of the fit slice: 80% of the way through the training period
val_cut = posted[is_train].quantile(TRAIN_SHARE)
# True for loans in the fit slice
is_fit = is_train & (posted <= val_cut)
# True for loans in the validation slice
is_val = is_train & (posted > val_cut)

# The three periods and their sizes
print(f"Fit slice:        posted up to {val_cut.date()} ({is_fit.sum():,} loans)")
# The validation slice's end and size
print(f"Validation slice: posted after it, up to {split_date.date()} ({is_val.sum():,} loans)")
# The test period's start and size
print(f"Test period:      posted after {split_date.date()} ({(~is_train).sum():,} loans)")
""")

md("""
The fit slice runs to 23 Apr 2016, the validation slice to 27 Oct 2016, and the test period covers the 129,017 loans
posted after that. The test period is touched once, in Step 2.10, after the model has been chosen.
""")

step("1.54", "Write the text-flag helper",
     "Write `tfidf_flags`, which marks which vocabulary terms each loan's description contains, and try it on two "
     "made-up descriptions.")

code(r"""
# One 0/1 column per vocabulary term: does this description contain the term?
def tfidf_flags(vec, texts):
    # True where a description contains a term, as small integers
    flags = (vec.transform(texts) > 0).toarray().astype("int8")
    # Name each column after its term, with spaces replaced
    names = []
    for term in vec.get_feature_names_out():
        names.append("use_tfidf_" + term.replace(" ", "_"))
    return pd.DataFrame(flags, columns=names, index=texts.index)


# Two made-up descriptions
toy_texts = pd.Series(["buy seeds", "buy goats"])
# A tiny vocabulary learned from them
toy_vec = TfidfVectorizer().fit(toy_texts)
# Their flags
toy_text_flags = tfidf_flags(toy_vec, toy_texts)
# Show the flag table
toy_text_flags
""")

step("1.55", "Write the function that builds the feature matrix",
     "Write `build_matrix`, which turns `model_df` into numbers, learning the text vocabulary and the fill-in "
     "medians from `fit_rows` only.")

code(r"""
# Text flags, one-hot categories and filled gaps, with everything learned from fit_rows only
def build_matrix(fit_rows):
    # 1. Text: learn a 30-term vocabulary from fit_rows, mark which terms each loan's description contains
    vec = TfidfVectorizer(max_features=30, stop_words="english", ngram_range=(1, 2), min_df=50)
    vec.fit(model_df.loc[fit_rows, "use"])
    terms = tfidf_flags(vec, model_df["use"])

    # 2. Categories: one 0/1 column per sector, activity, country and repayment interval
    features = model_df.drop(columns=["use", "fully_funded"])
    features = pd.concat([features, terms], axis=1)
    encoded = pd.get_dummies(features, columns=CATEGORICAL_COLUMNS, drop_first=True)

    # 3. Missing values: flag a missing MPI (so "no match" differs from "median poverty"), then fill MPI and
    #    pct_female with fit_rows medians
    encoded["MPI_missing"] = encoded["MPI"].isna().astype("int8")
    medians = {}
    medians["MPI"] = encoded.loc[fit_rows, "MPI"].median()
    medians["pct_female"] = encoded.loc[fit_rows, "pct_female"].median()
    encoded = encoded.fillna(medians)
    return encoded, vec, medians

""")

step("1.56", "Build the matrix for choosing the model",
     "Build the matrix with everything learned from the fit slice only; section 2B uses it to choose between "
     "models.")

code(r"""
# Vocabulary and medians learned from the fit slice only
X_sel, _, _ = build_matrix(is_fit)
# The text-flag columns the fit-slice vocabulary produced
sel_text_columns = []
# Collect every column whose name marks it as a text flag
for sel_column in X_sel.columns:
    if sel_column.startswith("use_tfidf_"):
        sel_text_columns.append(sel_column)

# The matrix's size, and its text-flag count
print(X_sel.shape, "| text-flag columns:", len(sel_text_columns))
""")

step("1.57", "Build the matrix for the final model",
     "Build the matrix again with everything learned from the whole training period, and keep the fitted vocabulary "
     "and medians for section 2D.")

code(r"""
# Vocabulary and medians learned from the whole training period
X, tfidf_train, train_medians = build_matrix(is_train)
# Every column name, used by the results file and the leakage guard
ALL_COLUMNS = list(X.columns)

# The matrix's size, and the medians used to fill gaps
print(X.shape, "| training medians:", train_medians)
""")

step("1.58", "Run the leakage guard again after encoding",
     "Run `assert_no_leakage` on the final column names, since encoding creates new ones.")

code(r"""
# Raises LeakageError if any encoded column is, or derives from, a leaky column
assert_no_leakage(ALL_COLUMNS)

# How many encoded columns passed
print(f"Leakage guard passed on all {len(ALL_COLUMNS)} encoded columns.")
""")

code(r"""
# No encoded column starts with a leaky name
for encoded_column in ALL_COLUMNS:
    for leaky_prefix in LEAKY_COLUMNS:
        assert not encoded_column.startswith(leaky_prefix), f"{encoded_column} derives from {leaky_prefix}"
""")

step("1.59", "Choose the columns each model sees",
     "Write `model_columns`, which returns a matrix's columns with or without the time trend.")

code(r"""
# A matrix's columns, with or without the time trend
def model_columns(frame, with_trend):
    # The two matrices can hold different text terms, so columns are chosen per matrix
    columns = list(frame.columns)
    if not with_trend:
        columns.remove(TREND_COLUMN)
    return columns


# The final matrix's column counts without and with the trend
print(f"X shape: {X.shape} ({len(model_columns(X, False))} base features, plus {TREND_COLUMN})")
""")

step("1.60", "Set the target and compare the slices",
     "Name the target `y` and print the unfunded share in each slice.")

code(r"""
# The target: 1 = fully funded, 0 = not
y = model_df["fully_funded"]

# The unfunded share in each of the three periods
print(f"Not fully funded, fit: {1 - y[is_fit].mean():.1%} | validation: {1 - y[is_val].mean():.1%} | test: {1 - y[~is_train].mean():.1%}")
""")

md("""
Between about 5% and 10% of loans go unfunded in each slice, so the at-risk class is the minority. The validation slice
(9.6%) and the test period (4.6%) differ: the platform got better at funding loans over time, which matters again in
the calibration steps of section 2C.
""")

# =====================================================================
# PART 2: BUILD MODEL
# =====================================================================
md("""
---
# Part 2: Build Model (which loans are at risk?)

Three stages: a **Baseline** (2A) sets the score any model must beat, **Iterate** (2B) chooses a model on the
validation slice, and **Evaluate** (2C) scores it once on the test period, then checks it over time, by borrower group
and for calibration. Section 2D repeats the cycle for a second question, how long funding takes.

## 2A. Baseline

The question is *which loans are at risk of not getting fully funded*, so what matters is performance on the minority
"not funded" class (label 0).
""")

step("2.1", "Write the headline metric",
     "Write `at_risk_pr_auc`, which scores how well a ranking puts the unfunded loans first, and test it on four "
     "made-up loans whose answer is known.",
     "what are precision, recall and PR-AUC?",
     "Precision is the share of flagged loans that really went unfunded and recall the share of unfunded loans that "
     "were flagged; PR-AUC (average precision) sums up precision at every recall level in one number from 0 to 1, "
     "and a random ranking scores the unfunded share.")

code(r"""
# PR-AUC for the not-funded class: flip the labels and the scores so "not funded" is the class being found
def at_risk_pr_auc(y_true, funded_score):
    return average_precision_score(1 - y_true, 1 - funded_score)


# Four made-up loans: two funded (1) and two not (0)
toy_labels = pd.Series([1, 0, 1, 0])
# Funded scores that put the two unfunded loans lowest: a perfect ranking
toy_scores = np.array([0.9, 0.2, 0.8, 0.1])
# The metric on the perfect ranking
toy_pr_auc = at_risk_pr_auc(toy_labels, toy_scores)

# The result's value
print("PR-AUC of a perfect ranking:", toy_pr_auc)
""")

step("2.2", "See why the metric must be flipped",
     "Score a ranking that knows nothing (the same score for every validation loan) with the unflipped "
     "`average_precision_score`, which looks for label 1, the funded loans.")

code(r"""
# The same score for every validation loan: a ranking with no information
constant_scores = np.full(is_val.sum(), 0.5)
# The unflipped metric, which looks for the funded loans
funded_class_ap_of_nothing = average_precision_score(y[is_val], constant_scores)

# What a useless ranking scores on the funded class
print(f"funded-class PR-AUC of a constant score: {funded_class_ap_of_nothing:.4f}")
""")

md("""
A ranking that knows nothing scores 0.90 on the funded class, because 90% of validation loans were funded. That is
the trap: `average_precision_score` scores label 1 by default, and here label 1 is "funded". From here on two numbers
are reported:

- **PR-AUC (at-risk, minority class), the headline:** `average_precision_score(1 - y_test, 1 - y_proba)`, which flips
  both the labels and the scores so that "not funded" is the class being found;
- **PR-AUC (funded, majority class):** `average_precision_score(y_test, y_proba)`, shown only for comparison.
""")

step("2.3", "Set the baseline",
     "Score the same constant ranking with the flipped metric on the validation slice.")

code(r"""
# The constant ranking's at-risk PR-AUC on the validation slice
baseline_val = at_risk_pr_auc(y[is_val], constant_scores)

# The baseline, which equals the unfunded share
print(f"Baseline validation PR-AUC (at-risk): {baseline_val:.4f}  (= the share not funded)")
""")

md("""
The baseline scores 0.0962, exactly the share of validation loans that went unfunded. Every model below has to beat
that number to be worth anything.
""")

# ---------------------------------------------------------------------
# 2B. Iterate
# ---------------------------------------------------------------------
md("""
## 2B. Iterate

Iterating means trying several models and keeping the best, judged on the validation slice only. The test period
stays untouched until section 2C.
""")

step("2.4", "Write the three model builders",
     "Write one small function per model type, each returning a fresh, unfitted model with balanced class weights.")

code(r"""
# Scale every feature, then fit a logistic regression with balanced class weights
def make_logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))


# 200 trees, each at most 12 levels deep, using every processor core
def make_forest():
    return RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                  n_jobs=-1, random_state=RANDOM_STATE)


# 300 small trees added one at a time, each at most 8 levels deep
def make_lgbm():
    return lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                              class_weight="balanced", random_state=RANDOM_STATE, verbosity=-1)


# The kind of object each builder returns
print(type(make_logistic()).__name__, type(make_forest()).__name__, type(make_lgbm()).__name__)
""")

step("2.5", "List the four candidates",
     "Name each candidate with the builder it uses and whether it may see the time trend; the fourth is the same "
     "LightGBM given the trend.")

code(r"""
# name -> function that builds a fresh, unfitted model
CANDIDATES = {
    "Logistic Regression": make_logistic,
    "Random Forest": make_forest,
    "LightGBM": make_lgbm,
    "LightGBM + time trend": make_lgbm,
}
# name -> whether the model is given the time-trend column
USES_TREND = {
    "Logistic Regression": False,
    "Random Forest": False,
    "LightGBM": False,
    "LightGBM + time trend": True,
}

# The four candidate names
print(len(CANDIDATES), "candidates:", list(CANDIDATES))
""")

step("2.6", "Score every candidate on the validation slice",
     "Fit each candidate on the fit slice and score the validation slice; this cell takes several minutes.",
     "what is a validation slice?",
     "Loans the model did not train on, used to compare models; choosing on it keeps the test period unseen, so the "
     "test score stays a fair estimate.")

code(r"""
# name -> validation PR-AUC (at-risk)
validation_pr_auc = {}
# name -> funded scores on the validation slice, kept for the calibration steps only
selection_val_scores = {}
# name -> funded scores on the test period, kept for the calibration steps only
selection_test_scores = {}
# Fit each candidate on the fit slice, score the validation slice and the test period
for name in CANDIDATES:
    cols = model_columns(X_sel, USES_TREND[name])
    model = CANDIDATES[name]()
    model.fit(X_sel.loc[is_fit, cols], y[is_fit])
    val_scores = model.predict_proba(X_sel.loc[is_val, cols])[:, 1]
    test_scores = model.predict_proba(X_sel.loc[~is_train, cols])[:, 1]
    validation_pr_auc[name] = at_risk_pr_auc(y[is_val], val_scores)
    selection_val_scores[name] = val_scores
    selection_test_scores[name] = test_scores
    print(f"{name:22s} validation PR-AUC (at-risk): {validation_pr_auc[name]:.4f}")
# Free the selection matrix and the last fitted model
del X_sel, model
""")

step("2.7", "Choose the model",
     "Keep the candidate with the highest validation PR-AUC.")

code(r"""
# No candidate chosen yet
best_model_name = None
# A starting score every real PR-AUC beats
best_score = -1
# Walk the candidates in order; a later one wins only with a strictly higher score
for name in validation_pr_auc:
    if validation_pr_auc[name] > best_score:
        best_model_name = name
        best_score = validation_pr_auc[name]

# The winner and its validation score
print(f"Chosen on the validation slice: {best_model_name} ({best_score:.4f})")
""")

md("""
All four beat the baseline of 0.0962 by a wide margin. Both LightGBM candidates are clearly ahead of the random forest
and logistic regression, and the time-trend version wins by 0.004, a narrow margin that Step 2.11 returns to.
""")

step("2.8", "Write the challenger: the wider poverty score",
     "Write `with_linked_mpi`, which swaps the linked province score (about 71% of loans) in for the exact-join "
     "score (7.6%).")

code(r"""
# The chosen model's builder, reused by the challenger and the walk-forward test
make_model = CANDIDATES[best_model_name]
# Whether the chosen model uses the trend
with_trend = USES_TREND[best_model_name]


# Replace the exact-join MPI (and its missing flag) with the linked province score
def with_linked_mpi(frame, fit_rows):
    out = frame.copy()
    linked = df.loc[model_df.index, "MPI_linked"]
    out["MPI_missing"] = linked.isna().astype("int8")
    out["MPI"] = linked.fillna(linked[fit_rows].median())
    return out


# The chosen builder and whether it sees the trend
print(make_model.__name__, "| with trend:", with_trend)
""")

step("2.9", "Run the challenger",
     "Refit the chosen model on the fit slice with the wider score and compare on the validation slice.")

code(r"""
# The selection matrix with the linked score in place of the exact one
X_linked = with_linked_mpi(build_matrix(is_fit)[0], is_fit)
# The challenger's columns, trend included
cols = model_columns(X_linked, with_trend)
# A fresh copy of the chosen model
model = make_model()
# Fit it on the fit slice
model.fit(X_linked.loc[is_fit, cols], y[is_fit])
# Its funded scores on the validation slice
linked_val_scores = model.predict_proba(X_linked.loc[is_val, cols])[:, 1]
# Its validation PR-AUC
linked_val_pr_auc = at_risk_pr_auc(y[is_val], linked_val_scores)
# The gain over the exact-join score
linked_gain = linked_val_pr_auc - validation_pr_auc[best_model_name]
# The decision under the rule
adopt_linked = linked_gain >= 0.005
# Free the challenger's matrix and model
del X_linked, model

# Both scores and the change
print(f"validation PR-AUC (at-risk): exact-join MPI {validation_pr_auc[best_model_name]:.4f}, "
      f"linked MPI {linked_val_pr_auc:.4f} (change {linked_gain:+.4f})")
# The decision in words
print("decision:", "adopt the linked score" if adopt_linked else "keep the exact-join score (gain below 0.005)")
""")

md("""
The wider poverty score does not help the model: validation PR-AUC moves from 0.4902 to 0.4880, below the 0.005 gain
the rule required, so the model keeps the exact-join score. That fits the answer to the poverty question: across most
of the data, poverty is only weakly related to whether a loan gets funded, and the model's ranking rests mainly on the
loan's own terms (section 3A).
""")

# ---------------------------------------------------------------------
# 2C. Evaluate
# ---------------------------------------------------------------------
md("""
## 2C. Evaluate

One rule governs this section. While iterating you can change and refit the model as often as you like; once you score
it on the test period, the model is fixed. If you went back and changed it after seeing the test score, the test period
would stop being unseen data and its score would overstate how the model does on new loans.
""")

step("2.10", "Refit every candidate on the training period and score the test period once",
     "Refit each candidate on the whole training period and score the test period; the choice is already fixed, so "
     "the other three are for reference only (several minutes).")

code(r"""
# Training and test rows of the final matrix
X_train, X_test = X[is_train], X[~is_train]
# Training and test outcomes
y_train, y_test = y[is_train], y[~is_train]
# name -> test PR-AUC for the at-risk class
test_pr_auc = {}
# name -> test PR-AUC for the funded class
test_pr_auc_majority = {}
# Refit each candidate and score the test period; keep the chosen model and its scores
for name in CANDIDATES:
    cols = model_columns(X, USES_TREND[name])
    model = CANDIDATES[name]()
    model.fit(X_train[cols], y_train)
    proba = model.predict_proba(X_test[cols])[:, 1]
    test_pr_auc[name] = at_risk_pr_auc(y_test, proba)
    test_pr_auc_majority[name] = average_precision_score(y_test, proba)
    if name == best_model_name:
        best_model = model
        y_proba = proba
# The last fitted copy is no longer needed
del model

# The chosen model's test scores: length
print(y_proba.shape, "| chosen:", type(best_model).__name__)
""")

step("2.11", "Compare the candidates in one table",
     "Put each candidate's validation and test scores side by side.")

code(r"""
# One row per candidate, sorted by the validation score that chose the model
model_table = pd.DataFrame({
    "validation PR-AUC (at-risk)": validation_pr_auc,
    "test PR-AUC (at-risk)": test_pr_auc,
    "test PR-AUC (funded)": test_pr_auc_majority,
}).sort_values("validation PR-AUC (at-risk)", ascending=False)

# Show the table with four decimals
print(model_table.to_string(float_format="{:.4f}".format))
""")

md("""
The time-trend LightGBM was chosen on validation. On the test period the plain LightGBM scores slightly higher, but
switching to it now would be choosing on the test set, which would make the test score optimistic. The chosen model is
kept, and both numbers are reported.
""")

step("2.12", "Score the chosen model against both floors",
     "Print the headline PR-AUC, the funded-class PR-AUC and ROC-AUC, each next to what random ranking would score.",
     "what is ROC-AUC?",
     "The chance that the model ranks a random unfunded loan as riskier than a random funded one: 0.5 is random, 1 "
     "is perfect, and unlike PR-AUC it does not depend on how rare the unfunded loans are.")

code(r"""
# PR-AUC for the funded class, for comparison only
pr_auc_majority = average_precision_score(y_test, y_proba)
# PR-AUC for the at-risk class: the headline
pr_auc_minority = at_risk_pr_auc(y_test, y_proba)
# ROC-AUC of the chosen model
roc_auc = roc_auc_score(y_test, y_proba)

# The chosen model's name
print(f"Chosen model (on validation PR-AUC): {best_model_name}")
# The headline and its floor
print(f"PR-AUC (at-risk, minority class) [headline]: {pr_auc_minority:.4f}  | floor (not-funded share): {1 - y_test.mean():.3f}")
# The funded-class figure and its floor
print(f"PR-AUC (funded, majority class):             {pr_auc_majority:.4f}  | floor (funded share): {y_test.mean():.3f}")
# Print ROC-AUC, which ignores how rare unfunded loans are
print(f"ROC-AUC: {roc_auc:.4f}")
""")

md("""
The headline PR-AUC is about eight times its floor of 0.046. The funded-class number looks far better but barely clears
its own floor of 0.954, which is why it is not the headline.
""")

step("2.13", "Measure precision and recall at the default cut-off",
     "Compute the whole precision-recall curve, then read off the point where a loan is flagged when its funded score "
     "is below 0.5.")

code(r"""
# The at-risk outcome, as in at_risk_pr_auc
at_risk_true = 1 - y_test
# The at-risk score
at_risk_score = 1 - y_proba
# Precision and recall at every possible cut-off
precision, recall, _ = precision_recall_curve(at_risk_true, at_risk_score)
# Loans flagged at the default cut-off of 0.5
flag_default = y_proba < 0.5
# Test loans that really went unfunded
actually_unfunded = y_test == 0
# Flagged loans that really went unfunded
caught = flag_default & actually_unfunded
# Share of unfunded loans that were flagged
default_recall = caught.sum() / actually_unfunded.sum()
# Share of flagged loans that were unfunded
default_precision = caught.sum() / flag_default.sum()

# The curve's length and the default point, recall with its precision
print(f"points on the curve: {len(precision):,} | cut-off 0.5: recall {default_recall:.1%} at precision {default_precision:.1%}")
""")

step("2.14", "Find the best precision at three recall levels",
     "For catching at least 25%, 50% and 75% of unfunded loans, find the best precision on the curve.")

code(r"""
# recall level -> the best precision at points that reach at least that recall
precision_at_recall = {}
# For each recall level, keep the best precision among points that reach it
for target_recall in (0.25, 0.5, 0.75):
    reaches_target = recall >= target_recall
    precision_at_recall[target_recall] = float(precision[reaches_target].max())

# The three pairs, recall with its precision
for target_recall in precision_at_recall:
    print(f"catching at least {target_recall:.0%} of unfunded loans: best precision {precision_at_recall[target_recall]:.1%}")
""")

step("2.15", "Plot the precision-recall curve",
     "Draw the curve, the random-ranking floor and the default cut-off, and save it for the README.")

code(r"""
# An empty chart for the curve
fig, ax = plt.subplots(figsize=(7, 5))
# The model's precision-recall curve
ax.plot(recall, precision, color="#2b6cb0", lw=2, label=f"{best_model_name} (PR-AUC {pr_auc_minority:.3f})")
# Random ranking: precision equals the unfunded share at every recall
ax.axhline(1 - y_test.mean(), color="#a0aec0", ls="--", lw=1, label=f"Random ranking ({1 - y_test.mean():.3f})")
# The default cut-off of 0.5 as one orange point
ax.scatter([default_recall], [default_precision], color="#c05621", zorder=3,
           label=f"Cut-off 0.5: recall {default_recall:.0%}, precision {default_precision:.0%}")
# Both axes run from 0 to 1, and each says what it measures
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall: share of unfunded loans flagged",
       ylabel="Precision: share of flagged loans that went unfunded")
# The chart's title, on the left
ax.set_title("Precision-recall curve, at-risk class, test period", loc="left", fontsize=11)
# A boxless legend for the curve, the floor and the cut-off
ax.legend(frameon=False)
# Drop the top and right borders
ax.spines[["top", "right"]].set_visible(False)
# Fit the labels inside the figure
plt.tight_layout()
# Save the curve for the README
plt.savefig("figs/pr_curve.png", dpi=150, bbox_inches="tight")
# Draw the curve
plt.show()
""")

md("""
The curve shows the trade-off that the single PR-AUC number sums up. A quarter of the unfunded loans can be caught at
42.9% precision, more than nine times the 4.6% base rate; catching half drops precision to 32.6%, and three quarters to
24.4%. The default cut-off of 0.5 sits far to the right: it catches 86% of unfunded loans at a precision of 19%. Which
point to use depends on how many loans the team can act on, and section 3B turns that choice into dollars.
""")

step("2.16", "Print the classification report at the default cut-off",
     "Print precision, recall and F1 for both classes at a cut-off of 0.5.")

code(r"""
# 1 = predicted funded, 0 = flagged at risk
predicted_label = (y_proba >= 0.5).astype(int)
# The report as a dictionary, kept for the results file
report = classification_report(y_test, predicted_label, output_dict=True)
# The same report as a printed table
print(classification_report(y_test, predicted_label))
""")

md("""
For class 0 (not funded), the model flags 86% of unfunded test loans at a precision of 0.19: about one flagged loan in
five really went unfunded. A high recall with a low precision fits a review queue: most at-risk loans are caught, at
the cost of reviewing many that would have been funded anyway. Recall alone would hide that cost, so it is always
quoted with its precision.
""")

step("2.17", "Check the score over time with walk-forward validation",
     "Retrain the chosen specification before each of four later windows and score each window (several minutes).",
     "what is walk-forward validation?",
     "Train on everything posted before a cut-off, score the next block of loans, move the cut-off on and repeat; "
     "it shows whether the model keeps working as time moves on, not just in one lucky or unlucky window.")

code(r"""
# Window edges at the 60th, 70th, 80th, 90th and 100th percentiles of posting date
cut_dates = list(posted.quantile([0.6, 0.7, 0.8, 0.9, 1.0]))
# One summary row per window
wf_rows = []
# For each window: learn vocabulary and medians from the earlier loans, fit, score the window
for i in range(len(cut_dates) - 1):
    start = cut_dates[i]
    end = cut_dates[i + 1]
    train_rows = posted <= start
    test_rows = (posted > start) & (posted <= end)
    X_wf, _, _ = build_matrix(train_rows)
    cols = model_columns(X_wf, with_trend)
    model = make_model()
    model.fit(X_wf.loc[train_rows, cols], y[train_rows])
    scores = model.predict_proba(X_wf.loc[test_rows, cols])[:, 1]
    floor = 1 - y[test_rows].mean()
    wf_rows.append({
        "test_window": f"{start.date()} to {end.date()}",
        "train_loans": int(train_rows.sum()),
        "test_loans": int(test_rows.sum()),
        "not_funded_share": floor,
        "pr_auc_at_risk": at_risk_pr_auc(y[test_rows], scores),
    })
# Free the last window's matrix and model
del X_wf, model

# One row per window
walk_forward = pd.DataFrame(wf_rows)
# How many times better than random each window's PR-AUC is
walk_forward["lift_over_random"] = walk_forward["pr_auc_at_risk"] / walk_forward["not_funded_share"]
# Show the four windows
walk_forward.round(3)
""")

md("""
Across the four windows the at-risk PR-AUC runs from about 0.39 to 0.50, and in every window it is between about 5 and
14 times what random ranking would score. The raw number moves partly because the unfunded share moves (from about 8%
down to about 3%), which is why the lift over random sits next to it. The headline 0.374 is at the low end: it comes
from one model trained up to October 2016 and scored on the last two windows together, whereas the walk-forward refits
before each window, so the headline is the cautious figure.

A single headline can hide groups where the model does much worse, which matters if the score decides which borrowers
get help. The next steps score the model within each segment of the test period.
""")

step("2.18", "Prepare the test loans for segment scoring",
     "Collect each test loan's segment labels, its outcome and its score in one table.")

code(r"""
# Segment labels of every test loan
seg = df.loc[X_test.index, ["repayment_interval", "sector", "country", "n_male", "n_female"]].copy()
# The borrower group, as in Step 1.33
seg["borrower_group"] = borrower_group(seg)
# The outcome: 1 = funded
seg["funded"] = y_test.values
# The model's funded score
seg["score"] = y_proba

# Show the first test loans with their labels
seg.head()
""")

step("2.19", "Write the segment scorer",
     "Write `segment_table`, which scores the model within each value of a column and skips segments with fewer "
     "than 50 unfunded test loans.")

code(r"""
# Score the model within each value of one column; weakest segment first
def segment_table(col, min_unfunded=50):
    rows = []
    for value, group in seg.groupby(col, observed=True):
        n_loans = len(group)
        n_unfunded = int((group["funded"] == 0).sum())
        # Skip segments too small to trust, or with no funded loan to compare against
        if n_unfunded < min_unfunded or n_unfunded == n_loans:
            continue
        unfunded_share = n_unfunded / n_loans
        pr_auc = at_risk_pr_auc(group["funded"], group["score"])
        roc = roc_auc_score(group["funded"], group["score"])
        rows.append({
            col: value,
            "test_loans": n_loans,
            "unfunded_share": unfunded_share,
            "roc_auc": roc,
            "pr_auc_at_risk": pr_auc,
            "lift_over_random": pr_auc / unfunded_share,
            "max_lift": 1 / unfunded_share,
        })
    return pd.DataFrame(rows).sort_values("roc_auc").reset_index(drop=True)


# The scorer tried on the repayment schedules
schedule_segments = segment_table("repayment_interval")
# Show the schedule segments
schedule_segments.round(3)
""")

step("2.20", "Score the model within each segment",
     "Apply `segment_table` to borrower group, repayment schedule, sector and country.")

code(r"""
# column -> its segment table
segments = {}
# Score the model within each segment of the four columns
for col in ("borrower_group", "repayment_interval", "sector", "country"):
    segments[col] = segment_table(col)

# Print each segment table, weakest segment first
for col in segments:
    print(segments[col].to_string(index=False, float_format="{:.3f}".format))
    print()
""")

md("""
**Where the model is weaker.** By ROC-AUC, the model ranks worst exactly where loans are most at risk. Within all-male
loans it reaches 0.850, against 0.930 within all-female loans; within bullet loans 0.870, against 0.954 for irregular
schedules; and among sectors, Transportation (0.862) and Agriculture (0.870) are lowest. By country the weakest are
Pakistan (0.725) and Lebanon (0.754): few of their loans go unfunded (3.6% and 2.7%), and the model finds them poorly,
with PR-AUC of 0.084 and 0.075.

The lift column shows why ROC-AUC is the fair comparison. Within all-female loans the lift over random is 12.8 and
within all-male loans only 3.6, which reads as a huge gap; but the largest lift possible is 41.6 for one and 8.3 for
the other, because their unfunded shares differ fivefold.
""")

step("2.21", "See how the review list treats each borrower group",
     "Take the riskiest 10% of test loans, as a review team would, and measure for each borrower group the share of "
     "its unfunded loans the list reaches and the share of its listed loans that went unfunded.")

code(r"""
# Test loans from riskiest to safest, ordered the same way as src/impact.py
review_order = np.argsort(-(1 - y_proba), kind="stable")
# How many loans a 10% list holds
review_size = int(round(0.10 * len(y_proba)))
# True for the loans on the list
on_review_list = np.zeros(len(y_proba), dtype=bool)
# Mark the riskiest tenth
on_review_list[review_order[:review_size]] = True
# The list and the outcome next to each loan's borrower group
review_by_group = pd.DataFrame({"borrower_group": seg["borrower_group"].values, "listed": on_review_list,
                                "unfunded": seg["funded"].values == 0})
# The list's loans that went unfunded
review_by_group["listed_and_unfunded"] = review_by_group["listed"] & review_by_group["unfunded"]
# Per group: test loans, unfunded loans, listed loans and listed unfunded loans
group_review = review_by_group.groupby("borrower_group").agg(
    test_loans=("listed", "size"), unfunded=("unfunded", "sum"), listed=("listed", "sum"),
    listed_and_unfunded=("listed_and_unfunded", "sum"))
# Share of each group's unfunded loans that the list reaches
group_review["recall"] = group_review["listed_and_unfunded"] / group_review["unfunded"]
# Share of each group's listed loans that went unfunded
group_review["precision"] = group_review["listed_and_unfunded"] / group_review["listed"]

# Show the four groups, recall next to precision
group_review.round(3)
""")

md("""
This is the fairness check a funder would ask for. The list reaches a different share of each group's unfunded loans,
and is right a different share of the time, because both the unfunded share and the model's ranking quality differ
between groups. Before the list decides who gets help, a team should decide whether those gaps are acceptable, and
could, for example, review each group's riskiest loans separately.
""")

md("""
The scores so far rank loans but are not probabilities, because balanced class weights push them towards 0.5. A funder
budgeting matching money needs probabilities, so the next six steps test whether the scores can be turned into them. A
calibrator has to learn from loans the model did not train on, and the final model in Step 2.10 trained on the
validation slice, so its scores cannot be calibrated there. Instead, the selection-stage version of the chosen model
(fitted on the fit slice in Step 2.6) is used: its validation scores teach the calibrator, which is then applied to the
same model's test-period scores.
""")

step("2.22", "Collect the scores to calibrate",
     "Take the selection-stage model's scores and turn them, and the outcomes, into the chance of NOT being funded.",
     "what is calibration?",
     "A model is calibrated when its scores can be read as probabilities: of the loans it gives a 20% chance of going "
     "unfunded, about 20% do.")

code(r"""
# The selection-stage model's funded scores on the validation slice
sel_val_score = selection_val_scores[best_model_name]
# and on the test period
sel_test_score = selection_test_scores[best_model_name]
# Validation outcomes as 1 = not funded
val_risk_true = 1 - y[is_val].to_numpy()
# Test outcomes as 1 = not funded
test_risk_true = 1 - y_test.to_numpy()
# Validation scores as the chance of not being funded
raw_val_risk = 1 - sel_val_score
# Test scores as the chance of not being funded
raw_test_risk = 1 - sel_test_score

# The two score arrays' lengths
print(raw_val_risk.shape, raw_test_risk.shape)
""")

step("2.23", "Fit the calibrator on the validation slice",
     "Learn the mapping from raw score to observed unfunded rate on the validation slice, then apply it to the test "
     "period.")

code(r"""
# A staircase calibrator that clips scores outside the range it learned
calibrator = IsotonicRegression(out_of_bounds="clip")
# Learn the staircase on the validation slice
calibrator.fit(raw_val_risk, val_risk_true)
# Apply it to the test period
cal_test_risk = calibrator.predict(raw_test_risk)

# The calibrated array's length, and its first five values
print(cal_test_risk.shape, "| first five:", np.round(cal_test_risk[:5], 4))
""")

step("2.24", "Compare Brier scores",
     "Score a constant forecast (the validation slice's unfunded share), the raw scores and the calibrated scores on "
     "the test period.")

code(r"""
# The constant forecast: the validation slice's unfunded share
constant_risk = val_risk_true.mean()
# That share for every test loan
constant_forecast = np.full(len(test_risk_true), constant_risk)
# Brier score of the constant forecast
brier_constant = brier_score_loss(test_risk_true, constant_forecast)
# of the raw scores
brier_raw = brier_score_loss(test_risk_true, raw_test_risk)
# and of the calibrated scores
brier_calibrated = brier_score_loss(test_risk_true, cal_test_risk)

# The three Brier scores, lower is better
print(f"Brier score: constant {constant_risk:.3f} forecast {brier_constant:.4f} | raw {brier_raw:.4f} | calibrated {brier_calibrated:.4f}")
""")

step("2.25", "Compare the average prediction with what happened",
     "Average each forecast, and check whether calibration cost any ranking quality.")

code(r"""
# Average raw chance of going unfunded
mean_predicted_raw = float(raw_test_risk.mean())
# Average calibrated chance
mean_predicted_calibrated = float(cal_test_risk.mean())
# What actually happened
actual_unfunded_share = float(test_risk_true.mean())
# Ranking quality before calibration
pr_auc_raw = average_precision_score(test_risk_true, raw_test_risk)
# and after
pr_auc_calibrated = average_precision_score(test_risk_true, cal_test_risk)

# The averages against the actual share
print(f"mean predicted chance of going unfunded: raw {mean_predicted_raw:.1%}, calibrated {mean_predicted_calibrated:.1%}; actual {actual_unfunded_share:.1%}")
# The two PR-AUCs
print(f"at-risk PR-AUC: raw {pr_auc_raw:.4f}, calibrated {pr_auc_calibrated:.4f}")
""")

step("2.26", "Compare with the final model's scale",
     "Compare the final model's average score and its ranking with the selection-stage model's.")

code(r"""
# The final model's average chance of going unfunded
mean_predicted_final_model = float((1 - y_proba).mean())
# How similarly the two fits rank the test loans
rank_corr_selection_vs_final = pd.Series(sel_test_score).corr(pd.Series(y_proba), method="spearman")

# The final model's average and the rank correlation
print(f"final model (trained up to {split_date.date()}): mean score {mean_predicted_final_model:.1%}; "
      f"rank correlation with the selection-stage scores {rank_corr_selection_vs_final:.3f}")
""")

step("2.27", "Draw the calibration curve",
     "Plot the predicted chance against the share that actually went unfunded, in ten equal-size bins, for the raw and "
     "calibrated scores.")

code(r"""
# Observed share and mean prediction in ten equal-size bins, raw scores
raw_observed, raw_predicted = calibration_curve(test_risk_true, raw_test_risk, n_bins=10, strategy="quantile")
# The same for the calibrated scores
cal_observed, cal_predicted = calibration_curve(test_risk_true, cal_test_risk, n_bins=10, strategy="quantile")
# An empty chart for the calibration curves
fig, ax = plt.subplots(figsize=(6.5, 5))
# The raw scores in grey
ax.plot(raw_predicted, raw_observed, marker="o", color="#a0aec0", lw=2, label="Raw score")
# The calibrated scores in blue
ax.plot(cal_predicted, cal_observed, marker="o", color="#2b6cb0", lw=2, label="Calibrated on validation")
# The diagonal: perfect calibration
ax.plot([0, 1], [0, 1], color="black", ls=":", lw=1, label="Perfectly calibrated")
# Say what each axis measures
ax.set(xlabel="Predicted chance of going unfunded", ylabel="Share that actually went unfunded")
# The calibration chart's title, on the left
ax.set_title("Calibration on the test period (10 equal-size bins)", loc="left", fontsize=11)
# A boxless legend for the three lines
ax.legend(frameon=False)
# Drop the calibration chart's top and right borders
ax.spines[["top", "right"]].set_visible(False)
# Fit the calibration chart's labels inside the figure
plt.tight_layout()
# Save the calibration chart for the README
plt.savefig("figs/calibration.png", dpi=150, bbox_inches="tight")
# Draw the calibration chart
plt.show()
""")

md("""
**What calibration shows here, and why it did not help.** The selection-stage model's raw scores averaged a 5.0%
chance of going unfunded against an actual 4.6%, and already sat close to the diagonal; their Brier score (0.0345)
beats the constant forecast (0.0465). That was luck rather than design. The final model in Step 2.10, the same
specification trained to a later date, averages 22.4%, yet ranks the test loans almost the same way (rank correlation
0.959). With a time trend held at its last level, where the training data ends moves the whole scale of the scores
while barely changing their order.

Calibration learned on the validation slice, where 9.6% of loans went unfunded, then over-predicts a test period where
4.6% did: the calibrated scores average 7.8% and the Brier score worsens to 0.0371. Isotonic calibration also merges
nearby scores into steps, which costs a little ranking (PR-AUC 0.3989 to 0.3845).

The lesson: a calibration holds only while the next period's unfunded rate looks like the period it was learned on,
and here that rate halved. Probabilities used to budget matching funds would need recalibrating on the most recent
settled loans, and checking again as each period settles. The ranking, which the review list in section 3B relies on,
does not depend on this.
""")

# ---------------------------------------------------------------------
# 2D. Days to fund
# ---------------------------------------------------------------------
md("""
## 2D. A second model: how long does it take to get funded?

Among loans that *did* get fully funded, predict the number of days from posting to full funding from the same
posting-time features. This is a regression (a number), not a classification (a yes or no), so it gets its own small
Prepare, Baseline, Iterate and Evaluate cycle. The population is already restricted to funded loans and the target is
a time gap, so the funding outcome itself cannot leak in.
""")

step("2.28", "Compute days to fund for funded loans",
     "Keep settled, funded loans and measure the days from posting to full funding.")

code(r"""
# Settled loans that were fully funded
funded_only = df[(df["fully_funded"] == 1) & settled].copy()
# Days from posting to full funding
funded_only["days_to_fund"] = (funded_only["funded_time"] - funded_only["posted_time"]).dt.total_seconds() / 86400
# Drop any loan recorded as funded before it was posted
funded_only = funded_only[funded_only["days_to_fund"] >= 0]

# Summarise the days to fund
print(funded_only["days_to_fund"].describe())
""")

md("""
Funded loans took 14.7 days on average, but the median is 9.5: most loans fund within two weeks, and a long tail of
slow ones (the slowest took 420 days) pulls the mean up.
""")

step("2.29", "Encode the regression features",
     "Reuse the vocabulary learned on the training period (Step 1.57), one-hot encode the categories, and add the "
     "missing-poverty flag.")

code(r"""
# Text flags from the training-period vocabulary
reg_terms = tfidf_flags(tfidf_train, funded_only["use"])
# Posting-time features, text flags and the target in one table
reg_df = pd.concat([funded_only[POSTING_TIME_FEATURES], reg_terms, funded_only[["days_to_fund"]]], axis=1)
# One 0/1 column per category value
reg_encoded = pd.get_dummies(reg_df, columns=CATEGORICAL_COLUMNS, drop_first=True)
# Flag a missing MPI before filling it
reg_encoded["MPI_missing"] = reg_encoded["MPI"].isna().astype("int8")
# Take the target out of the feature table
y_reg = reg_encoded.pop("days_to_fund")
# The same date split as Step 1.53
reg_train = funded_only["posted_time"] <= split_date

# The table's size, and the training and test row counts
print(reg_encoded.shape, f"| training rows: {reg_train.sum():,}, test rows: {(~reg_train).sum():,}")
""")

step("2.30", "Fill the missing values with training medians",
     "Fill `MPI` and `pct_female` with their medians over the training rows.")

code(r"""
# The MPI median over the training rows
mpi_median = reg_encoded.loc[reg_train, "MPI"].median()
# The female-share median over the training rows
pct_female_median = reg_encoded.loc[reg_train, "pct_female"].median()
# Fill the two columns that have gaps
X_reg = reg_encoded.fillna({"MPI": mpi_median, "pct_female": pct_female_median})

# The filled table's size and the two medians
print(f"Regression rows: {len(X_reg):,} | MPI median: {mpi_median} | pct_female median: {pct_female_median}")
""")

step("2.31", "Set the baseline for days to fund",
     "Give every test loan the median days-to-fund of the training period, and measure the error.")

code(r"""
# Training and test rows of the regression table
Xr_train, Xr_test = X_reg[reg_train], X_reg[~reg_train]
# Training and test targets
yr_train, yr_test = y_reg[reg_train], y_reg[~reg_train]
# The baseline guess: the training median
baseline_days = float(yr_train.median())
# Its error on the test rows
baseline_mae = mean_absolute_error(yr_test, np.full(len(yr_test), baseline_days))

# The test size and the baseline's error
print(f"Test loans: {len(yr_test):,} | MAE, naive baseline (train median {baseline_days:.1f} days): {baseline_mae:.2f} days")
""")

md("""
If we always predicted 10.2 days, the training median, our predictions would be off by 8.08 days on average. A model has
to beat that to be useful.
""")

step("2.32", "Fit a random forest for days to fund",
     "Fit a random forest on the training rows and compare it with the baseline on the test rows.")

code(r"""
# 150 trees, each at most 10 levels deep
reg_model = RandomForestRegressor(n_estimators=150, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE)
# Fit it on the training rows
reg_model.fit(Xr_train, yr_train)
# Predicted days for each test loan
yr_pred = reg_model.predict(Xr_test)
# Average error on the test rows
reg_mae = mean_absolute_error(yr_test, yr_pred)
# Share of the variation explained
reg_r2 = r2_score(yr_test, yr_pred)

# The forest's error against the baseline's, and its R-squared
print(f"MAE: random forest {reg_mae:.2f} days, naive baseline {baseline_mae:.2f} days | R-squared {reg_r2:.3f}")
""")

md("""
The forest is about a day closer than the baseline on average, and explains about a quarter of the variation
(R-squared): most of what decides how fast a loan funds is not in the information available when it is posted.
""")

# =====================================================================
# PART 3: COMMUNICATE RESULTS
# =====================================================================
md("""
---
# Part 3: Communicate Results

This part speaks to a manager rather than a data scientist: what drives the risk, where the funder could act and what
it is worth in dollars, and the results file that backs every number.

## 3A. What drives the risk?
""")

step("3.1", "Draw a sample of test loans to explain",
     "Take 1,000 test loans at random, with the chosen model's columns.")

code(r"""
# The 306 columns the chosen model was fitted on
best_cols = model_columns(X, USES_TREND[best_model_name])
# 1,000 test loans, drawn with the fixed seed
sample = X_test[best_cols].sample(n=1000, random_state=RANDOM_STATE)

""")

step("3.2", "Compute SHAP values",
     "Split each sampled loan's score into a contribution from every feature.")

code(r"""
# SHAP's tree explainer only applies to a tree model such as LightGBM
assert "LightGBM" in best_model_name
# One log-odds contribution per sampled loan and feature
shap_values = shap.TreeExplainer(best_model).shap_values(sample)

""")

step("3.3", "Rank the features by their average impact",
     "Average the size of each feature's SHAP values over the 1,000 loans.")

code(r"""
# Mean |SHAP| per feature, largest first
mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=best_cols).sort_values(ascending=False)

# The ranking's heading
print(f"Top 12 features by mean |SHAP| ({best_model_name}, 1,000 test loans, log-odds of being funded):")
# The twelve largest
print(mean_abs_shap.head(12).to_string(float_format="{:.4f}".format))
""")

md("""
Loan term (1.55) and loan amount (1.34) move the score about twice as much as the time trend (0.67), and far more than
anything else: posting month, the female share, then individual sectors and countries.
""")

step("3.4", "Chart the top drivers",
     "Draw the ranking as a horizontal bar chart and save it for the README.")

code(r"""
# Horizontal bars of mean |SHAP| for the top 12 features
shap.summary_plot(shap_values, sample, plot_type="bar", max_display=12, show=False)
# The bar chart's title
plt.title(f"Top features by mean |SHAP| ({best_model_name})")
# What the bar length measures
plt.xlabel("Mean |SHAP value| (impact on log-odds of being funded)")
# Fit the feature names inside the figure
plt.tight_layout()
# Save the bar chart for the README
plt.savefig("figs/shap_summary.png", dpi=150, bbox_inches="tight")
# Draw the bar chart
plt.show()
""")

step("3.5", "Show the direction of each driver",
     "Draw a beeswarm plot, where each dot is one test loan placed by how far a feature moved its score and coloured "
     "by the feature's value.")

code(r"""
# One row of dots per feature, coloured by the feature's value
shap.summary_plot(shap_values, sample.astype("float32"), max_display=12, show=False)
# The beeswarm's title
plt.title("How each feature moves the score (red = high value)")
# What the dots' position measures
plt.xlabel("SHAP value (impact on log-odds of being funded)")
# Fit the beeswarm's labels inside the figure
plt.tight_layout()
# Save the beeswarm
plt.savefig("figs/shap_beeswarm.png", dpi=150, bbox_inches="tight")
# Draw the beeswarm
plt.show()
""")

step("3.6", "Measure the direction of term and amount in bands",
     "Average the SHAP value of loan term and of loan amount within five bands of each.")

code(r"""
# feature -> mean SHAP value per band
shap_direction = {}
# For term and amount: band the sampled loans, average each band's SHAP value, print it
for col in ("term_in_months", "loan_amount"):
    band = pd.qcut(sample[col], 5, duplicates="drop")
    col_shap = pd.Series(shap_values[:, best_cols.index(col)], index=sample.index)
    shap_direction[col] = col_shap.groupby(band, observed=True).mean()
    print(f"Mean SHAP value of {col} by band (negative = pushes towards not funded):")
    print(shap_direction[col].to_string(float_format="{:+.3f}".format))
    print()
""")

md("""
**Direction.** Short loans push strongly towards funded: terms of 8 months or less add +2.23 to the log-odds on
average, while every band above 11 months pulls the score down by 1.3 to 1.5. Small loans do the same: $225 or less
adds +2.39, while loans above $975 subtract 1.72. Both agree with the raw rates in Step 1.31. In the beeswarm, a higher
female share and the Education, Arts and Cambodia columns push towards funded, while Retail, Kenya and Food push the
other way. The time trend pushes every test loan towards not funded: test loans lie past the end of the training
period, and a tree model holds the trend at the last level it saw rather than extending it.

**The model in words, for a manager:** it mostly asks two questions of a new loan, how long is it and how large is it.
Long, large loans are the ones most likely to fall short, and both are terms a field partner can adjust before
posting.
""")

# ---------------------------------------------------------------------
# 3B. Where could the funder act?
# ---------------------------------------------------------------------
md("""
## 3B. Where could the funder act?

**Combining poverty and risk.** Average the model's risk score by province over the test period and set it next to each
province's poverty score from Kiva's region link, which covers most loans. The scores are not probabilities (section
2C), so they are not multiplied by MPI; instead each province is ranked twice, on poverty and on risk, and the
**relative priority index** is the product of the two percentile ranks.
""")

step("3.7", "Average the risk score by province",
     "For provinces with a linked poverty score and at least 30 test loans, average the test-period scores and keep "
     "the share of loans that actually went unfunded.")

code(r"""
# Each test loan's country, linked province and poverty score
test_region_info = df.loc[X_test.index, ["country", "mpi_region", "MPI_linked"]].copy()
# Its funded score: higher = more likely to be funded, a ranking score
test_region_info["model_score"] = y_proba
# Its outcome: 1 = went unfunded
test_region_info["not_funded"] = 1 - y_test.values
# One row per province
priority = (
    test_region_info.dropna(subset=["MPI_linked"])
    .groupby(["country", "mpi_region"], observed=True)
    .agg(
        n_test_loans=("MPI_linked", "count"),
        MPI=("MPI_linked", "first"),
        mean_model_score=("model_score", "mean"),
        actual_not_funded_share=("not_funded", "mean"),
    )
    .reset_index()
)
# Keep provinces with at least 30 test loans
priority = priority[priority["n_test_loans"] >= 30].copy()

# The table's size, and the countries it spans
print(priority.shape, f"| {len(priority)} provinces in {priority['country'].nunique()} countries")
""")

step("3.8", "Rank the provinces and compute the priority index",
     "Rank provinces on poverty and on risk, multiply the two ranks, and check the model's province ranking against "
     "the share that actually went unfunded.")

code(r"""
# 1 = poorest province in the table
priority["poverty_rank"] = priority["MPI"].rank(pct=True)
# 1 = province least likely to be funded
priority["risk_rank"] = priority["mean_model_score"].rank(pct=True, ascending=False)
# Top on both ranks -> close to 1
priority["priority_index"] = priority["poverty_rank"] * priority["risk_rank"]
# Highest priority first; ties broken by poverty
priority = priority.sort_values(["priority_index", "MPI"], ascending=False)
# Does the model's province ranking match what happened?
risk_agreement = (1 - priority["mean_model_score"]).corr(priority["actual_not_funded_share"], method="spearman")

# The agreement between predicted and actual risk
print(f"Rank correlation, predicted risk vs actual unfunded share across provinces: {risk_agreement:.3f}")
# Show the fifteen highest-priority provinces
priority.head(15)
""")

md("""
**The province priority list.** 154 provinces in 42 countries have at least 30 test loans and a linked poverty score.
Across them, the model's province ranking agrees well with what happened: the rank correlation between predicted risk
and the share of loans that actually went unfunded is 0.674. Moyamba (Sierra Leone) and Mopti (Mali) top the list: both
are among the poorest provinces (MPI 0.569 and 0.594), and about one loan in five actually went unfunded there (21.4%
and 22.6%). Two Timor-Leste provinces, Bobonaro and Ermera, come next on poverty and predicted risk, yet none of their
53 and 47 test loans went unfunded. A province's average score is a reason to look, not a verdict, which is why the
list works as a review queue rather than an allocation rule.

**Business impact.** If the team reviewed only the loans the model ranks riskiest in the test period, what share of
the money those loans fell short would the reviews reach? `src/impact.py` does the arithmetic and `tests/` covers it.
""")

step("3.9", "Measure the funding shortfall of the test period",
     "Compute each test loan's shortfall with `funding_shortfall` from `src/impact.py`, and the total.")

code(r"""
# The amounts asked for and raised, for each test loan
test_loans = df.loc[X_test.index, ["loan_amount", "funded_amount", "term_in_months"]]
# Each loan's shortfall, never below 0
shortfall = funding_shortfall(test_loans["loan_amount"], test_loans["funded_amount"])
# The test period's total shortfall
total_shortfall = shortfall.sum()

# The array's length, and the total
print(shortfall.shape, f"| {len(test_loans):,} test loans, total funding shortfall ${total_shortfall:,.0f}")
""")

step("3.10", "Measure what the flagged loans hold",
     "Sum the shortfall of the loans flagged at the 0.5 cut-off (the same cut-off as Step 2.13).")

code(r"""
# Loans flagged at risk at the default cut-off
flagged = y_proba < 0.5
# Their shortfall
flagged_cover = shortfall[flagged].sum()

# The flagged count and share, and the shortfall they hold
print(f"flagged at the default cut-off: {flagged.sum():,} loans ({flagged.mean():.1%}), "
      f"holding ${flagged_cover:,.0f} ({flagged_cover / total_shortfall:.1%}) of the shortfall")
""")

step("3.11", "Measure the shortfall reached by reviewing the riskiest loans first",
     "Use `shortfall_capture` from `src/impact.py` for the riskiest 5%, 10%, 20% and 30% of test loans, and work out "
     "each list's precision next to its recall.")

code(r"""
# Higher = more likely to go unfunded
risk = 1 - y_proba
# One row per review share
capture = shortfall_capture(risk, test_loans["loan_amount"], test_loans["funded_amount"])
# Each list's precision: its unfunded loans over the loans it holds (kept apart from capture, which is saved as is)
capture_precision = capture["unfunded_loans_covered"] / capture["loans_reviewed"]

# The capture table with the list precision beside it
print(capture.assign(list_precision=capture_precision).to_string(index=False, formatters={
    "review_share": "{:.0%}".format, "shortfall_covered_usd": "${:,.0f}".format,
    "shortfall_covered_pct": "{:.1%}".format, "unfunded_loans_covered_pct": "{:.1%}".format,
    "list_precision": "{:.1%}".format}))

# The same table with no model at all: put the loans with the largest amount times term first
simple_order = test_loans["loan_amount"] * test_loans["term_in_months"]
simple_capture = shortfall_capture(simple_order, test_loans["loan_amount"], test_loans["funded_amount"])
simple_precision = simple_capture["unfunded_loans_covered"] / simple_capture["loans_reviewed"]
print("\nsorting by amount x term instead of the model:")
print(simple_capture.assign(list_precision=simple_precision).to_string(index=False, formatters={
    "review_share": "{:.0%}".format, "shortfall_covered_usd": "${:,.0f}".format,
    "shortfall_covered_pct": "{:.1%}".format, "unfunded_loans_covered_pct": "{:.1%}".format,
    "list_precision": "{:.1%}".format}))
""")

md("""
**A simple sort comes close.** Putting the largest and longest loans first, with no model, reaches 73% of the shortfall in the top
10%, against 76% for the model. The model's list is cleaner: 28.7% of its loans went unfunded, against 20.0% for the simple sort.
So the model saves the team from checking loans that would have been fine, more than it finds extra money.
""")

step("3.12", "Plot the shortfall reached against the share reviewed",
     "Draw the capture curve for every review share from 1% to 100%, next to what a random review would reach, and "
     "save it for the README.")

code(r"""
# Review shares from 0% to 100% in steps of 1%
shares = np.linspace(0, 1, 101)
# The capture table at every share above 0
curve = shortfall_capture(risk, test_loans["loan_amount"], test_loans["funded_amount"], review_shares=shares[1:])
# Horizontal positions, starting at the origin
x_values = [0] + list(curve["review_share"] * 100)
# Vertical positions, starting at the origin
y_values = [0] + list(curve["shortfall_covered_pct"] * 100)
# An empty chart for the capture curve
fig, ax = plt.subplots(figsize=(8, 4.5))
# The model's capture curve
ax.plot(x_values, y_values, color="#2b6cb0", lw=2, label=f"{best_model_name} ranking")
# The random-review diagonal
ax.plot([0, 100], [0, 100], color="#a0aec0", ls="--", lw=1, label="Random review")
# Label the four review shares from Step 3.11
for _, capture_row in capture.iterrows():
    ax.annotate(f"{capture_row['shortfall_covered_pct']:.0%}",
                (capture_row["review_share"] * 100, capture_row["shortfall_covered_pct"] * 100),
                textcoords="offset points", xytext=(6, -12), fontsize=9)
# Say what each axis of the capture chart measures
ax.set(xlabel="Share of test-period loans reviewed, riskiest first (%)", ylabel="Share of funding shortfall covered (%)")
# The capture chart's title, with the total
ax.set_title(f"Funding shortfall covered by reviewing the riskiest loans (total ${total_shortfall / 1e6:.1f}M)",
             loc="left", fontsize=11)
# The capture chart's legend, bottom right
ax.legend(frameon=False, loc="lower right")
# Drop the capture chart's top and right borders
ax.spines[["top", "right"]].set_visible(False)
# Fit the capture chart inside the figure
plt.tight_layout()
# Save the capture chart for the README
plt.savefig("figs/shortfall_capture.png", dpi=150, bbox_inches="tight")
# Draw the capture chart
plt.show()
""")

md("""
Reviewing the riskiest 10% of loans reaches about three quarters of the shortfall, where a random 10% would reach about
10%, because large, long loans fall short most and they are at the top of the ranking. That list holds 62% of the loans
that went unfunded, at a precision of 28.7%: a little over one listed loan in four needed the help.

**What a funder or platform should do with this.** Use the ranking as a daily review queue, working down from the
riskiest loans as far as staff time allows; talk to field partners about term and size, the two drivers they control;
recalibrate on recent loans before turning scores into a budget; and before the list decides who receives help, check
the borrower-group gaps in Steps 2.20 and 2.21.
""")

# ---------------------------------------------------------------------
# 3C. Results file
# ---------------------------------------------------------------------
md("""
## 3C. Results file

The last job is to save the numbers.
""")

step("3.13", "Save every number to one file", """
The README and the technical notes are checked against this file, so a changed figure fails a test.
""")

code(r'''
# json: writes the results file
import json
# platform: the operating system and Python version
import platform
# subprocess: asks git for the commit
import subprocess
# datetime and timezone: the run date in UTC
from datetime import datetime, timezone
# version: reads an installed package's version
from importlib.metadata import PackageNotFoundError, version

# The commit the code is at, and whether any code file has changed since (outputs and the notebook excluded)
try:
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    changed_files = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":(exclude)*.ipynb", ":(exclude)figs", ":(exclude)outputs"],
        capture_output=True, text=True, check=True).stdout.strip()
    uncommitted_code_changes = bool(changed_files)
except (subprocess.CalledProcessError, FileNotFoundError):
    git_commit = None
    uncommitted_code_changes = None

# Peak memory of this run: psutil on Windows, the resource module (kilobytes on Linux) elsewhere
try:
    if platform.system() == "Windows":
        import psutil
        peak_bytes = psutil.Process().memory_info().peak_wset
    else:
        import resource
        peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    peak_memory_gb = round(peak_bytes / 1e9, 1)
except Exception:
    peak_memory_gb = None

# package name -> installed version
package_versions = {}
# Look up each library the notebook uses
for package in ["numpy", "pandas", "scikit-learn", "lightgbm", "shap", "matplotlib", "seaborn", "plotly", "kaleido"]:
    try:
        package_versions[package] = version(package)
    except PackageNotFoundError:
        package_versions[package] = None

# The results file starts empty
results = {}
# Its first block: the provenance of this run
results["provenance"] = {
    "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "runtime_minutes": round((time.time() - RUN_STARTED) / 60),
    "peak_memory_gb": peak_memory_gb,
    "git_commit": git_commit,
    "uncommitted_code_changes": uncommitted_code_changes,
    "python": platform.python_version(),
    "packages": package_versions,
}

# {index label as text: value as a plain float}, the shape the results file uses
def to_float_dict(series):
    out = {}
    for label, value in series.items():
        out[str(label)] = float(value)
    return out

# The data block: loans, censoring and poverty coverage
results["data"] = {
    "loans": len(df),
    "snapshot_end": str(snapshot_end.date()),
    "censor_days": CENSOR_DAYS,
    "recent_loans_excluded": int((~settled).sum()),
    "recent_loans_excluded_share": float((~settled).mean()),
    "settled_loans": int(settled.sum()),
    "settled_not_funded_share": float(1 - df.loc[settled, "fully_funded"].mean()),
    "funded_rate_by_age_days": to_float_dict(censoring["funded_rate"]),
    "modeling_rows": len(model_df),
    "mpi_matched_loans": int(df["MPI"].notna().sum()),
    "mpi_coverage": float(coverage),
    "mpi_located_regions": n_located,
    "mpi_misplaced_coordinates": n_misplaced,
}
# The split block: the three periods and their unfunded shares
results["split"] = {
    "train_share": TRAIN_SHARE,
    "fit_slice_end": str(val_cut.date()),
    "train_end": str(split_date.date()),
    "fit_loans": int(is_fit.sum()),
    "validation_loans": int(is_val.sum()),
    "train_loans": int(is_train.sum()),
    "test_loans": int((~is_train).sum()),
    "test_not_funded_loans": int((y_test == 0).sum()),
    "not_funded_share": {
        "fit": float(1 - y[is_fit].mean()),
        "validation": float(1 - y[is_val].mean()),
        "test": float(1 - y_test.mean()),
    },
    "feature_columns": len(ALL_COLUMNS),
}

# The unfunded share per repayment schedule, borrower group and sector (Steps 1.34 to 1.36)
not_funded_by_group = {}
# Build each column's table once more and keep its shares
for col in ("repayment_interval", "borrower_group", "sector"):
    not_funded_by_group[col] = to_float_dict(unfunded_by(col)["not_funded_share"])
# The outcome block
results["outcome_eda"] = {
    "settled_not_funded_share": float(overall_unfunded),
    "not_funded_by_term_band": to_float_dict(by_term["not_funded_share"]),
    "not_funded_by_amount_band": to_float_dict(by_amount["not_funded_share"]),
    "not_funded_by_group": not_funded_by_group,
}

# Each candidate's validation and test scores
candidate_results = {}
# One entry per candidate
for name in CANDIDATES:
    candidate_results[name] = {
        "validation_pr_auc_at_risk": float(validation_pr_auc[name]),
        "test_pr_auc_at_risk": float(test_pr_auc[name]),
        "test_pr_auc_funded": float(test_pr_auc_majority[name]),
    }
# Precision at each recall level, with the recall written as text ("0.25")
precision_at_recall_results = {}
# One entry per recall level
for target_recall in precision_at_recall:
    precision_at_recall_results[f"{target_recall:.2f}"] = precision_at_recall[target_recall]
# Precision and recall for the not-funded class at the 0.5 cut-off
at_risk_report = report["0"]
# The classification block
results["classification"] = {
    "candidates": candidate_results,
    "chosen_model": best_model_name,
    "chosen_on": "validation PR-AUC, at-risk class",
    "test_pr_auc_at_risk": float(pr_auc_minority),
    "test_pr_auc_funded": float(pr_auc_majority),
    "test_roc_auc": float(roc_auc),
    "test_funded_share": float(y_test.mean()),
    "at_risk_recall_at_0_5": float(at_risk_report["recall"]),
    "at_risk_precision_at_0_5": float(at_risk_report["precision"]),
    "top12_mean_abs_shap": to_float_dict(mean_abs_shap.head(12)),
    "at_risk_precision_at_recall": precision_at_recall_results,
}

# The exact-join block
results["regional_poverty"] = {
    "regions_min_20_settled_loans": len(region_summary),
    "settled_loans_in_regions": int(region_summary["n_loans"].sum()),
    "settled_loans_in_regions_share": float(region_loan_share),
    "pearson_mpi_vs_share_funded": float(mpi_corr),
    "spearman_mpi_vs_share_funded": float(mpi_corr_rank),
}
# The five fifths' funded shares as plain floats
shares_by_fifth = []
# Convert each fifth's share
for fifth_share in funded_by_fifth["share_fully_funded"]:
    shares_by_fifth.append(float(fifth_share))
# The linked-score block
results["regional_poverty_linked"] = {
    "loans_with_linked_mpi_share": float(linked_coverage),
    "provinces_min_20_settled_loans": len(province_summary),
    "countries": int(province_summary["country"].nunique()),
    "settled_loans_in_provinces_share": float(linked_share),
    "pearson_mpi_vs_share_funded": float(linked_corr),
    "spearman_mpi_vs_share_funded": float(linked_corr_rank),
    "share_fully_funded_by_poverty_fifth": shares_by_fifth,
    "provinces_mapped": len(map_df),
}

# One entry per walk-forward window
windows = []
# Convert each window's row to plain types
for _, window_row in walk_forward.iterrows():
    windows.append({
        "test_window": window_row["test_window"],
        "train_loans": int(window_row["train_loans"]),
        "test_loans": int(window_row["test_loans"]),
        "not_funded_share": float(window_row["not_funded_share"]),
        "pr_auc_at_risk": float(window_row["pr_auc_at_risk"]),
        "lift_over_random": float(window_row["lift_over_random"]),
    })
# The walk-forward block
results["walk_forward"] = {
    "model": best_model_name,
    "windows": windows,
    "pr_auc_at_risk_min": float(walk_forward["pr_auc_at_risk"].min()),
    "pr_auc_at_risk_max": float(walk_forward["pr_auc_at_risk"].max()),
    "lift_over_random_min": float(walk_forward["lift_over_random"].min()),
    "lift_over_random_max": float(walk_forward["lift_over_random"].max()),
}
# The challenger block
results["linked_mpi_challenger"] = {
    "rule": "adopt if validation PR-AUC (at-risk) improves by at least 0.005",
    "validation_pr_auc_exact": float(validation_pr_auc[best_model_name]),
    "validation_pr_auc_linked": float(linked_val_pr_auc),
    "gain": float(linked_gain),
    "adopted": bool(adopt_linked),
}

# The days-to-fund block
results["days_to_fund"] = {
    "rows": len(X_reg),
    "test_rows": len(yr_test),
    "mean_days": float(funded_only["days_to_fund"].mean()),
    "std_days": float(funded_only["days_to_fund"].std()),
    "mae_model_days": float(reg_mae),
    "mae_baseline_days": float(baseline_mae),
    "baseline_train_median_days": baseline_days,
    "r2_model": float(reg_r2),
}
# The SHAP-direction block starts empty
results["shap_direction"] = {}
# One banded table per driver
for col in shap_direction:
    results["shap_direction"][col] = to_float_dict(shap_direction[col])
# The segment block starts empty
results["segments"] = {}
# One list of rows per segment column
for col in segments:
    results["segments"][col] = segments[col].to_dict(orient="records")
# The calibration block
results["calibration"] = {
    "brier_constant": float(brier_constant),
    "brier_raw": float(brier_raw),
    "brier_calibrated": float(brier_calibrated),
    "mean_predicted_raw": float(mean_predicted_raw),
    "mean_predicted_calibrated": float(mean_predicted_calibrated),
    "actual_unfunded_share": float(actual_unfunded_share),
    "pr_auc_raw": float(pr_auc_raw),
    "pr_auc_calibrated": float(pr_auc_calibrated),
    "mean_predicted_final_model": float(mean_predicted_final_model),
    "rank_corr_selection_vs_final": float(rank_corr_selection_vs_final),
}

# The five highest-priority provinces
top5 = []
# Convert each of the first five rows to plain types
for _, province_row in priority.head(5).iterrows():
    top5.append({
        "country": province_row["country"],
        "province": province_row["mpi_region"],
        "n_test_loans": int(province_row["n_test_loans"]),
        "MPI": float(province_row["MPI"]),
        "mean_model_score": float(province_row["mean_model_score"]),
        "actual_not_funded_share": float(province_row["actual_not_funded_share"]),
        "priority_index": float(province_row["priority_index"]),
    })
# The priority block
results["priority_regions"] = {
    "poverty_score": "Kiva region link (province)",
    "min_test_loans": 30,
    "provinces": len(priority),
    "countries": int(priority["country"].nunique()),
    "risk_vs_actual_spearman": float(risk_agreement),
    "top5": top5,
}
# The shortfall block
results["shortfall"] = {
    "test_total_usd": float(total_shortfall),
    "flagged_loans": int(flagged.sum()),
    "flagged_share": float(flagged.mean()),
    "flagged_shortfall_usd": float(flagged_cover),
    "flagged_shortfall_share": float(flagged_cover / total_shortfall),
    "capture": capture.to_dict(orient="records"),
    "amount_times_term_capture": simple_capture.to_dict(orient="records"),
}

# numpy numbers are not JSON types; .item() turns one into a plain Python number
def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


# Make sure the outputs folder exists
Path("outputs").mkdir(exist_ok=True)
# Write the file
with open("outputs/results.json", "w", encoding="utf-8") as results_file:
    json.dump(results, results_file, indent=2, default=json_default)

# The file's size on disk
print("Wrote outputs/results.json,", Path("outputs/results.json").stat().st_size, "bytes")
''')

step("3.14", "Read the file back",
     "Reload `outputs/results.json` and compare headline values with the variables that produced them.")

code(r"""
# Read the results file from disk
with open("outputs/results.json", encoding="utf-8") as saved_file:
    saved_results = json.load(saved_file)

# What was read and two of its headline values
print(len(saved_results), "blocks | test PR-AUC (at-risk):",
      saved_results["classification"]["test_pr_auc_at_risk"], "| total shortfall:", saved_results["shortfall"]["test_total_usd"])
""")

# =====================================================================
# CLOSING
# =====================================================================
md("""
---
## The answers

**Can the loans that will fall short be spotted when they are posted?** Yes, well enough to prioritise. The chosen
model, LightGBM with a time trend, reaches a test PR-AUC of 0.374 on the at-risk class against a 4.6% base rate, about
eight times a random ranking, and holds between 0.394 and 0.503 across four later walk-forward windows. Reviewing the
riskiest 10% of new loans would reach 75.9% of the dollars that went unfunded, with 28.7% of the reviewed loans falling
short. Sorting by amount times term, with no model, would reach 73% with 20.0%. The risk comes mainly from the loan's own terms: longer and larger loans are much more likely to fall short.

**Does the risk fall hardest on the poorest regions?** No. On the province link, which covers most loans, poverty and
funding are only weakly related, and both the least poor and the poorest fifth of loans are funded less often than the
middle. The province priority list still picks out places where deep poverty and high risk meet, such as Moyamba in
Sierra Leone and Mopti in Mali, as a starting point for review rather than an allocation rule.

### Limitations

- **Censoring is handled, not removed.** Loans posted within 60 days of the snapshot are excluded because their
  outcome was not yet known (Step 1.27). A few older loans may still have been fundraising.
- **One test window for the headline, checked by walk-forward.** The walk-forward test (Step 2.17) re-scores the
  chosen specification; it does not repeat the model choice in each window.
- **Trend and season.** A tree model cannot extend a trend beyond the training period, so the trend column can only
  hold the latest level steady.
- **Scores are not probabilities, and calibration did not transfer** (Steps 2.22 to 2.27): the unfunded share halved
  between the validation slice and the test period.
- **The model is weaker for some groups.** All-male and bullet loans, and some countries, are ranked less well
  (Step 2.20), and the review list reaches their unfunded loans at different rates (Step 2.21). Check this before the
  score decides who receives help.
- **Segment results are noisy at the edges.** Segments just above the 50-unfunded-loan floor carry wide uncertainty,
  and lift is not comparable across segments with different unfunded shares.
- **Days to fund is truncated.** Only loans funded by the snapshot have a value, so the test target leans towards
  fast funding.
- **The exact poverty join covers few loans** (Step 1.41), so the `MPI` model feature describes a small, non-random
  subset; the wider link is approximate, assigned by Kiva by nearest point.
- **The poverty correlations are ecological.** They are measured across regions or provinces, so they say nothing
  about whether any individual poorer borrower is more or less likely to be funded (the ecological fallacy).
- **Correlational, not causal.** Nothing here shows that any feature causes funding success or delay.
- **English-only text mining.** Non-English descriptions add noise to the term list.

### Next steps

For each idea, decide the rule for success **before** looking at the result, as in Step 2.9, and judge it on the
validation slice, never the test period.

1. **Tune LightGBM.** Try a few values of `learning_rate`, `n_estimators` and `num_leaves` on the validation slice.
2. **Recalibrate on recent loans.** Fit the calibrator on the last two months of the training period and compare the
   Brier score with Step 2.24.
3. **Drop the time trend.** Refit plain LightGBM and repeat Steps 2.20 and 2.21, to see whether the weak groups improve.
4. **Add a posting-time feature,** such as the number of loans posted the same week; it must be knowable on the day a
   loan is posted, and the leakage guard must still pass.
5. **Review each borrower group's riskiest loans separately** and compare recall and precision with Step 2.21.
""")

# =====================================================================
# WRITE THE NOTEBOOK
# =====================================================================
# Number the cells so a rebuild gives the same ids and a clean git diff
for cell_number, cell in enumerate(cells):
    cell["id"] = f"cell-{cell_number:03d}"
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, NOTEBOOK)
print(f"Wrote {NOTEBOOK}: {len(cells)} cells")
