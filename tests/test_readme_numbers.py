"""The numbers in README.md and docs/TECHNICAL_NOTES.md must match outputs/results.json.

Two checks: the sentences and table rows that carry the main results are rebuilt from the results file and must
appear word for word, and every other number must be a value from that file, a value the notebook printed, or one
of the fixed numbers listed below. No dataset is needed.
"""
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
NOTES = (ROOT / "docs" / "TECHNICAL_NOTES.md").read_text(encoding="utf-8")
RESULTS = json.loads((ROOT / "outputs" / "results.json").read_text(encoding="utf-8"))
NOTEBOOK = json.loads((ROOT / "Kiva_Loans_Microfinance_Analytics.ipynb").read_text(encoding="utf-8"))

# Numbers that are part of the design or the wording, not results
FIXED = {
    "0", "1",                  # the range of a score
    "5%", "10%", "20%", "30%",  # how much of the list is checked
    "60",                      # days before a loan counts as settled
    "30",                      # words kept from the descriptions
    "0.5",                     # the usual cut-off
    "0.005",                   # the gain I required before switching the poverty score
    "0.004",                   # the gap the previous version chose its model by, 0.4902 against 0.4860
    "0.01",                    # rounded down from the range of the single fits
    "95%", "200",              # the repeated draws of the test weeks
    "90",                      # days, for the check without the newest test loans
    "2019",                    # the year of Kiva's FAQ
    "0.374", "76%",            # what the previous version reported, quoted as history
    "1,100",                   # checked in test_time_saved
}


def printed_by_the_notebook():
    pieces = []
    for cell in NOTEBOOK["cells"]:
        for output in cell.get("outputs", []):
            pieces.append("".join(output.get("text", [])))
            pieces.append("".join(output.get("data", {}).get("text/plain", [])))
    return "\n".join(pieces)


PRINTED = printed_by_the_notebook()


def all_values(item):
    if isinstance(item, dict):
        item = list(item.values())
    if isinstance(item, list):
        values = []
        for part in item:
            values = values + all_values(part)
        return values
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return [item]
    return []


def known_numbers():
    """Every result, written the ways the documents write numbers."""
    known = set(FIXED)
    for value in all_values(RESULTS):
        known.add(f"{value:,.0f}")
        known.add(f"{value:.1f}")
        known.add(f"{value:.2f}")
        known.add(f"{value:.3f}")
        known.add(f"{value:.4f}")
        known.add(f"{value:.0%}")
        known.add(f"{value:.1%}")
    for which in ("model", "model_times_amount", "amount_times_term"):
        for row in RESULTS["shortfall"][which]:
            known.add(f"{share_that_fell_short(row):.1%}")
    for limits in RESULTS["shortfall"]["gain_over_simple_sort_95pct"].values():
        for value in limits.values():
            known.add(f"{abs(value) * 100:.1f}")
    known.update(re.findall(r"\d[\d,]*(?:\.\d+)?%?", PRINTED))
    return known


def numbers_in(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\d{1,2} [A-Z][a-z]+ \d{4}", "", text)   # dates are checked on their own
    text = re.sub(r"(January|July|December) \d{4}", "", text)
    return re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?%?", text)


def list_row(which, share):
    for row in RESULTS["shortfall"][which]:
        if abs(row["review_share"] - share) < 1e-9:
            return row
    raise AssertionError(f"no row for {share}")


def share_that_fell_short(row):
    return row["unfunded_loans_covered"] / row["loans_reviewed"]


def written_date(iso_text):
    day = date.fromisoformat(iso_text)
    return f"{day.day} {day.strftime('%B')} {day.year}"


def test_every_number_has_a_source():
    known = known_numbers()
    for name, text in [("README.md", README), ("TECHNICAL_NOTES.md", NOTES)]:
        unknown = []
        for number in numbers_in(text):
            if number not in known:
                unknown.append(number)
        assert not unknown, f"{name} has numbers with no source: {unknown}"


def test_a_wrong_number_is_caught():
    known = known_numbers()
    assert "129,018" not in known
    assert "$5,797,551".strip("$") not in known


def test_readme_headline():
    plain, weighted = list_row("model", 0.1), list_row("model_times_amount", 0.1)
    assert (f"In a test on {RESULTS['split']['test_loans']:,} later loans, checking the riskiest 10% reached "
            f"**{plain['shortfall_covered_pct']:.0%} of the missing money**. Multiplying the risk score by the loan amount "
            f"raised that to **{weighted['shortfall_covered_pct']:.0%}**: ${weighted['shortfall_covered_usd']:,.0f} out of "
            f"${RESULTS['shortfall']['test_total_usd']:,.0f}.") in README


def test_readme_comparison_table():
    assert f"| Random order | about 10% | {RESULTS['split']['fell_short_share']['test']:.1%} |" in README
    for label, which in [("Largest and longest first", "amount_times_term"), ("My model", "model"),
                         ("My model, times the loan amount", "model_times_amount")]:
        row = list_row(which, 0.1)
        assert f"| {label} | {row['shortfall_covered_pct']:.0%} | {share_that_fell_short(row):.1%} |" in README


def test_time_saved():
    more = list_row("model", 0.1)["unfunded_loans_covered"] - list_row("amount_times_term", 0.1)["unfunded_loans_covered"]
    assert round(more, -2) == 1100
    assert f"for the same {list_row('model', 0.1)['loans_reviewed']:,} loans checked, about 1,100 more" in README


def test_who_is_out_of_pocket():
    data = RESULTS["data"]
    assert f"In {data['borrower_paid_before_posting_share']:.0%} of loans the borrower was paid" in README
    assert f"hold {data['no_partner_share_of_missing_money']:.0%} of the missing money" in README


def test_rates_in_the_chart_description():
    by_term = list(RESULTS["plain_rates"]["by_term_band"].values())
    by_amount = list(RESULTS["plain_rates"]["by_amount_band"].values())
    assert (f"rises from {by_term[0]:.1%} to {by_term[-1]:.1%} with length, "
            f"and from {by_amount[0]:.1%} to {by_amount[-1]:.1%} with size") in README


def test_poverty_sentences():
    fifths = RESULTS["poverty"]["share_funded_by_fifth"]
    assert (f"the poorest fifth of loans ({fifths['poorest']:.1%} funded) and the least poor fifth "
            f"({fifths['least poor']:.1%})") in README
    assert (f"the share funded is {fifths['least poor']:.1%}, {fifths['2']:.1%}, {fifths['3']:.1%}, {fifths['4']:.1%} "
            f"and {fifths['poorest']:.1%}.") in NOTES
    assert (f"Across {RESULTS['poverty']['provinces']} provinces the rank correlation between poverty and share funded is "
            f"{RESULTS['poverty']['rank_correlation']:.2f}.") in NOTES
    data = RESULTS["data"]
    assert f"gives a poverty score to {data['poverty_score_share_by_name']:.1%} of loans" in NOTES
    assert f"Kiva's link reaches {data['poverty_score_share_by_link']:.1%}." in NOTES


def test_weak_spots_are_disclosed():
    men = RESULTS["borrower_groups"]["all male"]["short_loans_found"]
    women = RESULTS["borrower_groups"]["all female"]["short_loans_found"]
    assert f"The plain list finds {men:.0%} of men's loans that fell short, but only {women:.0%} of women's." in README
    average_score = RESULTS["calibration"]["mean_score_final_model"]
    fell_short = RESULTS["split"]["fell_short_share"]["test"]
    assert f"The scores average {average_score:.1%} when {fell_short:.1%} of loans fell short." in README


def test_chosen_model_won_on_validation():
    models = RESULTS["models"]
    chosen_score = models["candidates"][models["chosen"]]["validation_pr_auc"]
    for scores in models["candidates"].values():
        assert scores["validation_pr_auc"] <= chosen_score
    low, high = models["single_fits_test"]
    assert f"the chosen model's single fits range from {low:.3f} to {high:.3f}." in NOTES


def test_score_table():
    for name, scores in RESULTS["models"]["candidates"].items():
        validation, test = f"{scores['validation_pr_auc']:.3f}", f"{scores['test_pr_auc']:.3f}"
        if name == RESULTS["models"]["chosen"]:
            row = f"| **{name} (chosen)** | **{validation}** | **{test}** |"
        else:
            row = f"| {name} | {validation} | {test} |"
        assert row in NOTES
        assert row in README


def test_build_steps_match_the_notebook():
    funded = RESULTS["data"]["funded_rate_by_age_days"]
    assert (f"only {funded['0-7']:.0%} of loans in their last week looked funded, "
            f"against {funded['>90']:.0%} of the oldest") in README
    left_out = RESULTS["data"]["loans"] - RESULTS["data"]["settled_loans"]
    assert f"I left out the {left_out:,} newest loans." in README
    assert RESULTS["shortfall"]["gain_over_simple_sort_95pct"]["money"]["low"] < 0   # "could be zero"
    share = RESULTS["split"]["fell_short_share"]
    assert f"that was {share['validation']:.1%} in validation but {share['test']:.1%} in the test." in README


def test_list_table():
    for share in (0.05, 0.1, 0.2, 0.3):
        model, weighted = list_row("model", share), list_row("model_times_amount", share)
        simple = list_row("amount_times_term", share)
        assert (f"| {share:.0%} | {model['shortfall_covered_pct']:.1%} | {weighted['shortfall_covered_pct']:.1%} | "
                f"{simple['shortfall_covered_pct']:.1%} | {share_that_fell_short(model):.1%} | "
                f"{share_that_fell_short(weighted):.1%} | {share_that_fell_short(simple):.1%} |") in NOTES


def test_split_table():
    split = RESULTS["split"]
    rows = {}
    for line in NOTES.splitlines():
        rows[line.split("|")[1].strip() if line.startswith("|") else line] = line
    for part in ("fit", "validation", "train", "test"):
        assert f"| {split[part + '_loans']:,} |" in rows[part.capitalize()]
    for part in ("fit", "validation", "test"):
        assert rows[part.capitalize()].endswith(f"| {split['fell_short_share'][part]:.1%} |")
    assert "6.7% fell short" in PRINTED and rows["Train"].endswith("| 6.7% |")


def test_gain_sentences():
    ranges = RESULTS["shortfall"]["gain_over_simple_sort_95pct"]
    money, precision, weighted = ranges["money"], ranges["precision"], ranges["money, model x amount"]
    assert f"was between {money['low'] * 100:+.1f} and {money['high'] * 100:+.1f} points of money" in NOTES
    assert f"cleaner by {precision['low'] * 100:.1f} to {precision['high'] * 100:.1f} points" in NOTES
    assert f"gained {weighted['low'] * 100:.1f} to {weighted['high'] * 100:.1f} points of money" in NOTES


def test_weekly_table():
    for label, which in [("Model", "model"), ("Weighted", "model x amount"), ("Simple sort", "simple sort")]:
        row = RESULTS["shortfall"]["other_ways"][which]
        assert f"| {label} | {row['weekly_money']:.1%} | {row['weekly_fell_short']:.1%} |" in NOTES


def test_later_periods_table():
    for start, score in RESULTS["later_periods"].items():
        assert (f"| {written_date(start)} | {RESULTS['later_periods_fell_short'][start]:.1%} | {score:.3f} | "
                f"{RESULTS['later_periods_simple_sort'][start]:.3f} |") in NOTES


def test_single_sentences_in_the_notes():
    models, checks, days = RESULTS["models"], RESULTS["calibration"], RESULTS["days_to_fund"]
    assert f"ROC-AUC on the test is {models['test_roc_auc']:.3f}" in NOTES
    assert (f"Its average score went from {checks['mean_score_earlier_model']:.1%} to {checks['mean_score_calibrated']:.1%}, "
            f"and its Brier error (lower is better) from {checks['brier_raw']:.4f} to {checks['brier_calibrated']:.4f}.") in NOTES
    assert (f"a random forest is wrong by {days['error_model']:.2f} days on average. Always guessing the typical "
            f"{days['typical_days']:.1f} days is wrong by {days['error_simple']:.2f}.") in NOTES


def test_validation_money_and_the_other_model():
    money = RESULTS["shortfall"]["validation_money_at_10pct"]
    assert (f"in the top 10%: {money['model x amount']:.1%}, against {money['model']:.1%} for the plain model and "
            f"{money['simple sort']:.1%} for the simple sort.") in NOTES
    reached = RESULTS["models"]["money_reached_at_10pct"]
    assert (f"reaches {reached['LightGBM + time trend']:.1%} of the missing money in the top 10% of the test, "
            f"against {reached['LightGBM']:.1%} for the chosen one.") in NOTES
    older = RESULTS["shortfall"]["other_ways"]["model"]["older_than_90_money"]
    assert f"to {RESULTS['shortfall']['pr_auc_older_than_90_days']:.3f} and the plain model reaches {older:.1%}" in NOTES


def test_main_figures_in_the_notebook_text():
    text = ""
    for cell in NOTEBOOK["cells"]:
        if cell["cell_type"] == "markdown":
            text = text + " ".join("".join(cell["source"]).split()) + "\n"
    shortfall = RESULTS["shortfall"]
    money, ways = shortfall["validation_money_at_10pct"], shortfall["other_ways"]
    ranges = shortfall["gain_over_simple_sort_95pct"]
    plain_gain, weighted_gain = ranges["money"], ranges["money, model x amount"]
    assert f"({money['model x amount']:.1%} against {money['model']:.1%})" in text
    assert f"({plain_gain['low'] * 100:+.1f} to {plain_gain['high'] * 100:+.1f} points)" in text
    assert f"({weighted_gain['low'] * 100:+.1f} to {weighted_gain['high'] * 100:+.1f} points)" in text
    assert (f"{ways['model x amount']['weekly_money']:.1%} of the money for the weighted list, "
            f"{ways['model']['weekly_money']:.1%} for the plain model and "
            f"{ways['simple sort']['weekly_money']:.1%} for the simple sort.") in text
    plain, weighted, simple = list_row("model", 0.1), list_row("model_times_amount", 0.1), list_row("amount_times_term", 0.1)
    assert (f"reaches {plain['shortfall_covered_pct']:.0%} of the missing money with the plain model and "
            f"{weighted['shortfall_covered_pct']:.0%} with the weighted one. The simple sort reaches "
            f"{simple['shortfall_covered_pct']:.0%}.") in text
    assert (f"hold {plain['shortfall_covered_pct']:.0%} of all the money that borrowers failed to raise. Multiplying the score "
            f"by the loan amount lifts that to {weighted['shortfall_covered_pct']:.0%}. Sorting by size and length, with no "
            f"model, gets {simple['shortfall_covered_pct']:.0%}.") in text
    chosen_score = RESULTS["models"]["candidates"][RESULTS["models"]["chosen"]]["test_pr_auc"]
    assert f"My choice scores {chosen_score:.3f}," in text
    men, women = RESULTS["borrower_groups"]["all male"], RESULTS["borrower_groups"]["all female"]
    assert (f"The list finds {men['short_loans_found']:.0%} of the men's loans that fell short, but only "
            f"{women['short_loans_found']:.0%} of the women's.") in text


def test_group_table():
    for group, row in RESULTS["borrower_groups"].items():
        assert (f"| {group.capitalize()} | {row['loans']:,} | {row['fell_short']:.1%} | {row['roc_auc']:.3f} | "
                f"{row['short_loans_found']:.1%} | {row['list_precision']:.1%} |") in NOTES


def test_dates():
    assert f"to {written_date(RESULTS['data']['snapshot_end'])}" in NOTES
    assert f"from {written_date(RESULTS['split']['validation_starts'])}" in NOTES
    assert f"from {written_date(RESULTS['split']['test_starts'])}" in NOTES


def test_recorded_run():
    run = RESULTS["provenance"]
    assert run["uncommitted_code_changes"] is False
    assert (f"The recorded run is from {written_date(run['run_date_utc'])} and took {run['runtime_minutes']} minutes and "
            f"{run['peak_memory_gb']} GB of memory.") in NOTES
