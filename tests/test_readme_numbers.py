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
    "0.95",                    # what a random list scores on the funded class, 1 minus 4.6%
    "0.374", "76%", "0.357", "0.490",   # what earlier versions reported, quoted as history
    "0.02",                    # the drop from adding the 60-day gap, from a separate experiment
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
        for value in item.values():
            yield from all_values(value)
    elif isinstance(item, list):
        for value in item:
            yield from all_values(value)
    elif isinstance(item, (int, float)) and not isinstance(item, bool):
        yield item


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
    for which in ("model", "amount_times_term"):
        for row in RESULTS["shortfall"][which]:
            known.add(f"{share_that_fell_short(row):.1%}")
    known.update(re.findall(r"\d[\d,]*(?:\.\d+)?%?", PRINTED))
    return known


def numbers_in(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\d{1,2} (January|April|July|October|December) \d{4}", "", text)   # dates are checked on their own
    text = re.sub(r"(January|July) \d{4}", "", text)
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
    row = list_row("model", 0.1)
    total = RESULTS["shortfall"]["test_total_usd"]
    assert (f"In a test on {RESULTS['split']['test_loans']:,} later loans, the riskiest 10% on the list held "
            f"**{row['shortfall_covered_pct']:.0%} of the missing money**: ${row['shortfall_covered_usd']:,.0f} "
            f"out of ${total:,.0f}.") in README


def test_readme_comparison_table():
    model, simple = list_row("model", 0.1), list_row("amount_times_term", 0.1)
    assert f"| Random order | about 10% | {RESULTS['split']['fell_short_share']['test']:.1%} |" in README
    assert (f"| Largest and longest first | {simple['shortfall_covered_pct']:.0%} | "
            f"{share_that_fell_short(simple):.1%} |") in README
    assert (f"| **My model** | **{model['shortfall_covered_pct']:.0%}** | "
            f"**{share_that_fell_short(model):.1%}** |") in README


def test_time_saved():
    more = list_row("model", 0.1)["unfunded_loans_covered"] - list_row("amount_times_term", 0.1)["unfunded_loans_covered"]
    assert round(more, -2) == 1100
    assert f"for the same {list_row('model', 0.1)['loans_reviewed']:,} loans checked, about 1,100 more" in README


def test_weak_spots_are_disclosed():
    men = RESULTS["borrower_groups"]["all male"]["short_loans_found"]
    women = RESULTS["borrower_groups"]["all female"]["short_loans_found"]
    assert f"The list finds {men:.0%} of men's loans that fell short, but only {women:.0%} of women's." in README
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
            assert f"| **{name} (chosen)** | **{validation}** | **{test}** |" in NOTES
        else:
            assert f"| {name} | {validation} | {test} |" in NOTES


def test_list_table():
    for share in (0.05, 0.1, 0.2, 0.3):
        model, simple = list_row("model", share), list_row("amount_times_term", share)
        assert (f"| {share:.0%} | {model['shortfall_covered_pct']:.1%} | {simple['shortfall_covered_pct']:.1%} | "
                f"{share_that_fell_short(model):.1%} | {share_that_fell_short(simple):.1%} | "
                f"{model['unfunded_loans_covered_pct']:.1%} |") in NOTES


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
