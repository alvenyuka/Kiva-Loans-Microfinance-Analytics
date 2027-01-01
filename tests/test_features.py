"""Tests for the leakage guard, the funding target and the gender counts.

A leaked column raises the score instead of causing an error, so these tests check for it.
"""
import numpy as np
import pandas as pd
import pytest

from features import (
    CATEGORICAL_COLUMNS,
    LEAKY_COLUMNS,
    POSTING_TIME_FEATURES,
    LeakageError,
    add_borrower_features,
    assert_no_leakage,
    mark_fully_funded,
    parse_gender_counts,
)


# Leakage guard

def test_posting_time_features_and_leaky_columns_never_overlap():
    """No column may be in both lists."""
    assert set(POSTING_TIME_FEATURES).isdisjoint(set(LEAKY_COLUMNS))


def test_clean_feature_set_passes():
    assert_no_leakage(list(POSTING_TIME_FEATURES))


def test_the_four_known_leaky_columns_are_all_listed():
    """The next test takes its cases from LEAKY_COLUMNS, so it would not notice a deleted name. This one does.

    funded_time      when it finished funding
    disbursed_time   when the money went out; a blank one nearly always means the loan fell short
    lender_count     how many people chipped in
    funded_amount    how much was raised, which gives the answer away
    """
    assert set(LEAKY_COLUMNS) == {
        "funded_time",
        "disbursed_time",
        "lender_count",
        "funded_amount",
    }


@pytest.mark.parametrize("leak", LEAKY_COLUMNS)
def test_each_leaky_column_is_caught(leak):
    """One at a time, so a new column cannot hide behind one already caught."""
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(list(POSTING_TIME_FEATURES) + [leak])
    assert leak in str(exc.value)


def test_derived_leaky_column_is_caught():
    """Encoding adds suffixes, so checking exact names would miss lender_count_log."""
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(["loan_amount", "lender_count_log", "funded_amount_bucket"])
    msg = str(exc.value)
    assert "lender_count_log" in msg
    assert "funded_amount_bucket" in msg


def test_error_names_every_offender_not_just_the_first():
    """One error should list every problem column."""
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(["loan_amount", "funded_time", "lender_count"])
    assert "funded_time" in str(exc.value)
    assert "lender_count" in str(exc.value)


def test_guard_accepts_any_iterable():
    """The notebook passes X.columns, not a list."""
    df = pd.DataFrame(columns=["loan_amount", "term_in_months"])
    assert_no_leakage(df.columns)


def test_categoricals_are_all_posting_time_features():
    """Every encoded column has to be known on posting day."""
    assert set(CATEGORICAL_COLUMNS).issubset(set(POSTING_TIME_FEATURES))


def test_constants_can_select_dataframe_columns():
    """These were tuples once, and pandas read each one as a single long column name."""
    for const in (POSTING_TIME_FEATURES, LEAKY_COLUMNS, CATEGORICAL_COLUMNS):
        frame = pd.DataFrame({name: [0] for name in const})
        assert list(frame[const].columns) == list(const)


def test_constants_concatenate_with_a_plain_list():
    """The notebook adds a list to this constant, which fails if it is a tuple."""
    combined = POSTING_TIME_FEATURES + ["fully_funded"]
    assert combined[-1] == "fully_funded"
    assert len(combined) == len(POSTING_TIME_FEATURES) + 1


def test_get_dummies_accepts_the_categorical_constant():
    """pd.get_dummies(columns=...) is the other call site that needs a list."""
    frame = pd.DataFrame({c: ["a", "b"] for c in CATEGORICAL_COLUMNS})
    encoded = pd.get_dummies(frame, columns=CATEGORICAL_COLUMNS, drop_first=True)
    assert all(c not in encoded.columns for c in CATEGORICAL_COLUMNS)


# The funding target

def test_fully_funded_is_one_when_target_is_met_exactly():
    df = pd.DataFrame({"funded_amount": [500.0], "loan_amount": [500.0]})
    assert mark_fully_funded(df).iloc[0] == 1


def test_fully_funded_is_one_when_overfunded():
    """A few loans raise slightly more than they asked for. They count as funded."""
    df = pd.DataFrame({"funded_amount": [525.0], "loan_amount": [500.0]})
    assert mark_fully_funded(df).iloc[0] == 1


def test_fully_funded_is_zero_when_short():
    df = pd.DataFrame({"funded_amount": [499.99], "loan_amount": [500.0]})
    assert mark_fully_funded(df).iloc[0] == 0


def test_fully_funded_returns_a_compact_integer_type():
    df = pd.DataFrame({"funded_amount": [500.0, 100.0], "loan_amount": [500.0, 500.0]})
    result = mark_fully_funded(df)
    assert result.dtype == np.int8
    assert result.tolist() == [1, 0]


# Borrower gender parsing

def test_single_borrower():
    assert parse_gender_counts("female") == {"n_male": 0, "n_female": 1}


def test_group_loan_counts_every_borrower():
    """Many Kiva loans are group loans, so each borrower is counted."""
    assert parse_gender_counts("female, female, male, female") == {"n_male": 1, "n_female": 3}


def test_whitespace_and_case_do_not_change_the_count():
    assert parse_gender_counts("  Female ,MALE,  male  ") == {"n_male": 2, "n_female": 1}


def test_missing_value_counts_as_neither():
    assert parse_gender_counts(np.nan) == {"n_male": 0, "n_female": 0}
    assert parse_gender_counts(None) == {"n_male": 0, "n_female": 0}


def test_unrecognised_label_is_not_guessed_at():
    """An unexpected label must not be counted as either."""
    assert parse_gender_counts("female, nonbinary, male") == {"n_male": 1, "n_female": 1}


def test_add_borrower_features_computes_share_and_totals():
    df = pd.DataFrame({"borrower_genders": ["female, female, male", "male", "female"]})
    out = add_borrower_features(df)
    assert out["n_borrowers"].tolist() == [3, 1, 1]
    assert out["pct_female"].tolist() == pytest.approx([2 / 3, 0.0, 1.0])


def test_unparseable_row_gets_nan_share_not_zero():
    """A blank share means unknown. Zero would mean all men."""
    df = pd.DataFrame({"borrower_genders": [np.nan, "female"]})
    out = add_borrower_features(df)
    assert np.isnan(out["pct_female"].iloc[0])
    assert out["pct_female"].iloc[1] == pytest.approx(1.0)
    assert out["n_borrowers"].iloc[0] == 0


def test_add_borrower_features_does_not_mutate_the_caller():
    df = pd.DataFrame({"borrower_genders": ["female, male"]})
    before = df.copy()
    add_borrower_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_repeated_index_does_not_misalign_counts():
    """Counts must stay on their own row when the index repeats or is out of order."""
    cells = ["female", "female, female, male", "  Female ,MALE,  male  ", np.nan, None,
             "female, nonbinary, male", "", "male-ish, female", ",,male"]
    out = add_borrower_features(pd.DataFrame({"borrower_genders": cells}, index=[10, 3, 3, 7, 8, 1, 2, 5, 4]))
    assert out["n_male"].tolist() == [0, 1, 2, 0, 0, 1, 0, 0, 1]
    assert out["n_female"].tolist() == [1, 2, 1, 0, 0, 1, 0, 1, 0]
