"""Leakage tests for the feature code."""
import numpy as np
import pandas as pd
import pytest

from tmpred import config
from tmpred.data import LEAKAGE_COLUMNS
from tmpred.features import (EXCLUDED, ID_COLUMNS, build_features, feature_groups,
                             history_failure_rate, prior_count)

TRAIN_LAST = 2017


def features(apps, lag_days=0, **kw):
    return build_features(apps, apps, lag_days=lag_days, train_last_year=TRAIN_LAST, **kw)


@pytest.mark.parametrize("lag_days", [0, 400])
def test_test_labels_never_change_features(applications, lag_days):
    """Flipping every test-period label must not change any feature (except the label itself)."""
    base = features(applications, lag_days)
    flipped = applications.copy()
    test_rows = flipped["filing_year"] > TRAIN_LAST
    assert test_rows.any()
    flipped.loc[test_rows, "failed"] = 1 - flipped.loc[test_rows, "failed"]
    after = features(flipped, lag_days)
    pd.testing.assert_frame_equal(base.drop(columns="failed"), after.drop(columns="failed"))


@pytest.mark.parametrize("lag_days", [0, 400])
def test_failure_rate_only_uses_labels_older_than_lag(applications, lag_days):
    """Changing the label of one training row may only affect rows filed more than lag_days later."""
    base = features(applications, lag_days)
    i = applications.index[applications["filing_year"] == 2013][0]
    changed = applications.copy()
    changed.loc[i, "failed"] = 1 - changed.loc[i, "failed"]
    after = features(changed, lag_days)

    sees_label = applications["filing_date"] > applications.loc[i, "filing_date"] + pd.Timedelta(days=lag_days)
    same_owner = applications["owner_en"] == applications.loc[i, "owner_en"]
    for col in ["owner_fail_rate", "attorney_fail_rate"]:              # exactly unchanged, prior included
        np.testing.assert_array_equal(base.loc[~sees_label, col], after.loc[~sees_label, col], err_msg=col)
    delta = (base["owner_fail_rate"] - after["owner_fail_rate"]).abs()
    assert (same_owner & sees_label).any()
    # a row that sees the label through its own owner moves by ~1/(n+s); others only through the prior
    assert delta[same_owner & sees_label].min() > delta[~same_owner & sees_label].max()


@pytest.mark.parametrize("lag_days", [0, 400, 1000])
@pytest.mark.parametrize("split_date", ["2012-06-30", "2014-01-01", "2016-09-15"])
def test_later_labels_never_change_earlier_rows(applications, lag_days, split_date):
    """Flip the labels of every application filed on or after `split_date`.

    A row filed at t only uses labels filed before t - lag_days, so every row with
    t - lag_days <= split_date must keep exactly the same features (no tolerance, the smoothing
    prior included).
    """
    split = pd.Timestamp(split_date)
    later = applications["filing_date"] >= split
    flipped = applications.copy()
    flipped.loc[later, "failed"] = 1 - flipped.loc[later, "failed"]
    base, after = features(applications, lag_days), features(flipped, lag_days)

    earlier = (applications["filing_date"] - pd.Timedelta(days=lag_days)) <= split
    assert earlier.any() and (~earlier).any()
    pd.testing.assert_frame_equal(base.loc[earlier].drop(columns="failed"),
                                  after.loc[earlier].drop(columns="failed"), check_exact=True)
    # sanity check: the flip does reach the later rows
    assert not np.array_equal(base.loc[~earlier, "owner_fail_rate"], after.loc[~earlier, "owner_fail_rate"])


def test_failure_rate_formula():
    data = pd.DataFrame({
        "key": ["c", "a", "a", "a", "b"],
        "filing_date": pd.to_datetime(["2009-06-01", "2010-01-01", "2011-01-01", "2012-01-01", "2012-01-01"]),
        "failed": [0, 1, 0, 1, 0],
    })
    is_train = np.array([True, True, True, False, True])
    rate = history_failure_rate(data, "key", is_train, lag_days=0, smoothing=2)
    # prior of each row = failure rate of the training labels filed strictly before it
    assert np.isnan(rate[0])                                     # no earlier label at all: undefined
    assert rate[1] == pytest.approx(0.0)                         # prior 0/1, no earlier "a"
    assert rate[2] == pytest.approx((1 + 2 * 0.5) / (1 + 2))     # prior 1/2, one earlier "a" failure
    assert rate[3] == pytest.approx((1 + 2 / 3) / (2 + 2))       # test row: prior 1/3, "a" 1 of 2
    assert rate[4] == pytest.approx(1 / 3)                       # same-day rows are not "earlier"
    rate_lag = history_failure_rate(data, "key", is_train, lag_days=400, smoothing=2)
    assert np.isnan(rate_lag[1])                                 # 2009 label not 400 days old yet
    assert rate_lag[2] == pytest.approx(0.0)                     # prior from the 2009 label only
    assert rate_lag[3] == pytest.approx((1 + 2 * 0.5) / (1 + 2))  # prior 1/2, only the 2010 "a" label


@pytest.mark.parametrize("lag_days", [0, 400])
def test_rows_without_label_history_have_undefined_rates(applications, lag_days):
    f = features(applications, lag_days)
    first_train = applications.loc[applications["filing_year"] <= TRAIN_LAST, "filing_date"].min()
    expected = (applications["filing_date"] - pd.Timedelta(days=lag_days)) > first_train
    np.testing.assert_array_equal(f["has_label_history"].to_numpy(), expected.to_numpy())
    for col in ["owner_fail_rate", "attorney_fail_rate"]:
        assert f.loc[~f["has_label_history"], col].isna().all()
        assert f.loc[f["has_label_history"], col].notna().all()


def test_prior_count_strictly_earlier():
    df = pd.DataFrame({
        "row_id": ["1", "2", "3", "4"],
        "key": ["a", "a", "a", "b"],
        "filing_date": pd.to_datetime(["2010-01-01", "2010-01-01", "2011-01-01", "2011-01-01"]),
    }).set_index("row_id", drop=False)
    assert prior_count(df, "key", ["1", "2", "3", "4"]).tolist() == [0, 0, 2, 0]


def test_model_features_exclude_ids_and_leaky_columns(applications):
    f = features(applications)
    numeric, categorical, text = feature_groups(f.columns)
    used = set(numeric + categorical + [text])
    assert not used & set(ID_COLUMNS + EXCLUDED + LEAKAGE_COLUMNS)
    assert "filing_year" not in used


def test_real_split_years_do_not_overlap():
    path = config.PROCESSED / "features_test_lagq.parquet"
    if not path.exists():
        pytest.skip("run scripts/run_pipeline.py first")
    f = pd.read_parquet(path, columns=["filing_year", "is_train", "row_id"])
    assert f.loc[f["is_train"], "filing_year"].max() <= config.TRAIN_LAST_YEAR
    assert f.loc[~f["is_train"], "filing_year"].min() > config.TRAIN_LAST_YEAR
    assert f["row_id"].is_unique
