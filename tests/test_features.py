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

    # Any training label also moves the global rate g used for smoothing. A row that does not
    # "see" the changed label moves by s*dg/(n+s) <= |dg|; a row that sees it moves by ~1/(n+s) >> |dg|.
    train = applications["filing_year"] <= TRAIN_LAST
    dg = abs(changed.loc[train, "failed"].mean() - applications.loc[train, "failed"].mean())
    delta = (base["owner_fail_rate"] - after["owner_fail_rate"]).abs()
    same_owner = applications["owner_en"] == applications.loc[i, "owner_en"]
    sees_label = same_owner & (applications["filing_date"]
                               > applications.loc[i, "filing_date"] + pd.Timedelta(days=lag_days))
    assert (delta[~sees_label] <= dg + 1e-12).all()
    assert sees_label.any()
    assert (delta[sees_label] > dg).all()


def test_failure_rate_formula():
    data = pd.DataFrame({
        "key": ["a", "a", "a", "b"],
        "filing_date": pd.to_datetime(["2010-01-01", "2011-01-01", "2012-01-01", "2012-01-01"]),
        "failed": [1, 0, 1, 0],
    })
    is_train = np.array([True, True, False, True])
    g = data.loc[is_train, "failed"].mean()          # 1/3
    rate = history_failure_rate(data, "key", is_train, lag_days=0, smoothing=2)
    assert rate[0] == pytest.approx(g)                              # nothing earlier
    assert rate[1] == pytest.approx((1 + 2 * g) / (1 + 2))          # one earlier failure
    assert rate[2] == pytest.approx((1 + 2 * g) / (2 + 2))          # test row: both training rows
    rate_lag = history_failure_rate(data, "key", is_train, lag_days=400, smoothing=2)
    assert rate_lag[1] == pytest.approx(g)                          # 2010 label not 400 days old yet
    assert rate_lag[2] == pytest.approx((1 + 2 * g) / (1 + 2))      # only the 2010 label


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
