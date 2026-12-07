import numpy as np
import pytest

from tmpred.evaluation import best_f1_threshold, bootstrap_ci, evaluate, gains_table
from tmpred.features import build_features, feature_groups
from tmpred.models import make_models, make_pipeline
from tests.conftest import make_applications


def test_best_f1_threshold_separates_perfectly():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_f1_threshold(y, p)
    assert 0.3 < t <= 0.8
    assert evaluate(y, p, t)["F1"] == 1.0


def test_gains_table_totals():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.2, 1000)
    t = gains_table(y, rng.random(1000))
    assert t["n"].sum() == 1000
    assert t["cum_share_of_failures"].iloc[-1] == pytest.approx(1.0)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.3, 2000)
    p = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    lo, hi = bootstrap_ci(y, p, n_boot=200)
    from sklearn.metrics import average_precision_score
    assert lo <= average_precision_score(y, p) <= hi


@pytest.mark.parametrize("name", ["LightGBM", "Random Forest", "MLP", "Logistic Regression"])
def test_models_are_reproducible(name):
    """Same data + fixed seeds -> identical predictions on two independent fits."""
    apps = make_applications(n=600, seed=3)
    f = build_features(apps, apps, lag_days=0, train_last_year=2017)
    numeric, categorical, text = feature_groups(f.columns)
    cols = numeric + categorical + [text]
    train, test = f[f["is_train"]], f[~f["is_train"]]
    preds = []
    for _ in range(2):
        pipe = make_pipeline(make_models()[name], numeric, categorical, text, svd_components=2)
        pipe.fit(train[cols], train["failed"])
        preds.append(pipe.predict_proba(test[cols])[:, 1])
    np.testing.assert_array_equal(preds[0], preds[1])
