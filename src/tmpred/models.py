"""Preprocessing pipeline, models, search spaces and time-based tuning."""
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import N_JOBS, RANDOM_STATE

BASELINE = "Baseline (majority)"


def make_preprocessor(numeric, categorical, text=None, svd_components=50,
                      attorney_onehot=False, max_attorneys=100):
    """Scale numeric columns, one-hot encode categories, TF-IDF + SVD on the goods text.

    Everything is inside the pipeline, so it is fit on training rows only.
    attorney_onehot=True adds one-hot columns for the most frequent attorneys
    (used in the encoding experiment instead of the failure-rate feature).
    """
    parts = [
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]
    if text is not None:
        parts.append(("text", Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", min_df=5, max_features=20000,
                                      sublinear_tf=True)),
            ("svd", TruncatedSVD(n_components=svd_components, random_state=RANDOM_STATE)),
        ]), text))
    if attorney_onehot:
        parts.append(("attorney", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                max_categories=max_attorneys), ["attorney_name"]))
    return ColumnTransformer(parts, sparse_threshold=0)


def make_models():
    """The six classifiers plus the majority baseline, with default settings."""
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                n_jobs=N_JOBS, random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=N_JOBS,
                                   deterministic=True, force_col_wise=True),
        "KNN": KNeighborsClassifier(n_jobs=N_JOBS),
        "MLP": MLPClassifier(early_stopping=True, max_iter=200, random_state=RANDOM_STATE),
    }


# search spaces (prefix "model__" refers to the model step of the pipeline)
PARAM_SPACES = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [6, 10, 15, 20],
                      "model__min_samples_leaf": [20, 50, 100, 200]},
    "Random Forest": {"model__max_depth": [10, 20, None],
                      "model__min_samples_leaf": [5, 20, 50],
                      "model__max_features": ["sqrt", 0.3]},
    "LightGBM": {"model__num_leaves": [31, 63, 127],
                 "model__learning_rate": [0.03, 0.05, 0.1],
                 "model__n_estimators": [300, 600],
                 "model__min_child_samples": [20, 100]},
    "KNN": {"model__n_neighbors": [15, 51, 101],
            "model__weights": ["uniform", "distance"]},
    "MLP": {"model__hidden_layer_sizes": [(64,), (128, 64), (64, 32)],
            "model__alpha": [1e-4, 1e-3, 1e-2],
            "model__learning_rate_init": [1e-3, 3e-3]},
}


def make_pipeline(model, numeric, categorical, text, params=None, smote=False, **pre_kwargs):
    """Preprocessor + model (+ SMOTE after preprocessing, on training rows only)."""
    pre = make_preprocessor(numeric, categorical, text, **pre_kwargs)
    if smote:
        pipe = ImbPipeline([("pre", pre), ("smote", SMOTE(random_state=RANDOM_STATE)), ("model", clone(model))])
    else:
        pipe = Pipeline([("pre", pre), ("model", clone(model))])
    if params:
        pipe.set_params(**params)
    return pipe


def tune_on_validation(name, fit_df, val_df, numeric, categorical, text, n_iter=8,
                       sample=60_000, verbose=True):
    """Random search scored on a *later* period instead of random CV folds.

    Each candidate is fit on a stratified sample of `fit_df` (first training year to 2016) and scored by PR-AUC on
    `val_df` (2017-2018), whose failure-rate features are frozen at 2016 like the test years are
    frozen at 2018. Random CV folds mix years and gave over-optimistic scores (PR-AUC ~0.53 vs ~0.44).
    Returns (best params, DataFrame of all candidates).
    """
    model = make_models()[name]
    space = PARAM_SPACES[name]
    n_combos = int(np.prod([len(v) for v in space.values()]))
    candidates = list(ParameterSampler(space, n_iter=min(n_iter, n_combos), random_state=RANDOM_STATE))
    if sample and len(fit_df) > sample:
        fit_df, _ = train_test_split(fit_df, train_size=sample, stratify=fit_df["failed"],
                                     random_state=RANDOM_STATE)
    cols = numeric + categorical + [text]
    rows = []
    for params in candidates:
        start = time.time()
        pipe = make_pipeline(model, numeric, categorical, text, params)
        pipe.fit(fit_df[cols], fit_df["failed"])
        score = average_precision_score(val_df["failed"], pipe.predict_proba(val_df[cols])[:, 1])
        rows.append({"model": name, **{k.replace("model__", ""): v for k, v in params.items()},
                     "val PR-AUC": score, "seconds": round(time.time() - start, 1), "_params": params})
    table = pd.DataFrame(rows).sort_values("val PR-AUC", ascending=False)
    best = table.iloc[0]["_params"]
    if verbose:
        print(f"{name:20s} best val PR-AUC {table['val PR-AUC'].max():.3f}  "
              f"{ {k.replace('model__', ''): v for k, v in best.items()} }")
    return best, table.drop(columns="_params")
