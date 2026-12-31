"""End-to-end steps with on-disk caching.

Each step saves its result and reloads it next time unless ``force=True``, so the notebooks can
show a step without re-running everything before it. ``scripts/run_pipeline.py`` runs all steps.

Two feature versions are always built:

* ``lag0`` - failure rates use every earlier training label (the original features);
* ``lagq`` - failure rates only use labels at least ``lag_days`` old, with ``lag_days`` estimated
  from the data (90th percentile of filing -> registration time). This is the main setting.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import build_dataset, clean, estimate_label_lag, load_raw, time_to_registration
from .evaluation import best_f1_threshold, evaluate
from .features import build_features, feature_groups, model_columns
from .models import BASELINE, PARAM_SPACES, make_models, make_pipeline, tune_on_validation

CLEAN_PATH = config.PROCESSED / "clean.parquet"
LAG_PATH = config.OUTPUTS / "label_lag.json"
MAIN = "lagq"
MAIN_FIRST_YEAR = config.TRAIN_FIRST_YEAR


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# steps already recomputed in this process (used when config.USE_CACHE is False)
_recomputed = set()


def _cached(step, *paths, force=False):
    """True if `step` can be reloaded from `paths` instead of being recomputed.

    With config.USE_CACHE False, a step is recomputed once per process and reused after that.
    """
    if force or not all(path.exists() for path in paths):
        return False
    return config.USE_CACHE or step in _recomputed


# ---------------------------------------------------------------- data
def load_clean(force=False):
    """Full cleaned file (all years, all statuses), cached as parquet."""
    meta_path = CLEAN_PATH.with_suffix(".json")
    if CLEAN_PATH.exists() and meta_path.exists() and not force:
        df = pd.read_parquet(CLEAN_PATH)
        df.attrs = json.loads(meta_path.read_text())
        return df
    df = clean(load_raw())
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    meta = {"n_raw_rows": int(df.attrs["n_raw_rows"])}
    df.attrs = {}
    df.to_parquet(CLEAN_PATH, index=False)
    meta_path.write_text(json.dumps(meta))
    df.attrs = meta
    return df


def load_data(force=False):
    """(full cleaned file, modeling dataset)."""
    df = load_clean(force)
    return df, build_dataset(df)


# ---------------------------------------------------------------- label lag
def label_lag(data=None, force=False):
    """Estimated label delay (dict with lag_days and the distribution it came from)."""
    if _cached("label_lag", LAG_PATH, force=force):
        return json.loads(LAG_PATH.read_text())
    if data is None:
        _, data = load_data()
    days = time_to_registration(data, config.FIRST_YEAR, config.FIT_LAST_YEAR)
    info = {
        "lag_days": estimate_label_lag(data),
        "quantile": config.LABEL_LAG_QUANTILE,
        "estimated_on": f"registered applications filed {config.FIRST_YEAR}-{config.FIT_LAST_YEAR}",
        "n": int(len(days)),
        "days_percentiles": {str(q): float(days.quantile(q)) for q in [0.5, 0.75, 0.9, 0.95, 0.99]},
    }
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    LAG_PATH.write_text(json.dumps(info, indent=2))
    _recomputed.add("label_lag")
    return info


def lag_days_for(setting):
    return 0 if setting == "lag0" else label_lag()["lag_days"]


# ---------------------------------------------------------------- features
def _feature_path(setting, kind):
    return config.PROCESSED / f"features_{kind}_{setting}.parquet"


def build_feature_tables(force=False):
    """Build and save, for each lag setting:

    * ``test``: all 2000-2022 rows, labels of 2000-2018 used for failure rates;
    * ``val``:  2000-2018 rows, labels of 2000-2016 used (validation 2017-2018 treated like test).
    """
    paths = [_feature_path(s, k) for s in config.LAG_SETTINGS for k in ("test", "val")]
    if _cached("features", *paths, force=force):
        return
    df, data = load_data()
    lag = label_lag(data)
    _log(f"label lag = {lag['lag_days']} days")
    val_data = data[data["filing_year"] <= config.TRAIN_LAST_YEAR].reset_index(drop=True)
    for setting in config.LAG_SETTINGS:
        lag_days = lag_days_for(setting)
        _log(f"building features ({setting}, lag {lag_days} days)")
        build_features(df, data, lag_days, config.TRAIN_LAST_YEAR).to_parquet(_feature_path(setting, "test"), index=False)
        build_features(df, val_data, lag_days, config.FIT_LAST_YEAR).to_parquet(_feature_path(setting, "val"), index=False)
    _recomputed.add("features")


def load_features(setting=MAIN, kind="test"):
    path = _feature_path(setting, kind)
    build_feature_tables()   # returns at once if the features can be reused
    return pd.read_parquet(path)


def splits(setting=MAIN, first_year=MAIN_FIRST_YEAR):
    """Dict with train (first_year-2018), test (2019-2022), fit (first_year-2016), val (2017-2018).

    `first_year` only limits the rows models are fit on; the history features of every row were built
    from the labels of all earlier training years. Rows with no training label old enough to compute
    their failure rates (``has_label_history`` False: with lag 801 days, filed before mid-March 2002)
    are left out of train and fit. This only affects first_year = 2000.
    """
    feats = load_features(setting, "test")
    val_feats = load_features(setting, "val")
    lo, hi = config.VAL_YEARS
    train = feats["is_train"] & (feats["filing_year"] >= first_year) & feats["has_label_history"]
    fit = (val_feats["filing_year"] < lo) & (val_feats["filing_year"] >= first_year) & val_feats["has_label_history"]
    return {
        "train": feats[train].reset_index(drop=True),
        "test": feats[~feats["is_train"]].reset_index(drop=True),
        "fit": val_feats[fit].reset_index(drop=True),
        "val": val_feats[val_feats["filing_year"].between(lo, hi)].reset_index(drop=True),
    }


def run_name(setting, first_year):
    return f"{setting}_from{first_year}"


# ---------------------------------------------------------------- tuning
def _params_path(first_year):
    return config.OUTPUTS / f"best_params_from{first_year}.json"


def tuning_path(first_year=MAIN_FIRST_YEAR):
    return config.OUTPUTS / f"tuning_results_from{first_year}.csv"


def tune_all(first_year=MAIN_FIRST_YEAR, force=False, n_iter=8, sample=60_000):
    """Time-based hyperparameter search for every model (main lag setting, given training window)."""
    if _cached(f"tune_{first_year}", _params_path(first_year), tuning_path(first_year), force=force):
        return _read_params(first_year), pd.read_csv(tuning_path(first_year))
    s = splits(MAIN, first_year)
    numeric, categorical, text = feature_groups(s["fit"].columns)
    best, tables = {}, []
    for name in PARAM_SPACES:
        params, table = tune_on_validation(name, s["fit"], s["val"], numeric, categorical, text,
                                           n_iter=n_iter, sample=sample)
        best[name] = params
        tables.append(table)
    _params_path(first_year).write_text(json.dumps(best, indent=2, default=list))
    tuning = pd.concat(tables, ignore_index=True)
    tuning.to_csv(tuning_path(first_year), index=False)
    _recomputed.add(f"tune_{first_year}")
    return _read_params(first_year), tuning


def load_params(first_year=MAIN_FIRST_YEAR):
    """Best hyperparameters (tuned first if they can't be reused, see config.USE_CACHE)."""
    return tune_all(first_year)[0]


def _read_params(first_year):
    params = json.loads(_params_path(first_year).read_text())
    # JSON turns tuples into lists; MLP needs a tuple for hidden_layer_sizes
    for p in params.values():
        for k, v in p.items():
            if isinstance(v, list):
                p[k] = tuple(v)
    return params


# ---------------------------------------------------------------- final models
def _pred_path(setting, first_year):
    return config.PROCESSED / f"predictions_{run_name(setting, first_year)}.parquet"


def _results_path(setting, first_year):
    return config.OUTPUTS / f"results_{run_name(setting, first_year)}.csv"


def fit_all(setting=MAIN, first_year=MAIN_FIRST_YEAR, force=False, save_models=None):
    """For each model: fit on `first_year`-2016 (fit split, history features frozen at 2016),
    score 2017-2018 and pick the F1 threshold there; refit on `first_year`-2018 (train split) and
    predict 2019-2022 with that threshold. Hyperparameters come from ``tune_all(first_year)``.

    Saves validation + test probabilities, the metrics table and (optionally) the fitted models.
    Returns (results DataFrame, predictions DataFrame).
    """
    if _cached(f"fit_{run_name(setting, first_year)}", _results_path(setting, first_year),
               _pred_path(setting, first_year), force=force):
        return _read_results(setting, first_year)
    if save_models is None:
        save_models = (setting, first_year) == (MAIN, MAIN_FIRST_YEAR)
    s = splits(setting, first_year)
    cols = model_columns(s["train"].columns)
    numeric, categorical, text = feature_groups(s["train"].columns)
    params = tune_all(first_year)[0]
    models = make_models()

    val_pred = pd.DataFrame({"row_id": s["val"]["row_id"], "split": "val", "failed": s["val"]["failed"]})
    test_pred = pd.DataFrame({"row_id": s["test"]["row_id"], "split": "test", "failed": s["test"]["failed"]})
    rows = []
    model_dir = config.MODELS_DIR / run_name(setting, first_year)
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        start = time.time()
        factory = lambda: make_pipeline(model, numeric, categorical, text, params.get(name))
        pipe = factory().fit(s["fit"][cols], s["fit"]["failed"])
        val_p = pipe.predict_proba(s["val"][cols])[:, 1]
        threshold = 0.5 if name == BASELINE else best_f1_threshold(s["val"]["failed"], val_p)
        val_m = evaluate(s["val"]["failed"], val_p, threshold)
        pipe = factory().fit(s["train"][cols], s["train"]["failed"])
        test_p = pipe.predict_proba(s["test"][cols])[:, 1]
        test_m = evaluate(s["test"]["failed"], test_p, threshold)
        val_pred[name], test_pred[name] = val_p, test_p
        rows.append({"model": name, "val PR-AUC": val_m["PR-AUC"], "val ROC-AUC": val_m["ROC-AUC"],
                     "val F1": val_m["F1"], **test_m, "minutes": round((time.time() - start) / 60, 1)})
        if save_models:
            joblib.dump(pipe, model_dir / f"{name.split(' (')[0].replace(' ', '_').lower()}.joblib", compress=3)
        _log(f"{run_name(setting, first_year)} {name:20s} val PR-AUC {val_m['PR-AUC']:.3f} | test PR-AUC {test_m['PR-AUC']:.3f}")
    results = pd.DataFrame(rows).set_index("model")
    results.round(4).to_csv(_results_path(setting, first_year))
    preds = pd.concat([val_pred, test_pred], ignore_index=True)
    preds.to_parquet(_pred_path(setting, first_year), index=False)
    _recomputed.add(f"fit_{run_name(setting, first_year)}")
    return results, preds


def load_results(setting=MAIN, first_year=MAIN_FIRST_YEAR):
    """(results, predictions), refitting first if they can't be reused (see config.USE_CACHE)."""
    return fit_all(setting, first_year)


def _read_results(setting, first_year):
    results = pd.read_csv(_results_path(setting, first_year), index_col="model")
    preds = pd.read_parquet(_pred_path(setting, first_year))
    return results, preds


def best_model_name(results):
    """Model with the highest validation PR-AUC (the test set plays no part)."""
    return results.drop(index=BASELINE)["val PR-AUC"].idxmax()


def load_model(name, setting=MAIN, first_year=MAIN_FIRST_YEAR):
    fit_all(setting, first_year)   # refits (and saves the models) first if needed, see config.USE_CACHE
    path = config.MODELS_DIR / run_name(setting, first_year) / f"{name.split(' (')[0].replace(' ', '_').lower()}.joblib"
    return joblib.load(path)


def run_all(force=False):
    """Every cached step, in order."""
    config.set_seeds()
    t0 = time.time()
    load_clean(force)
    label_lag(force=force)
    build_feature_tables(force)
    for first_year in sorted({y for _, y in config.RUNS}, reverse=True):
        _log(f"tuning (training from {first_year})")
        tune_all(first_year, force)
    for setting, first_year in config.RUNS:
        _log(f"final models ({run_name(setting, first_year)})")
        fit_all(setting, first_year, force)
    _log(f"done in {(time.time() - t0) / 60:.1f} min")
