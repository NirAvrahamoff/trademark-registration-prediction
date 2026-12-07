# Predicting Trademark Registration Failure in Israel

Data Mining 2026 course project, Ariel University.

**Team:** Nir Avrahamoff, Itamar Rot

## Goal

Predict, from what is known on the day a trademark application is filed in Israel, whether it will **fail to be registered**.
The project has two parts:

1. **Classification:** an end-to-end pipeline comparing six models plus baselines, with a strict time-based evaluation.
2. **Unsupervised analysis:** four clustering methods on the same applications, plus a semi-supervised experiment.

## Dataset

**Source:** Israel Patent Office, "סימני מסחר" (Trademark Database), data.gov.il: https://data.gov.il/dataset/simaneymisahr

`data/raw/trademarks.csv.gz` is the original CSV (gzip): 364,238 applications from 1920 to 2026, 31 columns.
Known problems, handled in `tmpred.data`: 42 invalid UTF-8 bytes (replaced), 123 malformed rows (dropped), and an empty 31st
column caused by a trailing comma on every line.

**Target.** An application *failed* if it was decided (status registered, closed or non-payment) and never got a registration date.
`status` alone is not a valid label: 141,354 of the 196,066 "closed" applications were registered and lapsed later.
"Failed" mixes refusals with applications the applicant abandoned; the file does not separate them.

**Rows kept:** decided applications filed 2000-2022 that list at least one Nice class. That gives **227,463 applications, 15.0% failed**.
(The 26 applications without a Nice class all failed. That looks like a record artifact, so they are dropped.)

| Part | Filing years | Applications | Failure rate | Used for |
|---|---|---|---|---|
| fit | 2011-2016 | 57,673 | 16.8% | fitting during tuning / validation |
| validation | 2017-2018 | 21,179 | 14.4% | every modeling decision |
| train | 2011-2018 | 78,852 | 16.2% | refitting the chosen models |
| **test** | **2019-2022** | **47,047** | **13.9%** | **one final evaluation** |

## Results

All numbers are on the **test years 2019-2022** (47,047 applications, 13.9% failed), evaluated once.
Every choice (model, hyperparameters, threshold, imbalance strategy, features, training window) was made on the 2017-2018 validation years.
The main metric is **PR-AUC**, because failures are the minority class; a no-skill model scores 0.139.

### Final model comparison

Final setting: models fit on 2011-2018, with an 801-day label delay in the history features.

| Model | Val PR-AUC | **Test PR-AUC** [95% CI] | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **LightGBM** (chosen on validation) | **0.454** | **0.363** [0.352, 0.374] | **0.728** | 0.371 | 0.351 | 0.361 |
| Random Forest | 0.430 | 0.349 [0.337, 0.360] | 0.722 | 0.338 | 0.382 | 0.359 |
| MLP | 0.391 | 0.317 [0.305, 0.327] | 0.709 | 0.294 | 0.426 | 0.348 |
| Logistic Regression | 0.380 | 0.293 [0.283, 0.303] | 0.699 | 0.300 | 0.369 | 0.331 |
| Decision Tree | 0.335 | 0.274 [0.265, 0.284] | 0.662 | 0.263 | 0.413 | 0.321 |
| KNN | 0.296 | 0.254 [0.244, 0.264] | 0.647 | 0.257 | 0.341 | 0.293 |
| Majority baseline | 0.144 | 0.139 | 0.500 | - | - | 0.000 |

Precision, recall and F1 use the F1-optimal threshold chosen on validation (0.25 for LightGBM, which flags 13% of the test applications).
The top 10% of applications by predicted risk fail at 41% (2.9× the average) and contain 29% of all failures. The top 30% contain 58%.
LightGBM's probabilities are well calibrated on test.

### Before / after

| Version | Model chosen | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 |
|---|---|---|---|---|---|
| original `main` | Random Forest | 0.419 | 0.348 | 0.728 | 0.366 |
| original `nir` (starting point) | LightGBM | 0.439 | 0.353 | 0.728 | **0.368** |
| new code, lag 0, train 2000+ (≈ original setup) | LightGBM | 0.435 | 0.355 | 0.731 | 0.371 |
| new code, lag 801 d, train 2000+ | LightGBM | 0.440 | 0.353 | 0.729 | 0.368 |
| new code, lag 0, train 2011+ | LightGBM | 0.450 | 0.363 | 0.729 | 0.372 |
| **new code, lag 801 d, train 2011+ (final)** | LightGBM | **0.454** | **0.363** | 0.728 | 0.361 |

Effect of each change on LightGBM's test PR-AUC (paired bootstrap, 500 resamples of the test set):

| Change | Δ test PR-AUC | 95% interval | Better in |
|---|---|---|---|
| label delay 801 d vs 0 (train 2011+) | +0.0005 | -0.003 to +0.004 | 61% |
| label delay 801 d vs 0 (train 2000+) | -0.0021 | -0.006 to +0.002 | 11% |
| training window 2011+ vs 2000+ (lag 801 d) | **+0.0101** | +0.005 to +0.016 | 100% |
| all changes (final vs new code at the original setup) | **+0.0080** | +0.003 to +0.014 | 100% |

What got worse:
- **Test F1 of the final model is 0.361, below the original 0.368.** The threshold picked on validation (0.25) sits a little above the test
  optimum (about 0.20, where F1 is 0.37). F1 at a single threshold is also noisier than PR-AUC. Ranking quality (PR-AUC) improved; F1 did not.
- **The label delay itself buys no accuracy.** Its effect is within noise in both windows, slightly negative with the 2000+ window. It is kept
  because it is correct, not because it helps: the original features used outcomes that were not yet known on the filing date.
- **Per model**, compared with the original `nir` test PR-AUC: the decision tree went down (0.289 → 0.274) and KNN went down (0.256 → 0.254).
  LightGBM (0.353 → 0.363), Random Forest (0.344 → 0.349), logistic regression (0.281 → 0.293) and MLP (0.290 → 0.317) went up.
- The validation scores are higher than the original ones partly because the validation years are now treated like test years. The original
  used random-fold CV, which is not comparable.

## Key findings

1. **Label delay, estimated from the data.** For registered applications filed 2000-2016 (n = 134,728), the time from filing to registration
   has median 573 days, 75th percentile 674, **90th 801**, 95th 905 and 99th 1,230 days. The history features (owner / attorney failure rates)
   now only use outcomes of applications filed at least 801 days earlier. Results are reported for both lag 0 and lag 801 (tables above).
   On validation the score is flat (0.448-0.454) for every lag from 0 to 1,230 days. The leak was real but worth almost nothing.
2. **The leak did inflate the features on the training rows.** With lag 0 the owner failure rate had a single-feature AUC of 0.65 on training
   rows but 0.59 on test rows. With the delay, both are 0.59 (notebook 03).
3. **The filing system changed in 2010.** After Israel joined the Madrid Protocol, about half of all applications come through the international
   route. Training only on 2011+ beats training on 2000+ on validation for every start year in 2008-2012, and it is the one change that
   clearly improves the test score.
4. **What predicts failure:** the goods text matters most (removing it costs 0.07 validation PR-AUC). Next come figurative elements (fewer
   failures), a Hebrew owner name (more), the attorney's experience (on test, filings by small offices with 1-10 prior filings fail at 27%, vs 16% with no attorney and 10% for the largest firms)
   and the owner / attorney track record.
5. **A random split overstates quality:** 0.464 test PR-AUC with a random 80/20 split vs 0.363 with the time split.
6. **Performance decays over time.** Test PR-AUC by year: 0.433 (2019), 0.363, 0.318, 0.337 (2022). Retraining every year helps only a little
   (+0.007 to +0.010 in 2020-2022).
7. **Imbalance handling:** class weights and SMOTE give no gain over a plain LightGBM with a tuned threshold.
8. **Clustering** (K-Means++, k = 30, chosen by silhouette; Ward agrees, ARI 0.82; DBSCAN finds no useful structure): service clusters fail
   most (telecom and IT services 23%), chemicals and pharmaceuticals least (9-10%). Software filed in classes 9 + 42 + 35 together fails at
   11.5%, half the rate of IT services filed in class 42 alone (23%). Inside a single class, goods lists that copy the official class heading
   fail most (class 35: 10% to 34% between sub-groups). The cluster label does not improve the classifier (0.454 → 0.450 on validation).
9. **Self-training does not help:** with 1%, 5% or 20% of the labels, adding pseudo-labels never beats the labeled-only model. The confident
   pseudo-labels are 1-3% "failed", so they mostly reinforce the majority class.

**Caveats.** "Failed" mixes refusals and abandoned applications. The data has no reason for failure, such as an earlier conflicting mark or an
opposition, and those reasons drive most failures. Most failed applications therefore look like ordinary ones in the filing data, and
that limits any model built on these features.

## How to run

Requires Python 3.11+ (tested with 3.13 and 3.14).

```bash
git clone https://github.com/NirAvrahamoff/trademark-registration-prediction.git
cd trademark-registration-prediction
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # installs the tmpred package + pinned dependencies + jupyter/pytest

python scripts/run_pipeline.py      # clean -> label delay -> features -> tuning -> final models   (~7-16 min on 10 cores)
python scripts/run_notebooks.py     # executes notebooks 01-07 in order, writes figures/ and outputs/   (~7 min)
pytest                              # 20 tests (~10 s)
```

Every step caches its result (`data/processed/`, `outputs/`), so the notebooks can also be opened and run one by one in Jupyter
(`jupyter lab notebooks/`). If a cached file is missing, the notebook computes it. `python scripts/run_pipeline.py --force` recomputes everything.
The notebooks import the installed `tmpred` package; they need no path changes.

**Troubleshooting (macOS):** LightGBM needs the OpenMP runtime. If `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`,
run `brew install libomp`. If Homebrew runs under Rosetta (Intel prefix `/usr/local`) on an Apple-silicon Mac, its libomp has the wrong architecture.
In that case, point LightGBM at the arm64 copy that scikit-learn ships:

```bash
L=.venv/lib/python3.*/site-packages/lightgbm/lib/lib_lightgbm.dylib
install_name_tool -change @rpath/libomp.dylib @loader_path/../../sklearn/.dylibs/libomp.dylib $L && codesign --force -s - $L
```

**Reproducibility:** all randomness is seeded (`tmpred.config.RANDOM_STATE = 42`), LightGBM runs with `deterministic=True`, dependency versions
are pinned in `pyproject.toml`, and `tests/test_models_and_evaluation.py` checks that two fits give identical predictions. Refitting the final
run from scratch reproduces every model's test predictions exactly; Random Forest differs by at most 4e-16 (floating-point order in parallel trees).

## Repository structure

```
data/raw/                 original data (gzip)
data/processed/           cached clean data, features, predictions (generated, git-ignored)
src/tmpred/               the package: all shared logic
    config.py             paths, years, seeds, label-delay quantile, training window
    data.py               load, clean, target, dataset filters, label-delay estimate
    features.py           feature engineering (history features with label delay)
    models.py             preprocessing pipeline, models, search spaces, time-based tuning
    evaluation.py         metrics, thresholds, bootstrap, gains, calibration, error analysis
    plots.py              shared plot helpers
    clustering.py         product representation, DBSCAN knee, within-class clustering
    pipeline.py           cached end-to-end steps used by the scripts and notebooks
scripts/run_pipeline.py   runs every pipeline step
scripts/run_notebooks.py  executes the notebooks in order
notebooks/
    01_eda.ipynb                  the raw data, outcome recording, trends, which details relate to failure
    02_cleaning_and_target.ipynb  cleaning steps, target, label delay, time split
    03_features.ipynb             features and leakage checks, drift, goods-text words
    04_models.ipynb               baselines, training window, tuning, model comparison, imbalance, variants (validation only)
    05_evaluation.ipynb           test results, before/after, calibration, gains, SHAP, error analysis, time robustness
    06_clustering.ipynb           K-Means++, Ward, GMM, DBSCAN; within-class sub-groups; cluster as a feature
    07_self_training.ipynb        semi-supervised experiment
tests/                    pytest suite (target, filters, leakage, reproducibility)
figures/                  every figure, prefixed with its notebook number
outputs/                  metrics, parameters, cluster profiles (models/ is git-ignored)
results_original/         frozen results of the original main and nir branches, for comparison
```

## Team contributions

[to be completed]
