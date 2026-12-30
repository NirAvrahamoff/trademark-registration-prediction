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

The history features of an application filed in the first 801 days of 2000 have no label old enough to use (see Key findings 1), so
they are undefined. These 22,202 applications, filed before 14 March 2002, are never used to fit a model: the "train 2000+" runs fit
on 2002-03-14 onwards. The 2011+ runs, including the final model, are not affected.

| Part | Filing years | Applications | Failure rate | Used for |
|---|---|---|---|---|
| fit | 2011-2016 | 57,673 | 16.8% | fitting during tuning / validation |
| validation | 2017-2018 | 21,179 | 14.4% | every modeling decision |
| train | 2011-2018 | 78,852 | 16.2% | refitting the chosen models |
| **test** | **2019-2022** | **47,047** | **13.9%** | **one final evaluation** |

## Results

All numbers are on the **test years 2019-2022** (47,047 applications, 13.9% failed).
Every choice (model, hyperparameters, threshold, imbalance strategy, features, training window) was made on the 2017-2018 validation years.
The test years were not used for any of them: they were scored only after the choices were fixed. They are scored for all four runs in
the before / after comparison and for the analyses in notebook 05, but none of those results fed back into a choice.
The main metric is **PR-AUC**, because failures are the minority class; a no-skill model scores 0.139.

**Two kinds of 95% interval** are reported, each from 500 bootstrap resamples of the test set:
- **row:** resample applications;
- **cluster:** resample whole attorneys, with every application that has no attorney as its own cluster. That gives 20,380 clusters:
  1,709 attorneys plus 18,671 applications without one.

Applications filed by the same attorney are not independent (the attorney's failure rate is a feature, and their errors move together),
so the cluster interval is the honest one. It is more than twice as wide as the row interval.

### Final model comparison

Final setting: models fit on 2011-2018, with an 801-day label delay in the history features.

| Model | Val PR-AUC | **Test PR-AUC** | 95% CI, row | 95% CI, cluster (attorney) | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| **LightGBM** (chosen on validation) | **0.447** | **0.358** | [0.347, 0.369] | [0.333, 0.386] | **0.727** | 0.337 | 0.396 | 0.364 |
| Random Forest | 0.429 | 0.344 | [0.332, 0.355] | [0.320, 0.372] | 0.717 | 0.328 | 0.393 | 0.357 |
| MLP | 0.387 | 0.306 | [0.295, 0.316] | [0.285, 0.329] | 0.701 | 0.311 | 0.374 | 0.340 |
| Logistic Regression | 0.380 | 0.294 | [0.283, 0.304] | [0.273, 0.318] | 0.699 | 0.301 | 0.364 | 0.330 |
| Decision Tree | 0.330 | 0.273 | [0.263, 0.283] | [0.252, 0.298] | 0.660 | 0.281 | 0.337 | 0.306 |
| KNN | 0.296 | 0.254 | [0.244, 0.264] | [0.233, 0.277] | 0.647 | 0.238 | 0.398 | 0.298 |
| Majority baseline | 0.144 | 0.139 | | | 0.500 | - | - | 0.000 |

Precision, recall and F1 use the F1-optimal threshold chosen on validation (0.21 for LightGBM, which flags 16% of the test applications).
With the cluster intervals, LightGBM and Random Forest (0.014 apart) are not clearly different; the gaps to the other models are clear.
The top 10% of applications by predicted risk fail at 41% (2.9× the average) and contain 29% of all failures. The top 30% contain 57%.
LightGBM's probabilities are well calibrated on test (the middle bins fail about 0.02 more often than predicted).

LightGBM's hyperparameters were picked on validation: 63 leaves beat 31 leaves by 0.0015 validation PR-AUC. With 31 leaves the test
PR-AUC would be 0.360 instead of 0.358. This is reported only for transparency; the choice stays with validation.

### Before / after

| Version | Model chosen | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 |
|---|---|---|---|---|---|
| original `main` | Random Forest | 0.419 | 0.348 | 0.728 | 0.366 |
| original `nir` (starting point) | LightGBM | 0.439 | 0.353 | 0.728 | **0.368** |
| new code, lag 0, train 2000+ (≈ original setup) | LightGBM | 0.440 | 0.355 | 0.729 | 0.360 |
| new code, lag 801 d, train 2000+ | LightGBM | 0.435 | 0.354 | 0.725 | 0.365 |
| new code, lag 0, train 2011+ | LightGBM | **0.452** | **0.361** | 0.730 | 0.356 |
| **new code, lag 801 d, train 2011+ (final)** | LightGBM | 0.447 | 0.358 | 0.727 | 0.364 |

Effect of each change on LightGBM's test PR-AUC (paired bootstrap, 500 resamples; row / cluster by attorney):

| Change | Δ test PR-AUC | 95% interval, row | better in (row) | 95% interval, cluster | better in (cluster) |
|---|---|---|---|---|---|
| label delay 801 d vs 0 (train 2011+) | -0.0027 | -0.007 to +0.001 | 9% | -0.008 to +0.002 | 14% |
| label delay 801 d vs 0 (train 2000+) | -0.0011 | -0.005 to +0.003 | 35% | -0.007 to +0.004 | 36% |
| training window 2011+ vs 2000+ (lag 801 d) | +0.0045 | -0.001 to +0.010 | 94% | -0.002 to +0.011 | 92% |
| all changes (final vs new code at the original setup) | +0.0034 | -0.002 to +0.010 | 88% | -0.004 to +0.010 | 83% |

(Δ is the observed difference; the bootstrap means agree to within 0.0003.) **No change is significant on its own.** The 2011+ window
is positive in more than 90% of resamples, but both intervals include 0.

What got worse:
- **Test F1 of the final model is 0.364, below the original 0.368.** The threshold picked on validation (0.21) sits a little above the test
  optimum (about 0.16, where F1 is 0.369). F1 at a single threshold is also noisier than PR-AUC. Ranking quality (PR-AUC) improved
  slightly; F1 did not.
- **The label delay costs a little accuracy, within noise:** -0.003 with the 2011+ window and -0.001 with the 2000+ window. It is kept
  because it is correct, not because it helps: without it the features use outcomes that were not yet known on the filing date.
- **The overall gain is small and not significant:** from 0.353 (original `nir`) and 0.355 (new code, original setup) to 0.358.
- **Per model**, compared with the original `nir` test PR-AUC: the decision tree went down (0.289 → 0.273), KNN went down (0.256 → 0.254)
  and Random Forest is unchanged (0.344). LightGBM (0.353 → 0.358), logistic regression (0.281 → 0.294) and MLP (0.290 → 0.306) went up.
- The validation scores are higher than the original ones partly because the validation years are now treated like test years. The original
  used random-fold CV, which is not comparable.

## Key findings

1. **Label delay, estimated from the data.** For registered applications filed 2000-2016 (n = 134,728), the time from filing to registration
   has median 573 days, 75th percentile 674, **90th 801**, 95th 905 and 99th 1,230 days. The history features (owner / attorney failure
   rates, and the smoothing prior they shrink towards) now only use outcomes of applications filed at least 801 days earlier.
   **801 days is an approximation based on registered applications only.** Failed applications have no decision date in the file, and
   `last_update` cannot be used for them: it changes for many reasons (renewal notices, corrections, data migrations), so it is only an
   upper bound. Refusals and abandonments may take longer or shorter than registrations.
   To check how much this matters, the validation run was repeated for lags from 0 to 2,000 days (5.5 years). The validation PR-AUC stays
   between 0.441 and 0.452, with no trend past 801 days (0.447 at 801, 0.444 at 1,500 and at 2,000). Results are reported for both lag 0
   and lag 801 (tables above). The leak was real but worth almost nothing.
2. **The leak did inflate the features on the training rows.** With lag 0 the owner failure rate had a single-feature AUC of 0.65 on training
   rows but 0.60 on test rows. With the delay they are 0.58 and 0.59 (notebook 03).
3. **The filing system changed in 2010.** After Israel joined the Madrid Protocol, about half of all applications come through the international
   route. On validation, every training start year from 2008 to 2012 beats starting in 2000 (LightGBM 0.440-0.447 vs 0.432), and 2011 was
   chosen. On test the 2011+ window is still positive (+0.004), but within noise (see the table above).
4. **What predicts failure:** the goods text matters most (removing it costs 0.07 validation PR-AUC). Next come figurative elements (fewer
   failures), a Hebrew owner name (more), the attorney's experience (on test, filings by small offices with 1-10 prior filings fail at 27%, vs 16% with no attorney and 10% for the largest firms)
   and the owner / attorney track record.
5. **A random split overstates quality:** 0.490 test PR-AUC with a random 80/20 split vs 0.358 with the time split.
6. **Performance decays over time.** Test PR-AUC by year: 0.437 (2019), 0.355, 0.311, 0.326 (2022). Retraining every year helps
   (+0.008 in 2020, +0.018 in 2021, +0.022 in 2022), but most of the decline remains.
7. **Imbalance handling:** class weights and SMOTE give no gain over a plain LightGBM with a tuned threshold.
8. **Clustering** (K-Means++, k = 30, chosen by silhouette; Ward agrees, ARI 0.82; DBSCAN finds no useful structure): service clusters fail
   most (telecom and IT services 23%), chemicals and pharmaceuticals least (9-10%). Software filed in classes 9 + 42 + 35 together fails at
   11.5%, half the rate of IT services filed in class 42 alone (23%). Inside a single class, goods lists that copy the official class heading
   fail most (class 35: 10% to 34% between sub-groups). **This within-class result is exploratory.** The sub-groups are found and tested
   on the same applications, k is picked from the data, five classes are searched, and applications of one attorney are not independent.
   Its chi-square p-values are therefore descriptive, not confirmatory tests. The cluster label does not improve the classifier
   (validation 0.4468 → 0.4474, within noise).
9. **Self-training does not help:** with 1%, 5% or 20% of the labels, adding pseudo-labels is worse than the labeled-only model in five of six
   settings and better in one by 0.003 (5% labels, threshold 0.9), within noise. The confident pseudo-labels are only 0.6-2.5% "failed",
   so they mostly reinforce the majority class.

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

python scripts/run_pipeline.py      # clean -> label delay -> features -> tuning -> final models   (~7-16 min on 10 cores; 14 min last run)
python scripts/run_notebooks.py     # executes notebooks 01-07 in order, writes figures/ and outputs/   (~8 min)
pytest                              # 34 tests (~10 s)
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
    evaluation.py         metrics, thresholds, row and cluster bootstrap, gains, calibration, error analysis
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

The project was split into two parts with one owner each. The problem and target definition, and the final review of the results, were done together.

- **Nir Avrahamoff:** data loading and cleaning, the target and the label delay, feature engineering and the leakage checks, the classification models, tuning and evaluation (notebooks 02-05), the `tmpred` package, the tests and the pipeline scripts.
- **Itamar Rot:** exploratory data analysis (notebook 01), the unsupervised part: the four clustering methods and the sub-groups inside the large Nice classes (notebook 06), the self-training experiment (notebook 07), and the figures and written readings for these parts.
