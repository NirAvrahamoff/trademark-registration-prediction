# Trademark Registration Failure Prediction (Israel)

Predicts, from the details available on the filing date, whether a trademark application filed in Israel will fail to be registered.

Machine Learning course project, Ariel University, 2026. Nir Avrahamoff and Itamar Rot.

**Result:** LightGBM reaches a test PR-AUC of **0.358** (95% CI 0.333 to 0.386) on applications filed 2019-2022, against 0.139 for a no-skill model. The top 10% of applications by predicted risk contain 29% of all failures.

## Data

Source: Israel Patent Office trademark database (סימני מסחר) on [data.gov.il](https://data.gov.il/dataset/simaneymisahr). The raw file, `data/raw/trademarks.csv.gz`, has 364,238 applications from 1920 to 2026 in 31 columns. `tmpred.data` handles its known problems: 42 invalid UTF-8 bytes, 123 malformed rows and an empty trailing column.

**Target.** An application has *failed* if it was decided (registered, closed or non-payment) and never received a registration date. The `status` column can't be used directly: 141,354 of the 196,066 "closed" applications were registered and later lapsed. "Failed" combines refusals and applications the applicant abandoned, which the file does not separate.

**Rows.** Decided applications filed 2000-2022 with at least one Nice class: 227,463 applications, 15.0% failed.

**Split.** By filing date, so the model is always evaluated on years it has not seen.

| Part | Years | Applications | Failed | Used for |
|---|---|---|---|---|
| fit | 2011-2016 | 57,673 | 16.8% | fitting during model selection |
| validation | 2017-2018 | 21,179 | 14.4% | every modeling decision |
| train | 2011-2018 | 78,852 | 16.2% | refitting the selected model |
| test | 2019-2022 | 47,047 | 13.9% | final evaluation |

## Method

**Features.** Filing route and registration type, Nice and Vienna classes, mark text properties, TF-IDF of the goods list reduced with SVD, owner and attorney type, prior filing counts, and smoothed historical failure rates of the owner and the attorney.

**Leakage control.** Columns filled after the decision (status, registration and expiry dates, last update) are never used. An application's outcome is known only after the decision, so the historical failure rates use only outcomes of applications filed at least 801 days earlier, including the global rate used for smoothing. The 801 days are the 90th percentile of time to registration for applications filed 2000-2016. The tests in `tests/test_features.py` change later labels and check that earlier features stay the same.

**Model selection.** Six models (logistic regression, decision tree, random forest, LightGBM, KNN, MLP) and a majority baseline. Hyperparameters, decision threshold, imbalance handling, feature variants and training window are all chosen on the 2017-2018 validation years. Training starts in 2011: after Israel joined the Madrid Protocol in 2010, about half of the applications come through the international route, and every start year between 2008 and 2012 beats 2000 on validation.

**Evaluation.** PR-AUC is the main metric because failures are the minority class. Confidence intervals come from 500 bootstrap resamples of whole attorneys (20,380 clusters, with each application without an attorney as its own cluster). Applications of the same attorney are not independent, and the attorney-level interval is about twice as wide as a row-level one. Resampling by owner instead gives narrower intervals than by attorney (0.344-0.375), so the attorney interval is the stricter of the two. Linking applications that share either an owner or an attorney puts 64% of the test set in one component, which is too coarse for a useful bootstrap; the result is in `outputs/robustness_intervals.csv` for reference.

```mermaid
flowchart LR
    A[raw CSV] --> B[cleaning and target]
    B --> C[label delay<br/>801 days]
    C --> D[features<br/>history, text, classes]
    D --> E[tuning on 2017-2018]
    E --> F[refit on 2011-2018]
    F --> G[test 2019-2022<br/>bootstrap CIs]
    D --> H[clustering and<br/>self-training]
```

## Results

Test years 2019-2022.

| Model | Val PR-AUC | Test PR-AUC | 95% CI | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.447 | **0.358** | 0.333-0.386 | 0.727 | 0.337 | 0.396 | 0.364 |
| Random Forest | 0.429 | 0.344 | 0.320-0.372 | 0.717 | 0.328 | 0.393 | 0.357 |
| MLP | 0.387 | 0.306 | 0.285-0.329 | 0.701 | 0.311 | 0.374 | 0.340 |
| Logistic Regression | 0.380 | 0.294 | 0.273-0.318 | 0.699 | 0.301 | 0.364 | 0.330 |
| Decision Tree | 0.330 | 0.273 | 0.252-0.298 | 0.660 | 0.281 | 0.337 | 0.306 |
| KNN | 0.296 | 0.254 | 0.233-0.277 | 0.647 | 0.238 | 0.398 | 0.298 |
| Majority baseline | 0.144 | 0.139 | | 0.500 | - | - | 0.000 |

Precision, recall and F1 use the threshold that maximizes F1 on validation (0.21 for LightGBM, flagging 16% of test applications). LightGBM and Random Forest are within each other's intervals; the gap to the other models is clear. LightGBM's probabilities are well calibrated on test: Brier score 0.107 (attorney CI 0.099-0.114), against 0.120 for predicting the base rate everywhere.

Checking only the highest-risk applications, LightGBM on test (95% CI by attorney):

| Share checked | Precision | Recall |
|---|---|---|
| top 10% | 0.406 (0.370-0.448) | 0.291 (0.277-0.305) |
| top 30% | 0.264 (0.245-0.290) | 0.569 (0.555-0.589) |

How the numbers changed between versions, and the effect of each change, is in [docs/results_history.md](docs/results_history.md).

## Findings

1. **The goods text is the strongest signal.** Removing it costs 0.07 validation PR-AUC. Next come figurative elements (fewer failures), a Hebrew owner name (more failures), the attorney's experience and the owner and attorney track records. Filings through small offices with 1-10 prior filings fail at 27% on test, against 16% with no attorney and 10% for the largest firms.
2. **A random split overstates performance.** The same model scores 0.490 with a random 80/20 split and 0.358 with the time split.
3. **Performance decays over time.** Test PR-AUC by year is 0.437, 0.355, 0.311 and 0.326 for 2019-2022. Retraining every year recovers 0.008-0.022, but most of the decline remains.
4. **The label delay matters little.** Validation PR-AUC stays between 0.441 and 0.452 for any delay from 0 to 2,000 days. Without the delay, the owner failure rate looks stronger on training rows (single-feature AUC 0.65) than on test rows (0.60), which is the leak it removes.
5. **Imbalance handling doesn't help.** Class weights and SMOTE give no gain over plain LightGBM with a tuned threshold.
6. **Clusters of goods differ in failure rate.** K-Means++ with 30 clusters (chosen by silhouette, agreeing with Ward at ARI 0.82) finds that service clusters fail most (telecom and IT services, 23%) and chemicals and pharmaceuticals least (9-10%). Software filed in classes 9, 35 and 42 together fails at 11.5%, half the rate of IT services filed in class 42 alone. The clusters are stable: across four other seeds the ARI with the chosen solution is 0.84-0.87, and each application's cluster failure rate correlates 0.93-0.95 between runs (0.91 for k = 20, 0.93 for k = 40). The ranking of clusters by failure rate also holds over time (Spearman 0.79 between 2000-2011 and 2012-2018). Within a single class, goods lists copied from the official class heading fail most. The within-class results are exploratory: the sub-groups are found and tested on the same data. The cluster label does not improve the classifier.
7. **Self-training doesn't help.** With 1%, 5% or 20% of the labels, adding pseudo-labels is worse than training on the labeled rows alone in five of six settings, and better by 0.003 in one.

## Limitations

- The data has no reason for failure, such as a conflicting earlier mark or an opposition, and those reasons drive most failures. Many failed applications look like ordinary ones in the filing data, which caps what any model on these features can do.
- The 801-day delay is estimated from registered applications only. Failed applications have no decision date, and `last_update` changes for unrelated reasons, so it can't replace one.
- Only decided applications are kept. In the last test years some applications are still pending, which may bias the test set toward faster decisions.

## Running

Python 3.11 or newer (tested on 3.13 and 3.14).

```bash
git clone https://github.com/NirAvrahamoff/trademark-registration-prediction.git
cd trademark-registration-prediction
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/run_pipeline.py    # cleaning, label delay, features, tuning, final models (about 15 min)
python scripts/run_notebooks.py   # runs notebooks 01-07, writes figures/ and outputs/ (about 8 min)
python scripts/robustness_checks.py   # owner / attorney intervals, top-K metrics, cluster stability (about 5 min)
pytest                            # 34 tests
```

Each step saves its output in `data/processed/` and `outputs/`. `USE_CACHE` in `src/tmpred/config.py` decides whether those saved results are reused. It is `True` by default, so the notebooks reload the saved results and run in minutes. Set it to `False` to recompute label lag, features, tuning and final models once in every notebook kernel or script run, so that a changed setting shows up in the results. To see the effect of one model parameter in about a minute, use the last cell of notebook 04, which retrains only that model. `--force` recomputes everything either way. Randomness is seeded, dependencies are pinned in `pyproject.toml`, and refitting the final run on the same machine reproduces every model's predictions. On a different platform (Linux x86 instead of macOS arm64) LightGBM, the decision tree and MLP give identical scores; Random Forest, logistic regression and KNN move by up to 0.004 validation and 0.001 test PR-AUC.

On an Apple-silicon Mac, if `import lightgbm` fails with `Library not loaded: @rpath/libomp.dylib`, install libomp (`brew install libomp`). If Homebrew runs under Rosetta, point LightGBM at the copy scikit-learn ships:

```bash
L=.venv/lib/python3.*/site-packages/lightgbm/lib/lib_lightgbm.dylib
install_name_tool -change @rpath/libomp.dylib @loader_path/../../sklearn/.dylibs/libomp.dylib $L && codesign --force -s - $L
```

## Layout

```
src/tmpred/          package: config, data, features, models, evaluation, clustering, plots, pipeline
scripts/             run_pipeline.py, run_notebooks.py
notebooks/           01 EDA, 02 cleaning and target, 03 features, 04 models, 05 evaluation,
                     06 clustering, 07 self-training
tests/               target, filters, leakage, reproducibility
data/raw/            original file
data/processed/      cached data, features, predictions (git-ignored)
figures/, outputs/   figures and result tables
docs/                results history
results_original/    frozen results of earlier versions
```

## Team

The problem and target definition and the final review were done together.

- **Nir Avrahamoff:** data cleaning, target and label delay, feature engineering and leakage checks, classification models, tuning and evaluation (notebooks 02-05), the `tmpred` package, tests and scripts.
- **Itamar Rot:** exploratory analysis (notebook 01), clustering and the within-class sub-groups (notebook 06), the self-training experiment (notebook 07), and the figures and write-up for these parts.
