# Results history

How the results moved between versions of the project. The README only shows the current numbers.

## Versions

| Version | Model chosen | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 |
|---|---|---|---|---|---|
| original `main` | Random Forest | 0.419 | 0.348 | 0.728 | 0.366 |
| original `nir` | LightGBM | 0.439 | 0.353 | 0.728 | 0.368 |
| `tmpred`, lag 0, train 2000+ (original setup) | LightGBM | 0.440 | 0.355 | 0.729 | 0.360 |
| `tmpred`, lag 801 d, train 2000+ | LightGBM | 0.435 | 0.354 | 0.725 | 0.365 |
| `tmpred`, lag 0, train 2011+ | LightGBM | 0.452 | 0.361 | 0.730 | 0.356 |
| `tmpred`, lag 801 d, train 2011+ (current) | LightGBM | 0.447 | 0.358 | 0.727 | 0.364 |

Frozen copies of the original results are in `results_original/`.

## Effect of each change

LightGBM test PR-AUC, paired bootstrap with 500 resamples, by row and by attorney cluster.

| Change | Δ | 95% CI, row | 95% CI, cluster |
|---|---|---|---|
| label delay 801 d vs 0 (train 2011+) | -0.0027 | -0.007 to +0.001 | -0.008 to +0.002 |
| label delay 801 d vs 0 (train 2000+) | -0.0011 | -0.005 to +0.003 | -0.007 to +0.004 |
| training window 2011+ vs 2000+ (lag 801 d) | +0.0045 | -0.001 to +0.010 | -0.002 to +0.011 |
| all changes vs original setup | +0.0034 | -0.002 to +0.010 | -0.004 to +0.010 |

None of the changes is significant on its own. The 2011+ window is positive in more than 90% of resamples, but both intervals include 0.

Notes:

- The label delay is kept because the features are otherwise built from outcomes that were not known on the filing date. It does not improve accuracy.
- Test F1 of the current model (0.364) is below the original 0.368. The threshold chosen on validation (0.21) is slightly above the test optimum (about 0.16).
- Per model, against the original `nir` test PR-AUC: decision tree 0.289 → 0.273, KNN 0.256 → 0.254, Random Forest unchanged at 0.344, LightGBM 0.353 → 0.358, logistic regression 0.281 → 0.294, MLP 0.290 → 0.306.
- The original validation scores came from random-fold CV and are not comparable with the time-based validation used now.

## Review fixes (PR #5)

An external review found that the smoothing prior of the history features was the failure rate of all training labels, so early applications could depend on later outcomes through that single number. The prior is now computed per row from earlier labels only, and a test checks that changing later labels leaves earlier features unchanged. The effect on test PR-AUC was small (0.363 → 0.358, including retuning). Bootstrap intervals were also switched to attorney clusters, which roughly doubles their width.
