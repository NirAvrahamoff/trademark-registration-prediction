"""Project-wide settings: paths, years, seeds.

Every notebook and script reads its constants from here, so a change (for example the
label lag) is made in one place.
"""
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "trademarks.csv.gz"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"
MODELS_DIR = OUTPUTS / "models"          # fitted models (git-ignored, large)

RANDOM_STATE = 42

# --- caching ---------------------------------------------------------------
# True: every pipeline step reloads its saved result from data/processed/ and outputs/ if it exists.
# False: label lag, features, tuning and final models are recomputed the first time they are needed
# in each Python process (each notebook kernel or script run), so a changed setting really changes
# the results. Later calls in the same process reuse what was just computed. A full run takes
# 15-40 minutes. To try one model parameter quickly, use the last cell of notebook 04 instead.
# The cleaned file is always reused: it depends only on the raw file, not on any setting here.
USE_CACHE = True
N_JOBS = -1

# --- dataset -------------------------------------------------------------
FIRST_YEAR, LAST_YEAR = 2000, 2022       # filing years kept

# --- time split ----------------------------------------------------------
TRAIN_LAST_YEAR = 2018                   # labels up to 2018 are "training", test 2019-2022
VAL_YEARS = (2017, 2018)                 # validation inside the training period
FIT_LAST_YEAR = VAL_YEARS[0] - 1         # models used for validation are fit on <= 2016
# First filing year used to *fit* models (history features still use labels from all years).
# Chosen on validation (notebook 04): Israel joined the Madrid Protocol in 2010, after which about half of
# all applications come through the international route; training on 2011+ scores clearly better on
# 2017-2018 than training on 2000+, for every start year in 2008-2012.
TRAIN_FIRST_YEAR = 2011

# --- history features ----------------------------------------------------
SMOOTHING = 20                           # weight of the global rate in smoothed failure rates
# An application's outcome is only known some time after it is filed. The owner / attorney
# failure rates therefore only use labels of applications filed at least `lag_days` earlier.
# lag_days is estimated from the data (tmpred.data.estimate_label_lag): the quantile below of
# the filing -> registration time in the fitting years. A lag of 0 reproduces the original
# features (all earlier labels, including ones not decided yet). Results are reported for both.
LABEL_LAG_QUANTILE = 0.90
LAG_SETTINGS = ("lag0", "lagq")          # names used for the two feature versions
# (lag setting, first training year) combinations that are fitted; the first one is the main result,
# the others show what each change contributes.
RUNS = (("lagq", TRAIN_FIRST_YEAR), ("lag0", TRAIN_FIRST_YEAR), ("lagq", FIRST_YEAR), ("lag0", FIRST_YEAR))


def set_seeds(seed=RANDOM_STATE):
    """Fix Python, NumPy and hash seeds so notebook runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
