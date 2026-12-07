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
N_JOBS = -1

# --- dataset -------------------------------------------------------------
FIRST_YEAR, LAST_YEAR = 2000, 2022       # filing years kept

# --- time split ----------------------------------------------------------
TRAIN_LAST_YEAR = 2018                   # train 2000-2018, test 2019-2022
VAL_YEARS = (2017, 2018)                 # validation inside the training period
FIT_LAST_YEAR = VAL_YEARS[0] - 1         # models used for validation are fit on 2000-2016

# --- history features ----------------------------------------------------
SMOOTHING = 20                           # weight of the global rate in smoothed failure rates
# An application's outcome is only known some time after it is filed. The owner / attorney
# failure rates therefore only use labels of applications filed at least `lag_days` earlier.
# lag_days is estimated from the data (tmpred.data.estimate_label_lag): the quantile below of
# the filing -> registration time in the fitting years. A lag of 0 reproduces the original
# features (all earlier labels, including ones not decided yet). Results are reported for both.
LABEL_LAG_QUANTILE = 0.90
LAG_SETTINGS = ("lag0", "lagq")          # names used for the two feature versions


def set_seeds(seed=RANDOM_STATE):
    """Fix Python, NumPy and hash seeds so notebook runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
