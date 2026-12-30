"""Feature engineering for the trademark failure model.

All features use only information available when the application is filed:

* prior-filing counts look only at applications filed strictly earlier;
* the owner / attorney failure rates use labels of *training* applications only,
  and only those filed at least ``lag_days`` before the current application
  (an outcome is not known on the day an application is filed; see
  ``tmpred.data.estimate_label_lag``).
"""
import re

import numpy as np
import pandas as pd

from .config import SMOOTHING, TRAIN_LAST_YEAR

COMPANY_PATTERN = re.compile(
    r"\b(?:ltd|limited|inc|corp|corporation|co\.|company|gmbh|ag|s\.a\.|s\.p\.a|llc|plc|b\.v\.|kg|sas|sarl)\b|בע\"?מ|בעמ",
    re.IGNORECASE,
)

ROUTE_EN = {"לאומי": "national", "בינלאומי": "international", "בסיס לבינלאומי": "base_for_international"}
REG_TYPE_EN = {"סימן מסחר/שירות": "trade_service", "קיבוצי": "collective", "מאשר": "certification",
               "מאשר/קיבוצי - (זמני)": "cert_collective_temp"}

CATEGORICAL = ["route", "registration_type", "mark_script"]
TEXT = "goods_text"
# kept in the table for splitting / analysis, never given to a model
ID_COLUMNS = ["row_id", "filing_date", "filing_year", "is_train", "failed", "attorney_name", "has_label_history"]
# built but not used by the models.
# external_registration: undocumented; pending applications almost never have it (0.2%) while
# decided ones do (2-3%), so it may be filled later in the process.
EXCLUDED = ["external_registration"]
HISTORY = ["owner_fail_rate", "attorney_fail_rate", "owner_prior_filings", "attorney_prior_filings"]
NICE_COLS = [f"nice_{k}" for k in range(1, 46)]
VIENNA_COLS = [f"vienna_{k}" for k in range(1, 30)]


def name_key(primary, fallback):
    """Normalized name used to match the same owner / attorney across rows."""
    name = primary.fillna(fallback)
    return name.str.lower().str.replace(r"[^\w֐-׿]+", " ", regex=True).str.strip()


def script(text):
    """Which alphabet(s) a mark text uses: hebrew / latin / both / other / none."""
    if pd.isna(text):
        return "none"
    has_he = any("֐" <= ch <= "׿" for ch in text)
    has_latin = any(ch.isascii() and ch.isalpha() for ch in text)
    if has_he and has_latin:
        return "both"
    if has_he:
        return "hebrew"
    if has_latin:
        return "latin"
    return "other"


def parse_codes(series, top_level=False):
    """'9; 35; 42' -> [9, 35, 42]. For Vienna codes '26.4' -> 26 when top_level."""
    out = []
    for value in series.fillna(""):
        codes = set()
        for part in value.split(";"):
            part = part.strip()
            if not part:
                continue
            head = part.split(".")[0] if top_level else part
            if head.isdigit():
                codes.add(int(head))
        out.append(sorted(codes))
    return out


def _one_hot_codes(codes, values, prefix):
    mat = np.zeros((len(codes), len(values)), dtype=np.int8)
    pos = {v: i for i, v in enumerate(values)}
    for r, cs in enumerate(codes):
        for c in cs:
            if c in pos:
                mat[r, pos[c]] = 1
    return pd.DataFrame(mat, columns=[f"{prefix}_{v}" for v in values])


def prior_count(df_all, key_col, target_ids):
    """Number of applications with the same key filed strictly earlier.

    Counted over all applications in the file (any year, any status): an earlier filing is
    public when the current application is filed. `df_all` must be indexed by row_id.
    """
    keys = df_all[key_col]
    valid = keys.notna() & (keys != "")
    ranks = df_all.loc[valid].groupby(key_col)["filing_date"].rank(method="min") - 1
    counts = pd.Series(0.0, index=df_all.index)
    counts.loc[ranks.index] = ranks
    return counts.loc[target_ids].to_numpy()


def history_failure_rate(data, key_col, is_train, lag_days=0, smoothing=SMOOTHING):
    """Smoothed past failure rate of the owner / attorney, for every row of `data`.

    One rule for all rows: the rate of row i uses only the labels of *training* rows filed strictly
    before ``cutoff_i = filing_date_i - lag_days``. Test labels are never read.

        prior_i = failure rate of all training rows filed before cutoff_i
        rate_i  = (earlier failures of the key + smoothing * prior_i) / (earlier applications of the key + smoothing)

    The smoothing prior is computed per row from the same earlier labels, so no label filed after the
    cutoff, not even through the global rate, can change row i. Rows without a key, or without any
    earlier labeled application of their key, get prior_i. Rows with no training label at all before
    the cutoff (the first ~lag_days of the data) have no prior: their rate is NaN (see
    ``has_label_history``); they are not used to fit models.
    """
    is_train = np.asarray(is_train, dtype=bool)
    cutoff = (data["filing_date"] - pd.Timedelta(days=int(lag_days))).to_numpy()

    # per-row prior: failure rate of training labels filed strictly before the cutoff
    train = data.loc[is_train, ["filing_date", "failed"]].sort_values("filing_date", kind="stable")
    train_dates = train["filing_date"].to_numpy()
    cum_fail = np.concatenate([[0], np.cumsum(train["failed"].to_numpy())])
    n_before = np.searchsorted(train_dates, cutoff, side="left")
    prior = np.where(n_before > 0, cum_fail[n_before] / np.maximum(n_before, 1), np.nan)
    prior = pd.Series(prior, index=data.index, dtype=float)
    rate = prior.copy()

    has_key = (data[key_col].notna() & data[key_col].ne("")).to_numpy()
    src = data.loc[is_train & has_key, [key_col, "filing_date", "failed"]]
    daily = (src.groupby([key_col, "filing_date"])["failed"].agg(["sum", "count"])
             .reset_index().sort_values([key_col, "filing_date"]))
    grp = daily.groupby(key_col)
    daily["cum_fail"] = grp["sum"].cumsum()
    daily["cum_n"] = grp["count"].cumsum()
    daily = daily.rename(columns={"filing_date": "label_date"}).sort_values("label_date")

    queries = data.loc[has_key, [key_col, "filing_date"]].copy()
    queries["cutoff"] = queries["filing_date"] - pd.Timedelta(days=int(lag_days))
    queries = queries.reset_index().sort_values("cutoff")
    merged = pd.merge_asof(queries, daily[[key_col, "label_date", "cum_fail", "cum_n"]],
                           left_on="cutoff", right_on="label_date", by=key_col,
                           direction="backward", allow_exact_matches=False).set_index("index")
    n = merged["cum_n"].fillna(0)
    fails = merged["cum_fail"].fillna(0)
    p = prior.loc[merged.index]
    rate.loc[merged.index] = (fails + smoothing * p) / (n + smoothing)
    return rate.to_numpy()


def has_label_history(data, is_train, lag_days=0):
    """True for rows with at least one training label filed strictly before filing_date - lag_days,
    i.e. rows whose failure-rate features are defined."""
    train_dates = np.sort(data.loc[np.asarray(is_train, dtype=bool), "filing_date"].to_numpy())
    cutoff = (data["filing_date"] - pd.Timedelta(days=int(lag_days))).to_numpy()
    return np.searchsorted(train_dates, cutoff, side="left") > 0


def build_features(df_all, data, lag_days, train_last_year=TRAIN_LAST_YEAR, train_mask=None):
    """Return the feature table for `data` (the filtered dataset).

    df_all: the full cleaned file (used for prior-filing counts).
    data:   the decided applications with the `failed` target.
    lag_days: label delay for the failure-rate features (0 = original behaviour).
    train_last_year: last filing year treated as training data; the failure-rate features use
        labels of training rows only. A version with 2016 is built for the validation step,
        so that 2017-2018 are treated exactly like the test years.
    train_mask: optional boolean array that overrides the year rule (random-split experiment,
        self-training with hidden labels).
    """
    df_all = df_all.copy()
    df_all["owner_key"] = name_key(df_all["owner_en"], df_all["owner_he"])
    df_all["attorney_key"] = name_key(df_all["attorney_en"], df_all["attorney_he"])

    data = data.merge(df_all[["row_id", "owner_key", "attorney_key"]], on="row_id", how="left")

    f = pd.DataFrame(index=data.index)
    f["row_id"] = data["row_id"]
    f["filing_date"] = data["filing_date"]
    f["filing_year"] = data["filing_year"]
    f["filing_month"] = data["filing_date"].dt.month
    f["is_train"] = ((data["filing_year"] <= train_last_year).to_numpy() if train_mask is None
                     else np.asarray(train_mask, dtype=bool))

    # filing details
    f["route"] = data["route"].map(ROUTE_EN)
    f["registration_type"] = data["registration_type"].map(REG_TYPE_EN).fillna("other")
    f["is_figurative"] = (data["is_figurative"] == "כן").astype(int)
    f["priority_claim"] = (data["priority_claim"] == "כן").astype(int)
    f["external_registration"] = (data["external_registration"].fillna("לא") != "לא").astype(int)

    # Nice classes
    nice = parse_codes(data["nice_classes"])
    f["n_classes"] = [len(c) for c in nice]
    # Vienna codes (figurative elements), top-level categories
    vienna = parse_codes(data["vienna_codes"], top_level=True)
    f["n_vienna"] = data["vienna_codes"].fillna("").str.count(";") + data["vienna_codes"].notna().astype(int)
    f["has_vienna"] = data["vienna_codes"].notna().astype(int)
    f = pd.concat([f, _one_hot_codes(nice, range(1, 46), "nice").set_index(f.index),
                   _one_hot_codes(vienna, range(1, 30), "vienna").set_index(f.index)], axis=1)

    # mark text
    mark = (data["mark_text_en"].fillna("") + " " + data["mark_text_he"].fillna("")).str.strip().replace("", pd.NA)
    f["mark_script"] = mark.apply(script)
    f["mark_len"] = mark.str.len().fillna(0)
    f["mark_words"] = mark.str.split().str.len().fillna(0)
    f["mark_has_digit"] = mark.str.contains(r"\d", regex=True).fillna(False).astype(int)

    # goods
    f["goods_en_len"] = data["goods_en"].fillna("").str.len()
    f["goods_he_len"] = data["goods_he"].fillna("").str.len()
    f["has_goods_he"] = data["goods_he"].notna().astype(int)
    f[TEXT] = data["goods_en"].fillna("").str.replace("~", ",", regex=False)

    # owner and attorney
    owner_name = data["owner_en"].fillna(data["owner_he"]).fillna("")
    f["owner_is_company"] = owner_name.str.contains(COMPANY_PATTERN).astype(int)
    f["owner_has_he_name"] = data["owner_he"].notna().astype(int)
    f["has_attorney"] = (data["attorney_key"].fillna("") != "").astype(int)

    by_id = df_all.set_index("row_id", drop=False)
    f["owner_prior_filings"] = np.log1p(prior_count(by_id, "owner_key", data["row_id"]))
    f["attorney_prior_filings"] = np.log1p(prior_count(by_id, "attorney_key", data["row_id"]))
    f["owner_fail_rate"] = history_failure_rate(data, "owner_key", f["is_train"], lag_days)
    f["attorney_fail_rate"] = history_failure_rate(data, "attorney_key", f["is_train"], lag_days)
    # False only in the first ~lag_days of the data (with lag 801: filed before mid-March 2002)
    f["has_label_history"] = has_label_history(data, f["is_train"], lag_days)

    f["attorney_name"] = data["attorney_key"].fillna("").replace("", "none")
    f["failed"] = data["failed"].to_numpy()
    return f


def feature_groups(columns):
    """Split feature columns into numeric / categorical / text for the pipeline."""
    skip = set(CATEGORICAL + [TEXT] + ID_COLUMNS + EXCLUDED)
    numeric = [c for c in columns if c not in skip]
    return numeric, list(CATEGORICAL), TEXT


def model_columns(columns):
    """All input columns a pipeline needs (numeric + categorical + text + attorney name)."""
    numeric, categorical, text = feature_groups(columns)
    return numeric + categorical + [text, "attorney_name"]
