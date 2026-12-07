"""Load the raw data.gov.il file, clean it and build the classification target.

Target definition
-----------------
An application "failed" if it was decided and never got a registration date
(the 2 "registered" rows without a date count as registered).
The status column alone is not a valid label: most applications with status
"closed" were registered and later lapsed (they have a registration date).
Note that "failed" mixes refusals with applications the applicant abandoned or
withdrew; the file does not tell them apart.

Only decided applications are kept (status registered, closed or non-payment).
Applications still in examination have no outcome yet and are removed.
"""
import csv
import gzip
import io

import pandas as pd

from .config import FIRST_YEAR, FIT_LAST_YEAR, LABEL_LAG_QUANTILE, LAST_YEAR, RAW_PATH

N_COLUMNS = 31

# Hebrew column names in the source file -> short English names
COLUMNS = {
    "מספור רץ": "row_id",
    "מספר הסימן": "mark_number",
    "דמות": "is_figurative",
    "קישור לנסח": "link",
    "מצב": "status",
    "לאומי/בינלאומי": "route",
    "מספר הסימן הבינלאומי": "intl_number",
    "תיאור סימן עברית": "mark_text_he",
    "תיאור סימן אנגלית": "mark_text_en",
    "תאריך בקשה": "filing_date",
    "תאריך רישום": "registration_date",
    "סוג רישום": "registration_type",
    "סוגי ניצה לבקשה": "nice_classes",
    "סוגי וינה לבקשה": "vienna_codes",
    "רשימת סחורות בעברית": "goods_he",
    "רשימת סחורות באנגלית": "goods_en",
    "דין קדימה": "priority_claim",
    "תאריך תום תוקף": "expiry_date",
    "שם מיופה כח": "attorney_he",
    "שם מיופה כח אנגלית": "attorney_en",
    "שם בעל הסימן בעברית": "owner_he",
    "שם בעל הסימן באנגלית": "owner_en",
    "שם בעל הרשות בעברית": "licensee_he",
    "שם בעל הרשות באנגלית": "licensee_en",
    "שם מייצג לעניין אכיפת מכס": "customs_rep",
    "מען למכס תאריך התחלה": "customs_start_date",
    "כתובת אימייל מייצג מכס": "customs_email",
    "טלפון מייצג מכס": "customs_phone",
    "רישום חיצוני": "external_registration",
    "תאריך עדכון אחרון": "last_update",
}

STATUS_EN = {
    "רשום": "registered",
    "סגור": "closed",
    "אי תשלום": "non_payment",
    "בחינה ראשונה": "first_exam",
    "בחינה שנייה": "second_exam",
    "ממתין לבחינה": "awaiting_exam",
    "קובל": "opposed",
    "במיון": "sorting",
    "ממתין לקבלת החלטה בתיק אחר": "awaiting_other_case",
}
DECIDED = {"registered", "closed", "non_payment"}

# Filled only after the decision: never used as features.
LEAKAGE_COLUMNS = ["status", "registration_date", "expiry_date", "last_update"]
DATE_COLUMNS = ["filing_date", "registration_date", "expiry_date", "last_update", "customs_start_date"]


def load_raw(path=RAW_PATH, verbose=True):
    """Return the raw data as a DataFrame of strings.

    The source file contains a few invalid UTF-8 bytes and some malformed rows
    (wrong number of fields). Invalid bytes are replaced, and rows that do not
    have exactly 31 fields are dropped.
    """
    with gzip.open(path, "rb") as f:
        text = f.read().decode("utf-8", errors="replace").lstrip("﻿")
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    good = [r for r in body if len(r) == N_COLUMNS]
    if verbose:
        print(f"Loaded {len(good):,} rows, dropped {len(body) - len(good)} malformed rows")
    df = pd.DataFrame(good, columns=header)
    df.attrs["n_raw_rows"] = len(body)
    return df


def count_nice_classes(series):
    """Number of valid (numeric) Nice classes in each '9; 35; 42' string."""
    return series.fillna("").str.split(";").apply(
        lambda parts: len({p.strip() for p in parts if p.strip().isdigit()}))


def clean(df_raw):
    """Rename columns to English, strip whitespace, parse dates, translate status, build the target."""
    # every line ends with a comma, which creates an empty 31st column
    df = df_raw.rename(columns=COLUMNS).drop(columns=[""], errors="ignore").copy()
    for col in df.columns:
        df[col] = df[col].str.strip().replace("", pd.NA)
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y", errors="coerce")
    df["status"] = df["status"].map(STATUS_EN)
    df["filing_year"] = df["filing_date"].dt.year
    df["is_decided"] = df["status"].isin(DECIDED)
    # a few "registered" rows have no registration date; they are registered, not failures
    df["failed"] = (df["registration_date"].isna() & (df["status"] != "registered")).astype(int)
    df.attrs.update(df_raw.attrs)
    return df


def build_dataset(df_clean, first_year=FIRST_YEAR, last_year=LAST_YEAR, return_log=False):
    """Keep decided applications filed in [first_year, last_year] that list at least one Nice class.

    The 26 applications without a valid Nice class all failed. That looks like a record artifact
    (classes removed after the application was closed), not information available at filing,
    so they are dropped rather than letting the model learn "no class -> fails".
    """
    log = []
    if "n_raw_rows" in df_clean.attrs:
        log.append(("raw file", df_clean.attrs["n_raw_rows"]))
    log.append(("well-formed rows", len(df_clean)))
    d = df_clean[df_clean["is_decided"]]
    log.append(("decided (not pending)", len(d)))
    d = d[d["filing_year"].between(first_year, last_year)]
    log.append((f"filed {first_year}-{last_year}", len(d)))
    d = d[count_nice_classes(d["nice_classes"]) > 0]
    log.append(("has a Nice class", len(d)))
    d = d.reset_index(drop=True)
    if return_log:
        return d, pd.DataFrame(log, columns=["step", "rows"])
    return d


def load_dataset():
    """Raw file -> (full cleaned file, filtered modeling dataset)."""
    df = clean(load_raw())
    return df, build_dataset(df)


def time_to_registration(data, first_year, last_year):
    """Days from filing to registration for registered applications filed in [first_year, last_year]."""
    r = data[(data["failed"] == 0) & data["registration_date"].notna()
             & data["filing_year"].between(first_year, last_year)]
    days = (r["registration_date"] - r["filing_date"]).dt.days
    return days[days >= 0]


def estimate_label_lag(data, first_year=FIRST_YEAR, last_year=None, quantile=LABEL_LAG_QUANTILE):
    """Label delay in days, estimated from the data.

    An outcome is only known some time after filing. For registered marks the decision date is the
    registration date, so the delay is the `quantile` of filing -> registration time: after that many
    days, that share of outcomes is known. Only fitting-period applications are used (filed up to
    `last_year`, by default the last year before validation), which are old enough to be fully observed.
    Refused / abandoned applications have no decision date in the file, so they can't be measured.
    """
    last_year = FIT_LAST_YEAR if last_year is None else last_year
    days = time_to_registration(data, first_year, last_year)
    return int(round(days.quantile(quantile)))
