import csv
import gzip

import pandas as pd
import pytest

from tmpred import config
from tmpred.data import COLUMNS, build_dataset, clean, estimate_label_lag, load_raw

HEADER = list(COLUMNS) + [""]   # the source file ends every line with a comma


def raw_row(**values):
    """A raw (Hebrew-column) row with empty strings except the given English-named fields."""
    eng_to_he = {v: k for k, v in COLUMNS.items()}
    row = {h: "" for h in HEADER}
    for eng, val in values.items():
        row[eng_to_he[eng]] = val
    return row


def test_load_raw_drops_malformed_rows(tmp_path):
    path = tmp_path / "raw.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerow(["x"] * len(HEADER))
        w.writerow(["too", "short"])
        w.writerow(["y"] * len(HEADER))
    df = load_raw(path, verbose=False)
    assert len(df) == 2
    assert df.attrs["n_raw_rows"] == 3


def test_target_definition():
    raw = pd.DataFrame([
        raw_row(row_id="1", status="רשום", filing_date="01/01/2010", registration_date="01/06/2011"),
        raw_row(row_id="2", status="רשום", filing_date="01/01/2010"),                                  # registered, no date
        raw_row(row_id="3", status="סגור", filing_date="01/01/2010", registration_date="01/06/2011"),  # lapsed
        raw_row(row_id="4", status="סגור", filing_date="01/01/2010"),                                  # failed
        raw_row(row_id="5", status="קובל", filing_date="01/01/2010"),                                  # pending
    ])
    df = clean(raw)
    assert df["failed"].tolist() == [0, 0, 0, 1, 1]
    assert df["is_decided"].tolist() == [True, True, True, True, False]


def test_build_dataset_filters():
    raw = pd.DataFrame([
        raw_row(row_id="1", status="סגור", filing_date="01/01/2010", nice_classes="9"),
        raw_row(row_id="2", status="קובל", filing_date="01/01/2010", nice_classes="9"),   # pending
        raw_row(row_id="3", status="סגור", filing_date="01/01/1995", nice_classes="9"),   # too old
        raw_row(row_id="4", status="סגור", filing_date="01/01/2024", nice_classes="9"),   # too recent
        raw_row(row_id="5", status="סגור", filing_date="01/01/2010"),                     # no Nice class
    ])
    data, log = build_dataset(clean(raw), return_log=True)
    assert data["row_id"].tolist() == ["1"]
    assert log["rows"].is_monotonic_decreasing


def test_estimate_label_lag_is_quantile_of_registration_time():
    days = list(range(100, 1100, 10))   # 100 registered applications
    data = pd.DataFrame({
        "failed": 0,
        "filing_year": 2005,
        "filing_date": pd.Timestamp("2005-01-01"),
        "registration_date": [pd.Timestamp("2005-01-01") + pd.Timedelta(days=d) for d in days],
    })
    assert estimate_label_lag(data, 2000, 2016, quantile=0.9) == round(pd.Series(days).quantile(0.9))
    # failed applications and years outside the window are ignored
    extra = data.assign(failed=1, registration_date=pd.NaT)
    late = data.assign(filing_year=2018, registration_date=data["filing_date"] + pd.Timedelta(days=5000))
    assert estimate_label_lag(pd.concat([data, extra, late]), 2000, 2016, 0.9) == estimate_label_lag(data, 2000, 2016, 0.9)


@pytest.mark.slow
def test_real_file_counts():
    if not config.RAW_PATH.exists():
        pytest.skip("raw data not available")
    df = clean(load_raw(verbose=False))
    data = build_dataset(df)
    assert len(df) == 364_115
    assert len(data) == 227_463
    assert data["filing_year"].between(config.FIRST_YEAR, config.LAST_YEAR).all()
    assert data["row_id"].is_unique
