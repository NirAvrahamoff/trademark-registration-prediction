import numpy as np
import pandas as pd
import pytest


def make_applications(n=400, seed=0, first_year=2010, last_year=2020):
    """Small synthetic dataset with the cleaned-file columns build_features needs."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{first_year}-01-01")
    span = (pd.Timestamp(f"{last_year}-12-31") - start).days
    dates = start + pd.to_timedelta(np.sort(rng.integers(0, span, n)), unit="D")
    owners = rng.choice([f"Owner {i} Ltd" for i in range(15)], n)
    attorneys = rng.choice(["Cohn & Co", "Colb Partners", "Luzzatto", None], n)
    df = pd.DataFrame({
        "row_id": [str(i) for i in range(n)],
        "filing_date": dates,
        "filing_year": dates.year,
        "route": rng.choice(["לאומי", "בינלאומי"], n),
        "registration_type": "סימן מסחר/שירות",
        "is_figurative": rng.choice(["כן", "לא"], n),
        "priority_claim": rng.choice(["כן", "לא"], n),
        "external_registration": "לא",
        "nice_classes": rng.choice(["9", "9; 42", "25", "35; 41", "5"], n),
        "vienna_codes": rng.choice([None, "26.4", "1.1; 27.5"], n),
        "mark_text_en": rng.choice(["ACME", "SUPER 2000", None], n),
        "mark_text_he": rng.choice([None, "אקמה"], n),
        "goods_en": rng.choice(["computer software", "clothing, footwear", "business services"], n),
        "goods_he": None,
        "owner_en": owners,
        "owner_he": None,
        "attorney_en": attorneys,
        "attorney_he": None,
        "failed": rng.binomial(1, 0.2, n),
    })
    df["goods_he"] = df["goods_he"].astype("object")
    df["owner_he"] = df["owner_he"].astype("object")
    df["attorney_he"] = df["attorney_he"].astype("object")
    return df


@pytest.fixture
def applications():
    return make_applications()
