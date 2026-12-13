from pathlib import Path

import pandas as pd
import pytest

from models.keyword_matching import match_job_requirements

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "ml_ready_dataset.csv", encoding="utf-8-sig")


def test_dataset_has_required_columns(df):
    assert {"resume_id", "job_id", "anonymized_text", "match_label"} <= set(df.columns)


def test_keyword_matching_on_every_resume(df):
    for _, resume in df.iterrows():
        result = match_job_requirements(resume["anonymized_text"], resume["job_id"])
        required = result["required"]
        assert 0.0 <= required["keyword_match_ratio"] <= 1.0
        assert "matched_keywords" in required
        assert "missing_keywords" in required