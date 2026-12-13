from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from models.feature_engineering import create_features

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "keyword_matching_results.csv", encoding="utf-8-sig")


def test_create_features_shape_and_columns(df):
    X, y = create_features(df)
    assert len(X) == len(y) == len(df)
    for col in ["keyword_match_ratio", "matched_keyword_count", "missing_keyword_count",
                "optional_match_ratio", "optional_applicable",
                "job_JD001", "job_JD002", "job_JD003"]:
        assert col in X.columns


def test_no_missing_values(df):
    X, _ = create_features(df)
    assert X.isnull().sum().sum() == 0


def test_train_test_split(df):
    X, y = create_features(df)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    assert len(X_train) + len(X_test) == len(X)