from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "data" / "combined_features.csv", encoding="utf-8-sig")


def test_columns_present(df):
    assert {"resume_id", "match_label"} <= set(df.columns)


def test_no_missing_values(df):
    X = df.drop(columns=["resume_id", "match_label"])
    assert X.isnull().sum().sum() == 0


def test_stratified_split(df):
    X = df.drop(columns=["resume_id", "match_label"])
    y = df["match_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    assert len(X_train) + len(X_test) == len(X)
    assert set(y_train) == set(y_test) == set(y)