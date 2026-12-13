"""Unit tests for SmartHire (offline, no model download). Run: pytest"""
from pathlib import Path

import pandas as pd
import pytest

from models.feature_engineering import (
    count_keywords, create_features, extract_experience_years)
from models.keyword_matching import match_job_requirements, match_keywords
from models.model_evaluation import keyword_baseline, semantic_baseline
from preprocessing.pdf_extractor import extract_text_from_pdf
from src.skills import extract_skills, match_skills
from utils.prediction_service import (
    label_from_score, predict_custom_single_resume)

ROOT = Path(__file__).resolve().parent.parent


# ---------- feature engineering ----------
def test_experience_years_from_years_and_months():
    assert extract_experience_years("4 years of Python") == 4.0
    assert extract_experience_years("worked 18 months") == 1.5
    assert extract_experience_years("final year student") == 0.0


def test_count_keywords_handles_empty_and_lists():
    assert count_keywords(None) == 0
    assert count_keywords("") == 0
    assert count_keywords("SQL, Excel, Power BI") == 3


def test_create_features_always_has_three_job_columns():
    df = pd.DataFrame([{
        "keyword_match_ratio": 0.5, "matched_keywords": "SQL",
        "missing_keywords": "Excel, ERP", "optional_match_ratio": None,
        "job_id": "JD002"}])
    X, y = create_features(df)
    assert {"job_JD001", "job_JD002", "job_JD003"} <= set(X.columns)
    assert X.loc[0, "job_JD002"] == 1 and X.loc[0, "optional_applicable"] == 0
    assert X.loc[0, "missing_keyword_count"] == 2
    assert y is None


# ---------- keyword matching ----------
def test_match_keywords_whole_word_only():
    reqs = {"SQL": ["sql"], "Java": ["java"]}
    out = match_keywords("Experienced with SQL and JavaScript", reqs)
    assert out["matched_keywords"] == ["SQL"]       # "JavaScript" is not Java
    assert out["missing_keywords"] == ["Java"]
    assert out["keyword_match_ratio"] == 0.5


def test_match_keywords_non_text_input_is_safe():
    out = match_keywords(None, {"SQL": ["sql"]})
    assert out["keyword_match_percentage"] == 0


def test_match_job_requirements_unknown_job_raises():
    with pytest.raises(ValueError):
        match_job_requirements("text", "JD999")


# ---------- skills ----------
def test_extract_skills_and_match_skills():
    assert "Python" in extract_skills("We need Python and SQL")
    assert extract_skills("") == []
    r = match_skills("Python, SQL, Docker", "I know Python and SQL")
    assert "Python" in r["matched_skills"] and "Docker" in r["missing_skills"]


# ---------- labels and baselines ----------
@pytest.mark.parametrize("score,label", [
    (90, "Strong"), (75, "Strong"), (74.9, "Moderate"),
    (40, "Moderate"), (39.9, "Low"), (0, "Low")])
def test_label_from_score_thresholds(score, label):
    assert label_from_score(score) == label


def test_keyword_baseline_cutoffs():
    X = pd.DataFrame({"keyword_match_ratio": [0.9, 0.5, 0.1]})
    assert keyword_baseline(X).tolist() == ["Strong", "Moderate", "Low"]


def test_semantic_baseline_uses_training_means_only():
    Xtr = pd.DataFrame({"semantic_similarity": [0.9, 0.5, 0.1]})
    ytr = pd.Series(["Strong", "Moderate", "Low"])
    Xte = pd.DataFrame({"semantic_similarity": [0.95, 0.5, 0.05]})
    assert semantic_baseline(Xtr, ytr, Xte).tolist() == ["Strong", "Moderate", "Low"]


# ---------- PDF reading ----------
def test_pdf_text_is_extracted_from_sample_resume():
    pdf = next((ROOT / "data" / "test_dataset").rglob("Resume_01_*.pdf"))
    assert len(extract_text_from_pdf(str(pdf)).split()) > 30


# ---------- end-to-end rule-based scoring (similarity stubbed) ----------
JD = """Required skills:
- Python
- SQL
- Docker
2+ years of experience"""
GOOD = "Python developer, 4 years experience. Built SQL pipelines and Docker images."
POOR = "Retail cashier with customer service and cash handling experience."


def test_custom_scoring_ranks_relevant_resume_higher():
    good = predict_custom_single_resume(GOOD, JD)
    poor = predict_custom_single_resume(POOR, JD)
    assert good["custom_score"] > poor["custom_score"]
    assert good["predicted_label"] in {"Strong", "Moderate"}
    assert poor["predicted_label"] == "Low"
    assert "Python" in good["matched_technical_skills"]


def test_custom_scoring_rejects_empty_input():
    with pytest.raises(ValueError):
        predict_custom_single_resume("", JD)
    with pytest.raises(ValueError):
        predict_custom_single_resume(GOOD, "  ")
