
import pandas as pd
import re

def extract_experience_years(text):
    """Read years of experience from resume text (e.g. '4 years', '18 months').
    Returns 0 when none is stated (e.g. an internship)."""
    years = re.findall(r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b', text, re.I)
    if years:
        return max(float(y) for y in years)
    months = re.findall(r'(\d+)\s*months?', text, re.I)
    if months:
        return max(int(m) for m in months) / 12
    return 0.0

def count_keywords(keyword_string):
    """
    Count how many requirements are present.
    """

    if pd.isna(keyword_string) or str(keyword_string).strip() == "":
        return 0

    return len(keyword_string.split(","))


def create_features(df):
    """
    Convert keyword matching results into numerical features.
    Works for both training and new candidate predictions.
    """

    features = pd.DataFrame(index=df.index)

    # Feature 1: Required keyword match ratio
    features["keyword_match_ratio"] = df["keyword_match_ratio"]

    # Feature 2: Number of matched requirements
    features["matched_keyword_count"] = df["matched_keywords"].apply(
        count_keywords
    )

    # Feature 3: Number of missing requirements
    features["missing_keyword_count"] = df["missing_keywords"].apply(
        count_keywords
    )

    # Feature 4: Optional keyword match ratio
    features["optional_match_ratio"] = df["optional_match_ratio"].fillna(0)

    # Feature 5: Whether optional requirements apply
    features["optional_applicable"] = (
        df["optional_match_ratio"].notna().astype(int)
    )

    # Feature 6: Job category
    job_features = pd.get_dummies(
        df["job_id"],
        prefix="job",
        dtype=int
    )

    # Always create all three job columns
    job_columns = [
        "job_JD001",
        "job_JD002",
        "job_JD003"
    ]

    job_features = job_features.reindex(
        columns=job_columns,
        fill_value=0
    )

    features = pd.concat(
        [features, job_features],
        axis=1
    )

    # Get labels only when they exist
    if "match_label" in df.columns:
        labels = df["match_label"]
    else:
        labels = None

    return features, labels
