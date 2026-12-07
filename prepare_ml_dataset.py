
import os
import pandas as pd

# Project data folder
DATA_DIR = "data"

# Input and output files
INPUT_FILE = os.path.join(DATA_DIR, "master_dataset.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "ml_ready_dataset.csv")

# Job ID mapping
job_id_mapping = {
    "DA": "JD001",
    "ND": "JD002",
    "PY": "JD003"
}

# Read master dataset
if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Master dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print("Master dataset loaded successfully!")
print("Original rows:", len(df))

# Required columns
required_columns = [
    "resume_id",
    "category",
    "anonymized_text",
    "job_id",
    "target_job_title",
    "match_label"
]

# Check required columns
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Check for missing important values
for col in required_columns:
    if df[col].isna().any():
        raise ValueError(f"Missing values found in column: {col}")

# Check duplicate resume IDs
if df["resume_id"].duplicated().any():
    raise ValueError("Duplicate resume IDs found!")

# Standardize job IDs
df["job_id"] = df["job_id"].astype(str).str.strip().str.upper()

unknown_ids = set(df["job_id"].unique()) - set(job_id_mapping.keys())

if unknown_ids:
    raise ValueError(f"Unknown job IDs found: {unknown_ids}")

df["job_id"] = df["job_id"].map(job_id_mapping)

# Keep only ML-required columns
ml_df = df[required_columns].copy()

# Remove extra spaces from text and labels
ml_df["anonymized_text"] = ml_df["anonymized_text"].astype(str).str.strip()
ml_df["match_label"] = ml_df["match_label"].astype(str).str.strip()

# Check empty resume text
if ml_df["anonymized_text"].eq("").any():
    raise ValueError("Empty anonymized resume text found!")

# Save final dataset
ml_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

# Display results
print("\nML-ready dataset created successfully!")
print("Total records:", len(ml_df))

print("\nRecords by category:")
print(ml_df["category"].value_counts())

print("\nMatch label distribution:")
print(ml_df["match_label"].value_counts())

print("\nStandardized job IDs:")
print(ml_df["job_id"].value_counts())

print("\nFinal columns:")
print(list(ml_df.columns))

print("\nSaved at:", os.path.abspath(OUTPUT_FILE))
