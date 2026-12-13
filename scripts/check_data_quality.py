
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).parent

# Input dataset
INPUT_FILE = BASE_DIR / "data" / "ml_ready_dataset.csv"

# Read extracted resumes
df = pd.read_csv(INPUT_FILE)

print("========== DATASET OVERVIEW ==========")

print("Total resumes:", len(df))
print("\nResumes by category:")
print(df["category"].value_counts())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Calculate text length
df["text_length"] = df["anonymized_text"].fillna("").str.len()

print("\n========== TEXT QUALITY ==========")

print("Empty resumes:", (df["text_length"] == 0).sum())

print("Very short resumes (less than 100 characters):",
      (df["text_length"] < 100).sum())

print("\nResume text length statistics:")
print(df["text_length"].describe())

# Check duplicate resume IDs
print("\nDuplicate resume IDs:", df["resume_id"].duplicated().sum())

# Check duplicate filenames
print("Duplicate filenames:", df["resume_filename"].duplicated().sum())

# Show resumes with short text
print("\n========== SHORT RESUMES ==========")

print(
    df.loc[df["text_length"] < 100,
           ["resume_id", "category", "text_length"]]
)

print("\nData quality checking completed!")
