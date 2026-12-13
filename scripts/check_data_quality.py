
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "data" / "ml_ready_dataset.csv"
df = pd.read_csv(INPUT_FILE)

print("========== DATASET OVERVIEW ==========")

print("Total resumes:", len(df))
print("\nResumes by category:")
print(df["category"].value_counts())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

df["text_length"] = df["anonymized_text"].fillna("").str.len()

print("\n========== TEXT QUALITY ==========")

print("Empty resumes:", (df["text_length"] == 0).sum())

print("Very short resumes (less than 100 characters):",
      (df["text_length"] < 100).sum())

print("\nResume text length statistics:")
print(df["text_length"].describe())
print("\nDuplicate resume IDs:", df["resume_id"].duplicated().sum())
print("Duplicate filenames:", df["resume_filename"].duplicated().sum())
print("\n========== SHORT RESUMES ==========")

print(
    df.loc[df["text_length"] < 100,
           ["resume_id", "category", "text_length"]]
)

print("\nData quality checking completed!")
