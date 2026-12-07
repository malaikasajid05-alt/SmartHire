
from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).parent

# Input files
RESUME_FILE = BASE_DIR / "data" / "anonymized_resumes.csv"
LABEL_DIR = BASE_DIR / "data" / "labels"

LABEL_FILES = [
    LABEL_DIR / "data_analyst_labels.xlsx.csv",
    LABEL_DIR / "backend_labels.xlsx.csv",
    LABEL_DIR / "python_developer_labels.xlsx.csv"
]

# Read anonymized resumes
resumes = pd.read_csv(RESUME_FILE)

# Read and combine all label CSV files
label_data = []

for file in LABEL_FILES:
    if not file.exists():
        raise FileNotFoundError(f"Label file not found: {file}")

    labels = pd.read_csv(file)
    label_data.append(labels)

all_labels = pd.concat(label_data, ignore_index=True)

# Check required columns
required_resume_columns = ["resume_id", "anonymized_text"]
required_label_columns = ["resume_id", "job_id", "match_label"]

for column in required_resume_columns:
    if column not in resumes.columns:
        raise ValueError(f"Missing resume column: {column}")

for column in required_label_columns:
    if column not in all_labels.columns:
        raise ValueError(f"Missing label column: {column}")

# Merge using resume_id
master_dataset = pd.merge(
    resumes,
    all_labels,
    on="resume_id",
    how="inner",
    validate="one_to_one"
)

# Display results
print("\nDataset merging completed!")
print("Total anonymized resumes:", len(resumes))
print("Total label records:", len(all_labels))
print("Total matched records:", len(master_dataset))

print("\nMatch label distribution:")
print(master_dataset["match_label"].value_counts())

print("\nRecords by category:")
print(master_dataset["category"].value_counts())

# Save master dataset
OUTPUT_FILE = BASE_DIR / "data" / "master_dataset.csv"

master_dataset.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nMaster dataset saved at:")
print(OUTPUT_FILE)
