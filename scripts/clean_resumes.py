
import pandas as pd
import re
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).parent

# File paths
INPUT_FILE = BASE_DIR / "data" / "extracted_resumes.csv"
CLEANED_FILE = BASE_DIR / "data" / "cleaned_resumes.csv"
ANONYMIZED_FILE = BASE_DIR / "data" / "anonymized_resumes.csv"


# Correct candidate names for all 30 resumes
candidate_names = {
    # Data Analyst resumes
    "DA_001": "Ayesha Rahman",
    "DA_002": "Hamza Siddiqui",
    "DA_003": "Mariam Khalid",
    "DA_004": "Bilal Ahmed",
    "DA_005": "Usman Tariq",
    "DA_006": "Noor Fatima",
    "DA_007": "Zainab Iqbal",
    "DA_008": "Saad Malik",
    "DA_009": "Hira Javed",
    "DA_010": "Omar Farooq",

    # Node.js Backend Developer resumes
    "ND_001": "Daniyal Shah",
    "ND_002": "Iqra Nadeem",
    "ND_003": "Farhan Qureshi",
    "ND_004": "Sana Rauf",
    "ND_005": "Taha Mehmood",
    "ND_006": "Mehwish Aslam",
    "ND_007": "Arsalan Jamil",
    "ND_008": "Areeba Saleem",
    "ND_009": "Hassan Raza",
    "ND_010": "Kashif Nawaz",

    # Core Python Developer resumes
    "PY_001": "Rida Hassan",
    "PY_002": "Waleed Akhtar",
    "PY_003": "Mahnoor Ali",
    "PY_004": "Zubair Khan",
    "PY_005": "Ammar Sheikh",
    "PY_006": "Eman Yousaf",
    "PY_007": "Haris Mahmood",
    "PY_008": "Maha Riaz",
    "PY_009": "Fahad Ilyas",
    "PY_010": "Sadia Noor"
}


# Step 1: Clean resume text
def clean_resume_text(text):

    if pd.isna(text):
        return ""

    # Remove email addresses
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        ' ',
        text
    )

    # Remove phone numbers
    text = re.sub(
        r'\+?\d[\d\s().-]{7,}\d',
        ' ',
        text
    )

    # Remove labelled location fields
    text = re.sub(
        r'(?i)\bLocation\s*:\s*[^|\n]*',
        ' ',
        text
    )

    # Remove city and country from contact information
    text = re.sub(
        r'(?i)\b(?:Islamabad|Rawalpindi|Lahore|Karachi|Peshawar|'
        r'Quetta|Multan|Faisalabad|Gujranwala|Sialkot|Hyderabad|'
        r'Abbottabad|Mardan|Sargodha|Bahawalpur)\s*,\s*Pakistan\b',
        ' ',
        text
    )

    # Remove empty contact labels
    text = re.sub(
        r'(?i)\b(?:Email|Phone|Location)\s*:\s*',
        ' ',
        text
    )

    # Remove leftover contact separators
    text = re.sub(
        r'(?m)^\s*[|•·]+\s*$',
        '',
        text
    )

    text = re.sub(
        r'[ \t]*[|•·][ \t]*[|•·][ \t]*',
        ' ',
        text
    )

    # Clean spaces while preserving line breaks
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# Step 2: Remove candidate names
def anonymize_resume(row):

    text = row["cleaned_text"]
    resume_id = row["resume_id"]

    name = candidate_names.get(resume_id)

    if name:

        # Create a pattern that handles spaces between name parts
        name_pattern = r"\s+".join(
            re.escape(part) for part in name.split()
        )

        # Remove the name even when it is joined to a job title
        text = re.sub(
            r"(?<!\w)" + name_pattern,
            " ",
            text,
            flags=re.IGNORECASE
        )

    # Clean spaces after removing names
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# Step 3: Main program
if __name__ == "__main__":

    # Check input file
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # Read original dataset
    df = pd.read_csv(INPUT_FILE)

    # Clean all resumes
    df["cleaned_text"] = df["resume_text"].apply(
        clean_resume_text
    )

    # Save cleaned dataset
    df.to_csv(
        CLEANED_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Anonymize all resumes
    df["anonymized_text"] = df.apply(
        anonymize_resume,
        axis=1
    )

    # Save anonymized dataset
    df.to_csv(
        ANONYMIZED_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Display results
    print("Resume cleaning completed!")
    print("Total resumes:", len(df))

    print("\nAnonymization completed!")

    print("\nChecking sample resumes:")

    for resume_id in ["DA_001", "ND_001", "PY_009"]:

        result = df.loc[
            df["resume_id"] == resume_id,
            "anonymized_text"
        ]

        if not result.empty:
            print(f"\n--- {resume_id} ---")
            print(result.iloc[0][:400])

    print("\nCleaned file saved at:")
    print(CLEANED_FILE)

    print("\nAnonymized file saved at:")
    print(ANONYMIZED_FILE)

    print("\nProcess completed successfully!")
