from pathlib import Path
import sys
import pandas as pd
from pypdf import PdfReader

# Allow importing clean_resumes.py from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.clean_resumes import clean_resume_text, anonymize_resume

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "validated_dataset"

# FIX 3: write where eda.py / test_dataset.py / model_integration.py read
OUTPUT_FILE = BASE_DIR / "data" / "ml_ready_dataset.csv"

# FIX 2: keyword_matching.py expects JD001/JD002/JD003
JOB_ID_MAP = {"DA": "JD001", "ND": "JD002", "PY": "JD003"}

CATEGORIES = ["Data_Analyst", "NodeJS_Backend_Developer", "Core_Python_Developer"]


def extract_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages_text = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages_text).strip()


def prepare_dataset():
    all_resumes = []

    for category in CATEGORIES:
        category_path = DATASET_DIR / category
        labels_file = category_path / "labels.csv"
        if not labels_file.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_file}")

        labels_df = pd.read_csv(labels_file)
        print(f"\nProcessing: {category}")

        for _, row in labels_df.iterrows():
            resume_id = row["resume_id"]
            pdf_filename = row["resume_filename"]
            pdf_path = category_path / pdf_filename

            if not pdf_path.exists():
                raise FileNotFoundError(f"Resume not found: {pdf_path}")

            resume_text = extract_pdf_text(pdf_path)
            if not resume_text:
                raise ValueError(f"No text extracted from: {pdf_filename}")

            # FIX 1: remove emails, phones, locations and candidate names
            cleaned = clean_resume_text(resume_text)
            anonymized = anonymize_resume(
                {"cleaned_text": cleaned, "resume_id": resume_id}
            )

            all_resumes.append({
                "resume_id": resume_id,
                "category": category,
                "job_id": JOB_ID_MAP[row["job_id"]],
                "target_job_title": row["target_job_title"],
                "company_reference": row["company_reference"],
                "resume_filename": pdf_filename,
                "anonymized_text": anonymized,

                "match_label": row["validated_match_label"],
                "validated_match_label": row["validated_match_label"],
                "original_match_label": row["match_label"],

                # reference only, NEVER model input (derived from the label)
                "matched_skills": row["matched_skills"],
                "missing_skills": row["missing_skills"],
                "relevant_experience": row["relevant_experience"],
                "validation_status": row["validation_status"],
                "validation_note": row["validation_note"],
            })
            print(f"{resume_id} - Text extracted: {len(anonymized)} characters")

    final_df = pd.DataFrame(all_resumes)

    if final_df["resume_id"].duplicated().any():
        raise ValueError("Duplicate resume IDs found.")
    if len(final_df) != 30:
        raise ValueError(f"Expected 30 resumes, found {len(final_df)}")
    if final_df["anonymized_text"].isna().any():
        raise ValueError("Some resume texts are missing.")
    if final_df["match_label"].isna().any():
        raise ValueError("Some match labels are missing.")
    # Safety check: no email may survive anonymization
    if final_df["anonymized_text"].str.contains("@").any():
        raise ValueError("Email address still present after anonymization.")

    final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nPDF EXTRACTION COMPLETED")
    print("Total resumes:", len(final_df))
    print(final_df["match_label"].value_counts())
    print("Output saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_dataset()