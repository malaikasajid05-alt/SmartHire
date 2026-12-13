
from pathlib import Path
import pandas as pd

from models.semantic_matching import calculate_similarity
from models.feature_engineering import create_features, extract_experience_years


BASE_DIR = Path(__file__).resolve().parent.parent
RESUME_FILE = BASE_DIR / "data" / "ml_ready_dataset.csv"
KEYWORD_FILE = BASE_DIR / "data" / "keyword_matching_results.csv"
JOB_DESCRIPTION_FILES = {
    "JD001": BASE_DIR / "data" / "job_descriptions" / "JD001_data_analyst.txt",
    "JD002": BASE_DIR / "data" / "job_descriptions" / "JD002_backend_developer.txt",
    "JD003": BASE_DIR / "data" / "job_descriptions" / "JD003_core_python_developer.txt"
}
OUTPUT_FILE = BASE_DIR / "data" / "combined_features.csv"


def create_combined_features():

    resume_df = pd.read_csv(RESUME_FILE)
    keyword_df = pd.read_csv(KEYWORD_FILE)
    if resume_df["resume_id"].duplicated().any():
        raise ValueError("Duplicate resume IDs found in resume data.")

    if keyword_df["resume_id"].duplicated().any():
        raise ValueError("Duplicate resume IDs found in keyword results.")
    combined_df = keyword_df.merge(
        resume_df[["resume_id", "job_id", "anonymized_text"]],
        on=["resume_id", "job_id"],
        how="left",
        validate="one_to_one"
    )
    if combined_df["anonymized_text"].isna().any():
        raise ValueError("Some resumes could not be matched with their text.")
    job_descriptions = {}

    for job_id, file_path in JOB_DESCRIPTION_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(f"Job description not found: {file_path}")

        job_descriptions[job_id] = file_path.read_text(encoding="utf-8")
    semantic_scores = []

    for index, resume in combined_df.iterrows():

        job_id = resume["job_id"]

        jd_text = job_descriptions[job_id]
        resume_text = resume["anonymized_text"]

        score = calculate_similarity(
            jd_text,
            resume_text
        )

        semantic_scores.append(score)

        print(
            f"{resume['resume_id']} - "
            f"Semantic Similarity: {score:.4f}"
        )
    X, y = create_features(combined_df)
    X["semantic_similarity"] = semantic_scores
    X["experience_years"] = combined_df["anonymized_text"].apply(
        extract_experience_years
    )
    final_df = pd.concat(
        [
            combined_df[["resume_id"]].reset_index(drop=True),
            X.reset_index(drop=True),
            y.rename("match_label").reset_index(drop=True)
        ],
        axis=1
    )
    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )
    print("\n================================")
    print("COMBINED FEATURE DATASET")
    print("================================")

    print("\nTotal resumes:", len(final_df))
    print("Total numerical features:", len(X.columns))

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nDataset shape:")
    print(final_df.shape)

    print("\nMissing values:")
    print(final_df.isnull().sum())

    print("\nLabel distribution:")
    print(final_df["match_label"].value_counts())

    print("\nFile saved successfully:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    create_combined_features()
