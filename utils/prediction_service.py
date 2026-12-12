import pandas as pd

from models.keyword_matching import match_job_requirements
from models.semantic_matching import calculate_similarity
from models.feature_engineering import create_features, extract_experience_years
from models.random_forest import load_model, predict_candidates
from utils.skills import match_skills

def predict_single_resume(resume_text, job_id, jd_text, model_bundle=None):

    # Step 1: Match resume against job requirements
    keyword_result = match_job_requirements(
        resume_text,
        job_id
    )

    required_result = keyword_result["required"]
    optional_result = keyword_result["optional"]

    # Step 2: Calculate semantic similarity
    semantic_score = calculate_similarity(
        jd_text,
        resume_text
    )

    # Match skills between job description and resume
    skill_result = match_skills(jd_text, resume_text)

    # Step 3: Prepare candidate data
    candidate_data = pd.DataFrame([{
        "keyword_match_ratio": required_result["keyword_match_ratio"],
        "matched_keywords": ", ".join(required_result["matched_keywords"]),
        "missing_keywords": ", ".join(required_result["missing_keywords"]),
        "optional_match_ratio": (
            optional_result["keyword_match_ratio"]
            if optional_result is not None
            else None
        ),
        "job_id": job_id
    }])

    # Step 4: Create numerical features
    features, _ = create_features(candidate_data)

    # Step 5: Add semantic similarity
    features["semantic_similarity"] = semantic_score

    # Step 5b: Add experience (the model was trained with this feature)
    features["experience_years"] = extract_experience_years(resume_text)

    # Step 6: Load trained model and predict
    if model_bundle is None:
        model_bundle = load_model()

    prediction = predict_candidates(
        features,
        model_bundle
    )

    # Step 6b: Probability that this candidate is a "Strong" fit (used for ranking)
    classes = list(model_bundle["model"].classes_)
    strong_probability = model_bundle["model"].predict_proba(
        features[model_bundle["feature_columns"]]
    )[0][classes.index("Strong")]

    # Step 7: Prepare complete results
    results = {
        "predicted_label": prediction.iloc[0]["predicted_label"],

        "strong_probability": round(float(strong_probability) * 100, 1),

        "keyword_match_percentage":
            required_result["keyword_match_percentage"],

        "semantic_similarity_percentage":
            round(semantic_score * 100, 2),

        "matched_keywords":
            required_result["matched_keywords"],

        "missing_keywords":
            required_result["missing_keywords"],

        "optional_matched": (
            optional_result["matched_keywords"]
            if optional_result is not None
            else []
        ),

        "optional_missing": (
            optional_result["missing_keywords"]
            if optional_result is not None
            else []
        ),
        "required_skills": skill_result["required_skills"],
        "resume_skills": skill_result["resume_skills"],
        "matched_skills": skill_result["matched_skills"],
        "missing_skills": skill_result["missing_skills"],
        "skill_match_percentage": skill_result["skill_match_percentage"]
    }

    return results


def predict_multiple_resumes(resumes, job_id, jd_text):

    # Step 1: Load the trained model once
    model_bundle = load_model()

    # Step 2: Store all candidate results
    all_results = []

    # Step 3: Process each resume
    for resume in resumes:

        resume_id = resume["resume_id"]
        resume_text = resume["resume_text"]

        # Generate prediction using the already-loaded model
        result = predict_single_resume(
            resume_text,
            job_id,
            jd_text,
            model_bundle
        )

        # Add candidate ID to the result
        result["resume_id"] = resume_id

        # Store candidate result
        all_results.append(result)

    # Step 4: Convert results into a DataFrame
    results_df = pd.DataFrame(all_results)

    # Step 5: Sort candidates by keyword match percentage
    results_df = results_df.sort_values(
        by="keyword_match_percentage",
        ascending=False
    )

    # Step 6: Return ranked results
    return results_df.reset_index(drop=True)


def prepare_results_display(results_df):

    """
    Prepare candidate prediction results for display.
    """

    # Step 1: Select the columns we want to display
    display_columns = [
        "resume_id",
        "predicted_label",
        "keyword_match_percentage",
        "semantic_similarity_percentage",
        "skill_match_percentage",
        "matched_skills",
        "missing_skills",
        "matched_keywords",
        "missing_keywords"
    ]

    # Step 2: Create a copy with only the selected columns
    display_df = results_df[display_columns].copy()

    # Step 3: Rename columns to make them user-friendly
    display_df = display_df.rename(columns={
        "resume_id": "Candidate ID",
        "predicted_label": "Prediction",
        "keyword_match_percentage": "Keyword Match (%)",
        "semantic_similarity_percentage": "Semantic Similarity (%)",
        "skill_match_percentage": "Skill Match (%)",
        "matched_skills": "Matched Skills",
        "missing_skills": "Missing Skills",
        "matched_keywords": "Matched Requirements",
        "missing_keywords": "Missing Requirements"
    })

    # Step 4: Return the prepared results
    return display_df