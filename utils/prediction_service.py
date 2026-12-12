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



# Labels come from how much of the job's requirements the resume covers,
# after adjusting for how long the requirement list is (see requirement_parser).
# Semantic similarity only helps with ranking: its scale depends on the
# embedding model, so it should not decide a label.
STRONG_THRESHOLD = 75
MODERATE_THRESHOLD = 40

# A Strong label needs nearly every required skill. Two or more missing
# required skills cap it at Moderate when they make up more of the job than
# a strong candidate is expected to miss (the shortfall allowed by the
# job's coverage target, plus this margin).
MISSING_MARGIN_FOR_STRONG = 0.05
MIN_MISSING_FOR_STRONG_CAP = 2

# Long requirement lists are already handled by the coverage target, so this
# gate only applies to focused job descriptions with a short required list.
MAX_REQUIRED_ITEMS_FOR_GATE = 12

# If most required skills the resume "has" are only basic / learning level, the
# resume lists tools without showing real use of them, so it cannot be above Low.
MAX_LIMITED_SHARE = 0.6
MIN_FOUND_FOR_LIMITED_RULE = 3


def label_from_score(score):
    if score >= STRONG_THRESHOLD:
        return "Strong"
    if score >= MODERATE_THRESHOLD:
        return "Moderate"
    return "Low"


def predict_custom_single_resume(resume_text, jd_text):
    """
    Evaluate one resume against a custom IT job description.
    This function does not use the existing Random Forest model.
    """

    from models.keyword_matching import match_custom_job_requirements
    from utils.resume_analyzer import evaluate_resume_qualifications

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    if not isinstance(jd_text, str) or not jd_text.strip():
        raise ValueError("Job description is empty.")

    # Step 1: Match technical and soft skills
    requirements = match_custom_job_requirements(
        resume_text,
        jd_text
    )

    technical = requirements["technical_skills"]
    soft = requirements["soft_skills"]

    # Step 2: Calculate semantic similarity
    semantic_score = float(
        calculate_similarity(jd_text, resume_text)
    )

    if 0 <= semantic_score <= 1:
        semantic_percentage = semantic_score * 100
    else:
        semantic_percentage = semantic_score

    semantic_percentage = max(
        0,
        min(100, semantic_percentage)
    )

    # Step 3: Calculate skill percentages
    technical_percentage = technical["keyword_match_percentage"]
    adjusted_percentage = technical.get(
        "adjusted_match_percentage", technical_percentage
    )
    soft_percentage = soft["keyword_match_percentage"]

    # Step 4: Calculate custom matching score (used for ranking)
    if soft["matched_keywords"] or soft["missing_keywords"]:
        custom_score = (
                adjusted_percentage * 0.70
                + soft_percentage * 0.05
                + semantic_percentage * 0.25
        )
    else:
        custom_score = (
                adjusted_percentage * 0.70
                + semantic_percentage * 0.30
        )

    # Step 5: Evaluate education and experience
    qualification_result = evaluate_resume_qualifications(
        resume_text,
        jd_text
    )

    experience_result = qualification_result["experience"]
    education_result = qualification_result["education"]

    # Step 5b: Decide the label. A high score cannot make someone Strong if the
    # core skill of the role is missing / basic-only, or the experience
    # requirement is clearly not met.
    label_notes = list(technical.get("core_problems", []))

    if experience_result["status"] == "Does Not Meet Requirement":
        label_notes.append("Experience requirement is not met")

    missing_share = technical.get("missing_weight_share", 0.0)
    allowed_missing = (
        1.0 - technical.get("coverage_target", 1.0)
    ) + MISSING_MARGIN_FOR_STRONG
    if (technical.get("required_count", 0) <= MAX_REQUIRED_ITEMS_FOR_GATE
            and len(technical["missing_keywords"]) >= MIN_MISSING_FOR_STRONG_CAP
            and missing_share > allowed_missing):
        label_notes.append(
            "Missing required skills: " + ", ".join(technical["missing_keywords"])
        )

    predicted_label = label_from_score(adjusted_percentage)

    if label_notes and predicted_label == "Strong":
        predicted_label = "Moderate"

    if (technical.get("required_found", 0) >= MIN_FOUND_FOR_LIMITED_RULE
            and technical.get("limited_share", 0.0) >= MAX_LIMITED_SHARE):
        label_notes.append(
            "Most required skills are only at basic / learning level"
        )
        predicted_label = "Low"

    # Step 6: Prepare complete candidate results
    return {
        "custom_score": round(custom_score, 2),
        "predicted_label": predicted_label,
        "label_notes": label_notes,

        "score_breakdown": {
            "technical_skills": round(technical_percentage, 2),
            "technical_adjusted": round(adjusted_percentage, 2),
            "soft_skills": round(soft_percentage, 2),
            "semantic_similarity": round(semantic_percentage, 2)
        },

        "matched_technical_skills": technical["matched_keywords"],
        "missing_technical_skills": technical["missing_keywords"],
        "preferred_matched_skills": technical.get("preferred_matched", []),
        "preferred_missing_skills": technical.get("preferred_missing", []),
        "limited_skills": technical.get("limited_skills", []),
        "equivalent_matches": technical.get("equivalent_matches", {}),

        "matched_soft_skills": soft["matched_keywords"],
        "missing_soft_skills": soft["missing_keywords"],

        "experience_requirements": requirements["experience"],
        "education_requirements": requirements["education"],

        "experience_evaluation": experience_result,
        "education_evaluation": education_result,

        "experience_status": experience_result["status"],
        "education_status": education_result["status"],

        "experience_evaluated": (
            experience_result["status"] not in [
                "Needs Review",
                "Not Specified"
            ]
        ),

        "education_evaluated": (
            education_result["status"] not in [
                "Needs Review",
                "Not Specified"
            ]
        ),

        "prediction_type": "Custom Job Matching"
    }


def predict_multiple_custom_resumes(resumes, jd_text):
    """
    Evaluate and rank multiple resumes against a custom IT job description.
    Does not use the Random Forest model.
    """

    if not isinstance(jd_text, str) or not jd_text.strip():
        raise ValueError("Job description is empty.")

    all_results = []

    for resume in resumes:

        resume_id = resume["resume_id"]
        resume_text = resume["resume_text"]

        result = predict_custom_single_resume(
            resume_text,
            jd_text
        )

        result["resume_id"] = resume_id

        all_results.append(result)

    results_df = pd.DataFrame(all_results)

    results_df["technical_adjusted"] = results_df["score_breakdown"].apply(
        lambda b: b["technical_adjusted"]
    )

    results_df = results_df.sort_values(
        by=["custom_score", "technical_adjusted", "resume_id"],
        ascending=[False, False, True],
        kind="mergesort"
    )

    return results_df.reset_index(drop=True)
