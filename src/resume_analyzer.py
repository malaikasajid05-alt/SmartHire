
import re

from preprocessing.job_description_extractor import (
    EDUCATION_LEVELS,
    FIELDS_OF_STUDY,
    find_matches
)


def extract_resume_education(resume_text):
    """
    Extract education levels and fields of study from a resume.
    """

    if not isinstance(resume_text, str) or not resume_text.strip():
        return {
            "degree_levels": [],
            "fields_of_study": []
        }

    degree_levels = find_matches(
        resume_text,
        EDUCATION_LEVELS
    )

    fields_of_study = find_matches(
        resume_text,
        FIELDS_OF_STUDY
    )

    return {
        "degree_levels": degree_levels,
        "fields_of_study": fields_of_study
    }


def extract_resume_experience(resume_text):
    """
    Extract explicitly stated total experience from a resume.

    Returns None when total experience cannot be identified.
    """

    if not isinstance(resume_text, str) or not resume_text.strip():
        return None

    text = resume_text.lower()

    words = r"(?:[a-z][a-z\-]*\s+){0,3}"
    patterns = [
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+(?:total\s+)?(?:professional\s+)?' + words + r'experience',
        r'(\d+(?:\.\d+)?)\s*\+?\s*yrs?\s+of\s+(?:total\s+)?' + words + r'experience',
        r'(\d+)\s*\+?\s*months?\s+of\s+(?:total\s+)?' + words + r'experience'
    ]

    for index, pattern in enumerate(patterns):
        matches = re.findall(pattern, text)

        if matches:
            values = [float(value) for value in matches]

            maximum = max(values)

            if index == 2:
                maximum = maximum / 12

            return round(maximum, 2)

    return None


def analyze_resume(resume_text):
    """
    Analyze education and experience from resume text.
    """

    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    education = extract_resume_education(resume_text)

    experience_years = extract_resume_experience(
        resume_text
    )

    return {
        "education": education,
        "experience_years": experience_years
    }

def evaluate_resume_qualifications(resume_text, jd_text):
    """
    Compare a resume's education and experience
    against the job description requirements.
    """

    from preprocessing.job_description_extractor import extract_job_description

    if not isinstance(jd_text, str) or not jd_text.strip():
        raise ValueError("Job description is empty.")

    resume_data = analyze_resume(resume_text)
    jd_data = extract_job_description(jd_text)

    resume_education = resume_data["education"]
    resume_experience = resume_data["experience_years"]

    jd_education = jd_data["education"]
    jd_experience = jd_data["experience"]

    # Degree hierarchy
    degree_levels = {
        "Matriculation": 1,
        "Intermediate": 2,
        "Diploma": 3,
        "Associate Degree": 4,
        "Bachelor's": 5,
        "Master's": 6,
        "MPhil": 7,
        "PhD": 8
    }

    # Evaluate experience
    experience_type = jd_experience["experience_type"]
    minimum_years = jd_experience["minimum_years"]

    if experience_type == "not_specified":
        experience_status = "Not Specified"

    elif experience_type == "not_required":
        experience_status = "Not Required"

    elif resume_experience is None:
        experience_status = "Needs Review"

    elif minimum_years is not None and resume_experience >= minimum_years:
        experience_status = "Meets Requirement"

    elif experience_type == "preferred":
        experience_status = "Preferred Requirement Not Met"

    else:
        experience_status = "Does Not Meet Requirement"

    # Evaluate education
    education_type = jd_education["education_type"]
    required_degrees = jd_education["degree_levels"]
    required_fields = jd_education["fields_of_study"]

    candidate_degrees = resume_education["degree_levels"]
    candidate_fields = resume_education["fields_of_study"]

    if education_type == "not_specified":
        education_status = "Not Specified"

    elif not candidate_degrees or not candidate_fields:
        education_status = "Needs Review"

    else:
        degree_met = True

        if required_degrees:
            required_rank = max(
                degree_levels.get(degree, 0)
                for degree in required_degrees
            )

            candidate_rank = max(
                degree_levels.get(degree, 0)
                for degree in candidate_degrees
            )

            degree_met = candidate_rank >= required_rank

        field_met = (
            not required_fields
            or any(
                field in candidate_fields
                for field in required_fields
            )
        )

        if degree_met and field_met:
            education_status = "Meets Requirement"
        elif education_type == "preferred":
            education_status = "Preferred Requirement Not Met"
        else:
            education_status = "Does Not Meet Requirement"

    return {
        "experience": {
            "resume_years": resume_experience,
            "required_minimum_years": minimum_years,
            "status": experience_status
        },
        "education": {
            "resume_degrees": candidate_degrees,
            "required_degrees": required_degrees,
            "resume_fields": candidate_fields,
            "required_fields": required_fields,
            "status": education_status
        }
    }