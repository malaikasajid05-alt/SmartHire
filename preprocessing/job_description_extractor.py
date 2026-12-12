
import re
from utils.skills import extract_skills, extract_soft_skills

def extract_experience(jd_text):

    if not isinstance(jd_text, str) or not jd_text.strip():
        return {
            "minimum_years": None,
            "maximum_years": None,
            "experience_type": "not_specified"
        }

    text = jd_text.lower()

    # Check whether experience is explicitly not required
    no_experience_patterns = [
        r'no experience required',
        r'no prior experience required',
        r'experience is not required',
        r'without experience',
        r'fresh graduates welcome'
    ]

    for pattern in no_experience_patterns:
        if re.search(pattern, text):
            return {
                "minimum_years": 0.0,
                "maximum_years": None,
                "experience_type": "not_required"
            }

    # Check whether experience is preferred
    preferred_pattern = (
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?'
        r'(?:\s+of)?\s+(?:relevant\s+)?experience'
        r'\s+(?:is\s+)?preferred'
    )

    preferred_match = re.search(preferred_pattern, text)

    if preferred_match:
        return {
            "minimum_years": float(preferred_match.group(1)),
            "maximum_years": None,
            "experience_type": "preferred"
        }

    # Find experience ranges, such as 2-3 years
    range_pattern = (
        r'(\d+(?:\.\d+)?)\s*[-–]\s*'
        r'(\d+(?:\.\d+)?)\s*years?'
    )

    range_match = re.search(range_pattern, text)

    if range_match:
        return {
            "minimum_years": float(range_match.group(1)),
            "maximum_years": float(range_match.group(2)),
            "experience_type": "required"
        }

    # Find minimum experience, such as at least 2 years
    minimum_pattern = (
        r'(?:at least|minimum of|min\.?)\s*'
        r'(\d+(?:\.\d+)?)\s*years?'
    )

    minimum_match = re.search(minimum_pattern, text)

    if minimum_match:
        return {
            "minimum_years": float(minimum_match.group(1)),
            "maximum_years": None,
            "experience_type": "required"
        }

    # Find general experience, such as 3 years or 5+ years
    general_pattern = (
        r'(\d+(?:\.\d+)?)\s*\+?\s*years?'
        r'(?:\s+of)?\s+(?:professional\s+|relevant\s+)?experience'
    )

    general_match = re.search(general_pattern, text)

    if general_match:
        return {
            "minimum_years": float(general_match.group(1)),
            "maximum_years": None,
            "experience_type": "required"
        }

    return {
        "minimum_years": None,
        "maximum_years": None,
        "experience_type": "not_specified"
    }


# Common educational qualification levels
EDUCATION_LEVELS = {
    "PhD": ["phd", "ph.d", "doctorate", "doctoral degree"],
    "MPhil": ["mphil", "m.phil"],
    "Master's": [
        "master's degree", "masters degree",
        "master's", "masters", "msc", "m.sc", "ms"
    ],
    "Bachelor's": [
        "bachelor's degree", "bachelors degree",
        "bachelor's", "bachelors", "bachelor",
        "bs", "bsc", "b.sc", "be", "b.e", "ba"
    ],
    "Associate Degree": ["associate degree", "associate's degree"],
    "Diploma": ["diploma"],
    "Intermediate": ["intermediate", "higher secondary"],
    "Matriculation": ["matriculation", "matric"]
}


# Common fields of study
FIELDS_OF_STUDY = {
    "Computer Science": [
        "computer science", "cs"
    ],
    "Software Engineering": [
        "software engineering"
    ],
    "Information Technology": [
        "information technology", "information systems", "it"
    ],
    "Data Science": [
        "data science"
    ],
    "Artificial Intelligence": [
        "artificial intelligence"
    ],
    "Computer Engineering": [
        "computer engineering"
    ],
    "Electrical Engineering": [
        "electrical engineering"
    ],
    "Business Administration": [
        "business administration", "bba", "mba"
    ],
    "Mathematics": [
        "mathematics", "math"
    ],
    "Statistics": [
        "statistics"
    ],
    "Physics": [
        "physics"
    ],
    "Information Security": [
        "information security", "cybersecurity"
    ]
}


def find_matches(text, dictionary):

    found = []

    for name, aliases in dictionary.items():

        for alias in aliases:

            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, text, re.IGNORECASE):
                found.append(name)
                break

    return found



def extract_education(jd_text):

    if not isinstance(jd_text, str) or not jd_text.strip():
        return {
            "degree_levels": [],
            "fields_of_study": [],
            "education_type": "not_specified"
        }

    degree_levels = find_matches(jd_text, EDUCATION_LEVELS)
    fields = find_matches(jd_text, FIELDS_OF_STUDY)

    # Find the sentences that mention education
    sentences = re.split(r'[.!?\n]', jd_text)

    education_sentences = [
        sentence.lower()
        for sentence in sentences
        if find_matches(sentence, EDUCATION_LEVELS)
        or find_matches(sentence, FIELDS_OF_STUDY)
    ]

    education_text = " ".join(education_sentences)

    if re.search(r"\b(preferred|preferably|desirable)\b", education_text):
        education_type = "preferred"

    elif re.search(r"\b(required|must have|mandatory)\b", education_text):
        education_type = "required"

    else:
        education_type = "not_specified"

    return {
        "degree_levels": degree_levels,
        "fields_of_study": fields,
        "education_type": education_type
    }


def extract_job_description(jd_text):

    if not isinstance(jd_text, str) or not jd_text.strip():
        return {
            "technical_skills": [],
            "soft_skills": [],
            "experience": extract_experience(""),
            "education": extract_education("")
        }

    technical_skills = extract_skills(jd_text)
    soft_skills = extract_soft_skills(jd_text)
    experience = extract_experience(jd_text)
    education = extract_education(jd_text)

    return {
        "technical_skills": technical_skills,
        "soft_skills": soft_skills,
        "experience": experience,
        "education": education
    }