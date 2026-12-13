
import re

from utils.skills import (
    extract_skills,
    extract_soft_skills,
    SKILL_DICTIONARY,
    SOFT_SKILL_DICTIONARY
)

from utils.requirement_parser import match_weighted_requirements

from preprocessing.job_description_extractor import (
    extract_experience,
    extract_education
)


# ==========================================
# JOB 1: DATA ANALYST - JD001
# ==========================================

DATA_ANALYST_REQUIREMENTS = {
    "Excel": [
        "excel",
        "advanced excel"
    ],

    "SQL": [
        "sql"
    ],

    "BI or data analysis tool": [
        "power bi",
        "tableau",
        "looker studio",
        "pandas"
    ],

    "ERP system": [
        "erp",
        "odoo"
    ],

    "Dashboard reporting": [
        "dashboard",
        "dashboards",
        "kpi dashboard",
        "kpi dashboards"
    ],

    "Data cleaning and combining": [
        "data cleaning",
        "data cleansing",
        "cleaning data",
        "cleaned data",
        "combine data",
        "combining data",
        "data integration"
    ],

    "Business problem analysis": [
        "product profitability",
        "order delays",
        "supplier reliability",
        "business analysis"
    ],

    "Reporting automation": [
        "automation",
        "automated reports",
        "automate reports",
        "report automation",
        "automated reporting"
    ]
}


# ==========================================
# JOB 2: BACKEND / NODE.JS - JD002
# ==========================================

BACKEND_REQUIREMENTS = {
    "Node.js": [
        "node.js",
        "nodejs"
    ],

    "Express.js": [
        "express.js",
        "expressjs"
    ],

    "TypeScript": [
        "typescript"
    ],

    "REST APIs or GraphQL": [
        "rest api",
        "restful api",
        "graphql"
    ],

    "Backend architecture and shared services": [
        "backend architecture",
        "database architecture",
        "shared services",
        "npm packages",
        "core frameworks"
    ],

    "MEAN or MERN stack": [
        "mean stack",
        "mern stack",
        "mean",
        "mern"
    ],

    "JavaScript programming concepts": [
        "functional programming",
        "object oriented programming",
        "object-oriented programming",
        "oop"
    ],

    "EmberJS or ReactJS": [
        "emberjs",
        "ember.js",
        "reactjs",
        "react.js"
    ],

    "Google Maps API": [
        "google maps api"
    ],

    "Sockets or Socket.io": [
        "socket.io",
        "sockets",
        "socket api"
    ],

    "Git and version control": [
        "git",
        "version control",
        "source control"
    ],

    "Bamboo or Maven": [
        "bamboo",
        "maven"
    ],

    "MongoDB": [
        "mongodb",
        "mongo db"
    ],

    "Microservices architecture": [
        "microservices",
        "microservices architecture"
    ],

    "Cloud and AWS": [
        "aws",
        "amazon web services"
    ],

    "Deployment and DevOps": [
        "deployment",
        "docker",
        "gitlab",
        "ci/cd",
        "pipeline",
        "postman"
    ],

    "Frontend web technologies": [
        "html",
        "css",
        "next.js",
        "nextjs",
        "vue.js",
        "vuejs"
    ],

    "Additional backend integrations": [
        "twilio",
        "payment gateway",
        "payment gateways",
        "redis"
    ]
}


# ==========================================
# JOB 3: CORE PYTHON - JD003
# ==========================================

PYTHON_REQUIREMENTS = {
    "Core Python": [
        "python",
        "core python"
    ],

    "Object-oriented programming": [
        "oop",
        "object oriented programming",
        "object-oriented programming"
    ],

    "Data structures and algorithms": [
        "data structures",
        "algorithms",
        "algorithmic"
    ],

    "File and exception handling": [
        "file handling",
        "exception handling"
    ],

    "Logic building and problem solving": [
        "logic building",
        "problem solving",
        "problem-solving"
    ],

    "Python framework": [
        "flask",
        "django"
    ],

    "REST APIs": [
        "rest api",
        "restful api",
        "rest apis",
        "restful apis"
    ],

    "Database": [
        "mysql",
        "postgresql",
        "mongodb",
        "mongo db"
    ],

    "Git and version control": [
        "git",
        "version control"
    ]
}


PYTHON_OPTIONAL_REQUIREMENTS = {
    "Linux": ["linux"],
    "Basic deployment": ["deployment"],
    "Docker": ["docker"],
    "Unit testing": ["pytest", "py.test", "unittest"],

    "Multithreading and asynchronous programming": [
        "multithreading",
        "multi threading",
        "async programming",
        "asynchronous programming"
    ]
}


# ==========================================
# COMMON MATCHING FUNCTION
# ==========================================

def match_keywords(resume_text, required_keywords):

    if not isinstance(resume_text, str):
        resume_text = ""

    matched_keywords = []
    missing_keywords = []

    resume_text = resume_text.lower()

    for requirement, alternatives in required_keywords.items():

        found = False

        for keyword in alternatives:

            keyword_pattern = (
                r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)"
            )

            if re.search(keyword_pattern, resume_text):
                found = True
                break

        if found:
            matched_keywords.append(requirement)
        else:
            missing_keywords.append(requirement)

    total_requirements = len(required_keywords)
    matched_count = len(matched_keywords)

    if total_requirements == 0:
        match_ratio = 0
    else:
        match_ratio = matched_count / total_requirements

    match_percentage = match_ratio * 100

    return {
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "keyword_match_ratio": round(match_ratio, 2),
        "keyword_match_percentage": round(match_percentage, 2)
    }


# ==========================================
# FUNCTION TO MATCH A COMPLETE PREDEFINED JOB
# ==========================================

def match_job_requirements(resume_text, job_id):

    if job_id == "JD001":

        return {
            "required": match_keywords(
                resume_text,
                DATA_ANALYST_REQUIREMENTS
            ),
            "optional": None
        }

    elif job_id == "JD002":

        return {
            "required": match_keywords(
                resume_text,
                BACKEND_REQUIREMENTS
            ),
            "optional": None
        }

    elif job_id == "JD003":

        return {
            "required": match_keywords(
                resume_text,
                PYTHON_REQUIREMENTS
            ),
            "optional": match_keywords(
                resume_text,
                PYTHON_OPTIONAL_REQUIREMENTS
            )
        }

    else:
        raise ValueError("Unknown job ID: " + job_id)


# ==========================================
# FUNCTION TO MATCH A CUSTOM JOB DESCRIPTION
# ==========================================

def match_custom_job_requirements(resume_text, jd_text):

    if not isinstance(resume_text, str):
        resume_text = ""

    if not isinstance(jd_text, str) or not jd_text.strip():
        raise ValueError("Job description cannot be empty.")

    # Extract soft skills
    required_soft_skills = extract_soft_skills(jd_text)

    # Extract experience and education requirements
    experience = extract_experience(jd_text)
    education = extract_education(jd_text)

    # Technical skills: read the JD section by section ("or" groups, preferred
    # vs required, equivalent tools, basic-only skills). See requirement_parser.py
    technical_result = match_weighted_requirements(resume_text, jd_text)

    # Create soft skills requirements dictionary
    soft_requirements = {
        skill: SOFT_SKILL_DICTIONARY[skill]
        for skill in required_soft_skills
    }

    # Compare soft skills
    soft_result = match_keywords(
        resume_text,
        soft_requirements
    )

    return {
        "technical_skills": technical_result,
        "soft_skills": soft_result,
        "experience": experience,
        "education": education
    }
