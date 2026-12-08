
import re


# Skills and their alternative names
SKILL_DICTIONARY = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "SQL": ["sql"],
    "C++": ["c++"],
    "React": ["react", "react.js"],
    "Node.js": ["node.js", "nodejs"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Data Cleaning": ["data cleaning"],
    "Data Visualization": ["data visualization"],
    "Excel": ["excel", "microsoft excel"],
    "Advanced Excel": ["advanced excel"],
    "Power BI": ["power bi"],
    "Tableau": ["tableau"],
    "Looker Studio": ["looker studio"],
    "DAX": ["dax"],
    "SQL Server": ["sql server", "microsoft sql server"],
    "MongoDB": ["mongodb", "mongo db"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "Odoo": ["odoo"],
    "ERP": ["erp"],
    "HTML": ["html"],
    "CSS": ["css"],
    "Git": ["git"],
    "GitHub": ["github"],
    "Docker": ["docker"],
    "REST API": ["rest api", "restful api"],
    "AWS": ["aws", "amazon web services"],
    "Statistics": ["statistics", "statistical analysis"],
    "KPI Dashboards": ["kpi dashboards", "kpi dashboard"],
}


def extract_skills(text):
    """
    Identify skills mentioned in the given text.
    """

    if not isinstance(text, str) or not text.strip():
        return []

    found_skills = []

    text = text.lower()

    for skill, aliases in SKILL_DICTIONARY.items():

        for alias in aliases:

            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, text):

                found_skills.append(skill)
                break

    return found_skills


def match_skills(jd_text, resume_text):
    """
    Compare job description skills with resume skills.
    """

    # Extract skills from both texts
    required_skills = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)

    # Find common skills
    matched_skills = [
        skill for skill in required_skills
        if skill in resume_skills
    ]

    # Find skills missing from the resume
    missing_skills = [
        skill for skill in required_skills
        if skill not in resume_skills
    ]

    # Calculate skill match percentage
    if required_skills:

        skill_percentage = (
            len(matched_skills) / len(required_skills)
        ) * 100

    else:
        skill_percentage = 0.0

    return {
        "required_skills": required_skills,
        "resume_skills": resume_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skill_match_percentage": round(skill_percentage, 2)
    }


if __name__ == "__main__":

    jd = """
    Looking for a Python developer with skills in
    Machine Learning, SQL, TensorFlow and Pandas.
    """

    resume = """
    Experienced Python developer with knowledge of
    Machine Learning, SQL and Pandas.
    """

    result = match_skills(jd, resume)

    for key, value in result.items():
        print(f"{key}: {value}")
