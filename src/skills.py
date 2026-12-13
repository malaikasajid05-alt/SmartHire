import re


def alias_pattern(alias):
    """Whole-word regex for a skill alias. Allows a plural: 'REST API' -> 'REST APIs'."""
    plural = "s?" if alias[-1].isalpha() else ""
    return r"(?<!\w)" + re.escape(alias) + plural + r"(?!\w)"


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
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Git": ["git", "version control", "source control"],
    "SVN": ["svn", "subversion"],
    "SOAP Web Services": ["soap", "wsdl", "web services"],
    "GitHub": ["github"],
    "Docker": ["docker"],
    "REST API": [
        "rest api", "restful api", "restful", "rest services",
        "rest endpoints", "rest web services", "rest controllers"
    ],
    "AWS": ["aws", "amazon web services"],
    "Statistics": ["statistics", "statistical analysis"],
    "KPI Dashboards": ["kpi dashboards", "kpi dashboard"],
    # Java Development
    "Spring Boot": ["spring boot", "springboot"],
    "Spring Framework": ["spring framework"],
    "Hibernate": ["hibernate"],
    "Spring Security": ["spring security"],
    "Spring MVC": ["spring mvc"],
    "OAuth2": ["oauth2", "oauth 2.0", "oauth"],
    "JWT": ["jwt", "json web token"],
    "JPA": ["jpa", "java persistence api"],
    "Maven": ["maven"],
    "Gradle": ["gradle"],
    "JUnit": ["junit"],
    "Mockito": ["mockito"],

    # Frontend Development
    "Angular": ["angular"],
    "Vue.js": ["vue.js", "vuejs"],
    "TypeScript": ["typescript"],
    "Next.js": ["next.js", "nextjs"],
    "Bootstrap": ["bootstrap"],
    "Tailwind CSS": ["tailwind css", "tailwind"],
    "React Query": ["react query", "react-query", "tanstack query"],
    "Redux Toolkit": ["redux toolkit", "redux-toolkit"],
    "Jest": ["jest"],
    "Vitest": ["vitest"],
    "Jasmine": ["jasmine"],
    "Mocha": ["mocha"],
    "Angular Material": ["angular material"],
    "React Testing Library": [
        "react testing library",
        "testing library"
    ],
    "Playwright": ["playwright"],
    "Figma": ["figma"],
    "Storybook": ["storybook"],
    "Web Accessibility": [
        "web accessibility",
        "accessibility",
        "accessible",
        "a11y",
        "wcag",
        "aria"
    ],
    # Evidence of performance work counts, not only the words "Core Web Vitals"
    "Web Performance": [
        "core web vitals",
        "web vitals",
        "lighthouse",
        "bundle size",
        "performance optimization",
        "performance optimisation",
        "code splitting",
        "lazy loading",
        "dynamic imports",
        "tree shaking",
        "page load time",
        "performance profiling"
    ],
    "Chrome DevTools": ["chrome devtools", "chrome developer tools"],

    # Backend Development
    "Express.js": ["express.js", "expressjs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "PHP": ["php"],
    "Laravel": ["laravel"],
    "ASP.NET": ["asp.net", "asp net"],
    "Microservices": ["microservice", "microservices architecture", "cloud-native"],
    "Event-Driven Architecture": ["event-driven", "event driven", "event sourcing"],

    # Cloud and DevOps
    "Microsoft Azure": ["microsoft azure", "azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Jenkins": ["jenkins"],
    "GitHub Actions": ["github actions"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous deployment"],
    "Linux": ["linux"],
    "GitLab": ["gitlab"],
    "Terraform": ["terraform"],

    # AI and Data Science
    "Natural Language Processing": ["natural language processing", "nlp"],
    "Computer Vision": ["computer vision"],
    "Generative AI": ["generative ai", "gen ai"],
    "Large Language Models": ["large language models", "llm", "llms"],
    "Hugging Face": ["hugging face", "huggingface"],
    "OpenCV": ["opencv"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],

    # Software Testing
    "Selenium": ["selenium"],
    "Cypress": ["cypress"],
    "Postman": ["postman"],
    "Pytest": ["pytest"],
    "Unit Testing": ["unit testing", "unit tests"],
    "TDD": ["tdd", "test-driven development", "test driven development"],
    "Integration Testing": ["integration testing"],

    # Other Programming Skills
    "C#": ["c#"],
    "Ruby": ["ruby"],
    "Go": ["golang"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],

    # Java and Enterprise Development
    "Java EE": ["java ee", "jee"],
    "Jakarta EE": ["jakarta ee"],
    "JDBC": ["jdbc"],
    "Thymeleaf": ["thymeleaf"],
    "Lombok": ["lombok"],

    # Python Development
    "Django REST Framework": ["django rest framework", "drf"],
    "Celery": ["celery"],
    "Pydantic": ["pydantic"],
    "Streamlit": ["streamlit"],
    "Jupyter Notebook": ["jupyter notebook", "jupyter"],

    # Frontend Development
    "Redux": ["redux"],
    "React Native": ["react native"],
    "SASS": ["sass", "scss"],
    "Material UI": ["material ui", "mui"],
    "Webpack": ["webpack"],
    "Vite": ["vite"],

    # Backend and Messaging
    "GraphQL": ["graphql"],
    "Redis": ["redis"],
    "RabbitMQ": ["rabbitmq"],
    "Apache Kafka": ["apache kafka", "kafka"],
    "WebSockets": ["websockets", "web sockets"],

    # Databases
    "Oracle Database": ["oracle database", "oracle db", "pl/sql", "plsql", "oracle queries"],
    "SQLite": ["sqlite"],
    "Firebase": ["firebase"],
    "Cassandra": ["cassandra"],
    "Elasticsearch": ["elasticsearch"],

    # Cloud and DevOps
    "Amazon EC2": ["amazon ec2", "aws ec2"],
    "Amazon S3": ["amazon s3", "aws s3"],
    "AWS Lambda": ["aws lambda", "lambda functions"],
    "Azure DevOps": ["azure devops"],
    "Ansible": ["ansible"],
    "Prometheus": ["prometheus"],
    "Grafana": ["grafana"],

    # AI and Machine Learning
    "Keras": ["keras"],
    "XGBoost": ["xgboost"],
    "LightGBM": ["lightgbm"],
    "LangChain": ["langchain"],
    "Retrieval-Augmented Generation": ["retrieval augmented generation", "rag"],
    "MLflow": ["mlflow"],

    # Cybersecurity
    "Ethical Hacking": ["ethical hacking"],
    "OWASP": ["owasp"],
    "Penetration Testing": ["penetration testing"],
    "Network Security": ["network security"],

    # Mobile Development
    "Android": ["android"],
    "Android Studio": ["android studio"],
    "Flutter": ["flutter"],
    "Dart": ["dart"],
    "SwiftUI": ["swiftui"],

    # Project Management
    "Agile": ["agile"],
    "Scrum": ["scrum"],
    "Jira": ["jira"],
    "Confluence": ["confluence"],

}

# A skill that proves another skill ("Next.js" is built on React)
SKILL_IMPLIES = {
    "Scrum": ["Agile"],
    "Jenkins": ["CI/CD", "Git"],
    "GitHub Actions": ["CI/CD", "GitHub"],
    "Azure DevOps": ["CI/CD"],
    "Advanced Excel": ["Excel"],
    "Next.js": ["React"],
    "React": ["JavaScript"],
    "Vue.js": ["JavaScript"],
    "Node.js": ["JavaScript"],
    "TypeScript": ["JavaScript"],
    "GitHub": ["Git"],
    "GitLab": ["Git"],
    "Redux Toolkit": ["Redux"],
    "Express.js": ["Node.js"],
    "MySQL": ["SQL"],
    "PostgreSQL": ["SQL"],
    "SQL Server": ["SQL"],
    "SQLite": ["SQL"],
    "Django REST Framework": ["Django", "REST API"],
}

# Kind of tool. Used to read "Git, Maven or Gradle": Git is version control,
# Maven/Gradle are build tools, so Git is a separate requirement.
SKILL_FAMILIES = {
    "Maven": "build", "Gradle": "build",
    "Git": "vcs", "GitHub": "vcs", "GitLab": "vcs",
    "Power BI": "bi", "Tableau": "bi", "Looker Studio": "bi",
    "Jest": "unit-test", "JUnit": "unit-test", "Pytest": "unit-test",
    "Cypress": "e2e", "Playwright": "e2e", "Selenium": "e2e",
}

# A generic term in a job description is covered by its specific forms,
# so "Redux" and "Redux Toolkit" in the same JD are one requirement, not two.
GENERIC_SKILLS = {
    "Agile": ["Scrum"],
    "Redux": ["Redux Toolkit"],
    "SQL": ["MySQL", "PostgreSQL", "SQL Server", "SQLite"],
}

# Tools that do the same job. The JD asks for the key, the resume has one of the
# values: the candidate gets partial credit (see EQUIVALENT_CREDIT).
SKILL_EQUIVALENTS = {
    "REST API": ["SOAP Web Services"],
    "Git": ["SVN"],
    # relational databases: knowing one is strong evidence for another
    "PostgreSQL": ["MySQL", "SQL Server", "Oracle Database"],
    "MySQL": ["PostgreSQL", "SQL Server", "Oracle Database"],
    "SQL Server": ["PostgreSQL", "MySQL", "Oracle Database"],
    "JPA": ["Hibernate"],
    "Hibernate": ["JPA"],
    "JWT": ["OAuth2"],
    "OAuth2": ["JWT"],
    "JUnit": ["Unit Testing", "TDD", "Vitest", "Jasmine", "Mocha"],
    "Microservices": ["Event-Driven Architecture"],
    "Cypress": ["Playwright", "Selenium"],
    "Playwright": ["Cypress", "Selenium"],
    "Selenium": ["Cypress", "Playwright"],
    "Jest": ["Vitest", "Jasmine", "Mocha", "Unit Testing", "TDD"],
    "Redux Toolkit": ["Redux"],
    "Material UI": ["Angular Material"],
    "Tailwind CSS": ["Bootstrap"],
    "CSS": ["SASS"],
}

# Soft skills and their alternative names
SOFT_SKILL_DICTIONARY = {
    "Communication": [
        "communication",
        "verbal communication",
        "written communication"
    ],
    "Teamwork": [
        "teamwork",
        "team player",
        "collaboration",
        "collaborative",
        "collaborate",
        "collaborated",
        "collaborating",
        "working closely",
        "cross-functional collaboration"
    ],
    "Leadership": [
        "leadership",
        "team leadership"
    ],
    "Problem Solving": [
        "problem solving",
        "problem-solving"
    ],
    "Critical Thinking": [
        "critical thinking"
    ],
    "Time Management": [
        "time management"
    ],
    "Adaptability": [
        "adaptability",
        "adaptable",
        "flexibility"
    ],
    "Creativity": [
        "creativity",
        "creative thinking"
    ],
    "Attention to Detail": [
        "attention to detail",
        "detail oriented",
        "detail-oriented"
    ],
    "Decision Making": [
        "decision making",
        "decision-making"
    ],
    "Conflict Resolution": [
        "conflict resolution"
    ],
    "Negotiation": [
        "negotiation",
        "negotiation skills"
    ],
    "Emotional Intelligence": [
        "emotional intelligence"
    ],
    "Presentation Skills": [
        "presentation skills",
        "presentations"
    ],
    "Work Ethic": [
        "work ethic",
        "strong work ethic"
    ]
}


def extract_soft_skills(text):
    if not isinstance(text, str) or not text.strip():
        return []

    found_skills = []
    text = text.lower()

    for skill, aliases in SOFT_SKILL_DICTIONARY.items():

        for alias in aliases:

            pattern = r"(?<!\w)" + re.escape(alias) + r"(?!\w)"

            if re.search(pattern, text):
                found_skills.append(skill)
                break

    return found_skills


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

            if re.search(alias_pattern(alias), text):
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
