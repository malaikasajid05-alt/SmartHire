
from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_single_resume

# Step 1: PDF resume path
pdf_path = "data/Resumes/Core_Python_Developer/PY_001.pdf"

# Step 2: Job description path
jd_path = "../data/job_descriptions/JD003_core_python_developer.txt"

# Step 3: Extract resume text
resume_text = extract_text_from_pdf(pdf_path)

# Step 4: Read job description
with open(jd_path, "r", encoding="utf-8") as file:
    jd_text = file.read()

# Step 5: Generate prediction
result = predict_single_resume(
    resume_text,
    "JD003",
    jd_text
)

# Step 6: Display results
print("\n========== SMART HIRE RESULTS ==========")

for key, value in result.items():
    print(f"{key}: {value}")

print("\n========== SKILLS ANALYSIS ==========")

print("Required Skills:", result["required_skills"])
print("Resume Skills:", result["resume_skills"])
print("Matched Skills:", result["matched_skills"])
print("Missing Skills:", result["missing_skills"])
print("Skill Match Percentage:", result["skill_match_percentage"])