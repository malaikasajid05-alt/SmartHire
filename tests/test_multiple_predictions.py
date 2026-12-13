import os

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_multiple_resumes
from utils.prediction_service import prepare_results_display

# Select Backend Developer resume folder
resume_folder = "data/Resumes/NodeJS_Backend_Developer"

# Select Backend Developer job description
jd_path = "../data/job_descriptions/JD002_backend_developer.txt"

# Read job description
with open(jd_path, "r", encoding="utf-8") as file:
    jd_text = file.read()

# Store resumes
resumes = []

# Extract all PDF resumes
for filename in os.listdir(resume_folder):

    if filename.endswith(".pdf"):

        pdf_path = os.path.join(resume_folder, filename)

        resume_text = extract_text_from_pdf(pdf_path)

        resume_id = filename.replace(".pdf", "")

        resumes.append({
            "resume_id": resume_id,
            "resume_text": resume_text
        })

# Generate predictions
results = predict_multiple_resumes(
    resumes,
    "JD002",
    jd_text
)

# Display results
print("\n========== BACKEND DEVELOPER RESULTS ==========\n")

print(results[[
    "resume_id",
    "predicted_label",
    "keyword_match_percentage",
    "semantic_similarity_percentage"
]].to_string(index=False))


# Prepare results for display
display_results = prepare_results_display(results)

# Display complete candidate information
print("\n========== SMART HIRE CANDIDATE RESULTS ==========\n")

print(display_results.to_string(index=False))