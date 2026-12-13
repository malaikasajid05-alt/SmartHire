from pathlib import Path

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_single_resume

ROOT = Path(__file__).resolve().parent.parent


def test_predict_single_resume():
    pdf = ROOT / "data" / "validated_dataset" / "Core_Python_Developer" / "PY_001.pdf"
    jd = ROOT / "data" / "job_descriptions" / "JD003_core_python_developer.txt"
    resume_text = extract_text_from_pdf(str(pdf))
    jd_text = jd.read_text(encoding="utf-8")

    result = predict_single_resume(resume_text, "JD003", jd_text)

    for key in ["required_skills", "resume_skills", "matched_skills",
                "missing_skills", "skill_match_percentage"]:
        assert key in result
    assert 0 <= result["skill_match_percentage"] <= 100