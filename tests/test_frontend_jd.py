from pathlib import Path

import pytest

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_custom_single_resume

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "test_dataset" / "JD2_Frontend_Engineer_React"


@pytest.mark.parametrize("resume", ["Resume_03_Iqra_Hameed.pdf", "Resume_02_Shahzaib_Khan.pdf"])
def test_custom_jd_scoring(resume):
    jd_text = extract_text_from_pdf(str(FOLDER / "JD_Frontend_Engineer_React.pdf"))
    r = predict_custom_single_resume(extract_text_from_pdf(str(FOLDER / resume)), jd_text)

    assert 0 <= r["custom_score"] <= 100
    for key in ["predicted_label", "score_breakdown", "matched_technical_skills",
                "missing_technical_skills"]:
        assert key in r