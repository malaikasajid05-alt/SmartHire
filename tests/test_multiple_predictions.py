from pathlib import Path

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_multiple_resumes, prepare_results_display

ROOT = Path(__file__).resolve().parent.parent


def test_predict_multiple_resumes():
    folder = ROOT / "data" / "validated_dataset" / "NodeJS_Backend_Developer"
    jd_text = (ROOT / "data" / "job_descriptions" / "JD002_backend_developer.txt").read_text(
        encoding="utf-8"
    )
    resumes = [
        {"resume_id": p.stem, "resume_text": extract_text_from_pdf(str(p))}
        for p in sorted(folder.glob("*.pdf"))
    ]
    assert resumes

    results = predict_multiple_resumes(resumes, "JD002", jd_text)
    assert len(results) == len(resumes)
    for col in ["resume_id", "predicted_label", "keyword_match_percentage",
                "semantic_similarity_percentage"]:
        assert col in results.columns

    display = prepare_results_display(results)
    assert len(display) == len(resumes)