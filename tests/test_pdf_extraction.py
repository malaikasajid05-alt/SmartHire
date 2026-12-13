from pathlib import Path

from preprocessing.pdf_extractor import extract_text_from_pdf

ROOT = Path(__file__).resolve().parent.parent


def test_extract_text_from_resume_pdf():
    pdf = ROOT / "data" / "validated_dataset" / "Core_Python_Developer" / "PY_001.pdf"
    text = extract_text_from_pdf(str(pdf))
    assert isinstance(text, str)
    assert len(text) > 100