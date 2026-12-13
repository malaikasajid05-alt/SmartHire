"""
Check the custom-JD scoring on the Frontend (React) job description.

Usage:
    python test_frontend_jd.py JD_Frontend_Engineer_React.pdf Resume_03_Iqra_Hameed.pdf Resume_02_Shahzaib_Khan.pdf
"""
import sys

from preprocessing.pdf_extractor import extract_text_from_pdf
from utils.prediction_service import predict_custom_single_resume

if len(sys.argv) < 3:
    sys.exit(__doc__)

jd_text = extract_text_from_pdf(sys.argv[1])

for path in sys.argv[2:]:
    r = predict_custom_single_resume(extract_text_from_pdf(path), jd_text)
    print("=" * 60)
    print(path)
    print(f"Score {r['custom_score']}%  ->  {r['predicted_label']}")
    print("Breakdown       :", r["score_breakdown"])
    print("Has             :", r["matched_technical_skills"])
    print("Missing         :", r["missing_technical_skills"])
    print("Nice-to-have    :", r["preferred_matched_skills"], "| missing", r["preferred_missing_skills"])
    print("Basic-level only:", r["limited_skills"])
    print("Similar tools   :", r["equivalent_matches"])
    print("Label notes     :", r["label_notes"])
