
from preprocessing.pdf_extractor import extract_text_from_pdf

pdf_path = "data/Resumes/Core_Python_Developer/PY_001.pdf"

resume_text = extract_text_from_pdf(pdf_path)

print("Resume text extracted successfully!")
print("\nExtracted Resume Text:\n")
print(resume_text)
print("\nTotal characters:", len(resume_text))
