
from pathlib import Path
from pypdf import PdfReader
import csv

# Project data folders
BASE_DIR = Path(__file__).parent

RESUME_DIR = BASE_DIR / "data" / "resumes"

# Output CSV file
OUTPUT_FILE = BASE_DIR / "data" / "extracted_resumes.csv"

# Resume categories
categories = [
    "Data_Analyst",
    "NodeJS_Backend_Developer",
    "Core_Python_Developer"
]

# Store extracted resume information
extracted_data = []

for category in categories:

    category_path = RESUME_DIR / category

    # Find all PDF files in the category folder
    pdf_files = list(category_path.glob("*.pdf"))

    print(f"\nProcessing category: {category}")
    print(f"PDF files found: {len(pdf_files)}")

    for pdf_file in pdf_files:

        try:
            reader = PdfReader(str(pdf_file))

            resume_text = ""

            for page in reader.pages:
                resume_text += page.extract_text() or ""

            extracted_data.append({
                "resume_id": pdf_file.stem,
                "category": category,
                "resume_filename": pdf_file.name,
                "resume_text": resume_text.strip()
            })

            print(f"Extracted: {pdf_file.name}")

        except Exception as error:
            print(f"Error reading {pdf_file.name}: {error}")

# Save extracted information into CSV
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as csvfile:

    fieldnames = [
        "resume_id",
        "category",
        "resume_filename",
        "resume_text"
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(extracted_data)

print("\nPDF extraction completed!")
print(f"Total resumes extracted: {len(extracted_data)}")
print(f"Output saved at: {OUTPUT_FILE}")
