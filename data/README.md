# Data

All data is **synthetic**: no real person's information is used.

| Folder / file | What it is | Size |
|---|---|---|
| `validated_dataset/` | 30 synthetic PDF resumes (10 each: Data Analyst, Node.js Backend, Core Python) with `labels.csv` and the labelling rubric (`labeling_rubric.txt`) | 30 PDFs |
| `ml_ready_dataset.csv` | Resume text after cleaning and anonymising (made by `models/pdf_extraction.py`) | 30 rows |
| `keyword_matching_results.csv`, `combined_features.csv` | Features for the Random Forest (made by `models/model_integration.py`) | 30 rows |
| `job_descriptions/` | The three job descriptions, taken from public Indeed Pakistan adverts (coursework use only) | 3 files |
| `test_dataset/` | A second, separate set of 30 synthetic resumes + 3 job descriptions (Java, React, AI/ML) used only for the final held-out check | 33 PDFs |
| `evaluation_results.csv` | Test-set results; rewritten each time `python models/model_evaluation.py` runs | 3 rows |

**Licence / permission:** resumes and labels were written by the project team
for this coursework, so there is no third-party data licence. Job-advert text is
used for coursework only. **Labels are the team's own rubric, not real hiring outcomes.**
