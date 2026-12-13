<div align="center">

# 💼 SmartHire

### AI-based bulk resume screening and candidate ranking for IT recruiters

<br/>

[![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Sentence Transformers](https://img.shields.io/badge/MiniLM_Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Tests](https://img.shields.io/badge/Tests-18_passing-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](#-testing)

<br/>

*A recruiter gives SmartHire one job description and many PDF resumes. SmartHire ranks the candidates from best fit to weakest, labels each one **Strong**, **Moderate** or **Low**, and shows which skills are present or missing, with evidence lines taken from the resume. **The recruiter always makes the final decision.***

<br/>

**CS-451 Artificial Intelligence · Final Semester Project · Track B (Product Development)**
<br/>
Department of Software Engineering, International Islamic University Islamabad · Supervisor: Dr. Ahmad Mustafa

<br/>

---

</div>
<div>

<h2>📸 Screenshots</h2>

<table>
  <tr>
    <th align="center">New Screening</th>
    <th align="center">Ranked Results</th>
    <th align="center">Shortlist</th>
  </tr>
  <tr>
    <td width="33.33%">
      <img src="https://github.com/user-attachments/assets/0ac43452-2d50-4708-8a12-c5f5165e28b1" width="100%" alt="New Screening">
    </td>
    <td width="33.33%">
      <img src="https://github.com/user-attachments/assets/73d03c70-df40-4319-b39e-ebce03657129" width="100%" alt="Ranked Results">
    </td>
    <td width="33.33%">
      <img src="https://github.com/user-attachments/assets/f58b1ee5-c97c-4f9a-8938-6e65c91d5148" width="100%" alt="Shortlist">
    </td>
  </tr>
</table>

  
*Shown for the AI/ML Engineer job. A fourth screen (candidate details) opens from **View details**.*

</div>

<br/>

---

## 🎯 &nbsp; Problem and Track

| | |
|:--|:--|
| **Problem** | One job advert can attract hundreds of resumes. Reading each one is slow and tiring, and later resumes get less attention than earlier ones. |
| **Track** | **B: Product Development** (a working app for a named user, with a measured evaluation) |
| **Named user** | A recruiter or hiring manager for IT roles. No machine-learning knowledge needed. |
| **Course techniques combined** | Keyword / rule-based matching · sentence embeddings (semantic similarity) · Random Forest classifier (evaluated offline) |
| **Deployment link** | _To be added once hosted_ (currently runs locally with `streamlit run app.py`) |
| **Demo video / report** | _To be added_ (`reports/`) |

<br/>

---

## 🚀 &nbsp; Features

- Upload **many text-based PDF resumes** at once and rank them against one job description
- **17 job options** (3 with saved descriptions: Data Analyst, Node.js Backend, Core Python; plus 14 more IT roles) and a **Custom IT job description** box
- Shows **matched, missing and "nice to have" skills**, plus resume lines as evidence
- **Experience and education check** against what the job description asks for
- **Shortlist** candidates and **download CSV** files (full ranking, shortlist)
- Handles bad input: blank, scanned, corrupted or very short PDFs are skipped and listed with a reason; the Rank button needs a job description and at least one readable resume
- No personal data stored: uploaded files are processed in memory and cleared when the page closes

<br/>

---

## 🧠 &nbsp; How It Works

```
PDF resumes ──► text extraction (pypdf)
Job description ─► skills + requirements parsed (required / preferred / core skill)
                         │
        ┌────────────────┼──────────────────┐
        ▼                ▼                  ▼
 Technical skill     Soft skill        Semantic similarity
 coverage (weighted) match             (MiniLM embeddings, cosine)
        └────────────────┼──────────────────┘
                         ▼
   Ranking score = 70% technical + 5% soft + 25% semantic
   (70% / 30% when the job lists no soft skills)
                         ▼
   Label from technical coverage: ≥ 75 Strong · 40–74 Moderate · < 40 Low
   + safety checks (core skill missing, experience not met, only "basic/learning" skills)
```

> The **live app uses this rule-based pipeline for every job.** The **Random Forest**
> (trained on 30 labelled resumes for the first 3 jobs) is part of the offline
> comparison in `models/` and is **not** used by the app.

<br/>

---

## 🛠️ &nbsp; Tech Stack

<div align="center">

| Technology | Purpose |
|:----------:|:-------:|
| Python 3.10+ | Core language |
| Streamlit | Web app and deployment |
| pypdf | Reading PDF resumes |
| sentence-transformers (`all-MiniLM-L6-v2`) | Semantic similarity (pre-trained, Apache-2.0) |
| scikit-learn | Random Forest, metrics, cross-validation |
| pandas · NumPy · joblib · matplotlib | Data, saved model, charts |
| pytest | Unit tests |

</div>

<br/>

---

## 📂 &nbsp; Project Structure

```
SmartHire/
├── app.py                      # Streamlit app (4 screens)
├── requirements.txt
├── src/                        # skills dictionary, resume analysis
├── preprocessing/              # PDF reading, job-description parsing
├── models/                     # keyword matching, embeddings, features,
│                               # Random Forest, model_evaluation.py
├── utils/                      # prediction_service.py, requirement_parser.py
├── evaluation/                 # run_custom_evaluation.py + results/
├── artifacts/                  # saved Random Forest (random_forest_model.joblib)
├── data/                       # synthetic resumes, labels, features (see data/README.md)
├── tests/                      # pytest unit tests
├── scripts/                    # data cleaning / quality checks
├── docs/screenshots/           # images used in this README
└── reports/                    # final report, user guide, slides, demo video
```

<br/>

---

## ⚙️ &nbsp; Getting Started

**Prerequisites:** Python 3.10 or newer and an internet connection for the first run (the embedding model, about 90 MB, downloads once).

```bash
# 1. Get the code
git clone <repository-url>
cd SmartHire

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 3. Install packages
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

🌐 The app opens at `http://localhost:8501`. The first start can take about a minute while the AI model loads.

**Try it quickly:** choose *AI/ML Engineer*, paste the text of `data/test_dataset/JD3_AI_Machine_Learning_Engineer/JD_AI_Machine_Learning_Engineer.pdf`, upload the PDFs from the same folder, and press **Rank**.

<br/>

---

## 🗄️ &nbsp; Data

All resumes are **synthetic** (no real person's data). Two separate sets of 30 resumes were used, each labelled Strong / Moderate / Low with the team's own rubric.
Details, sources and licence notes are in [`data/README.md`](data/README.md).

| Set | Resumes | Jobs | Used for |
|:---:|:-------:|:----:|:--------:|
| `validated_dataset/` | 30 | Data Analyst, Node.js Backend, Core Python | Random Forest and baselines |
| `test_dataset/` | 30 | Java Backend, React Frontend, AI/ML | Held-out check of the live pipeline |

<br/>

---

## 🔁 &nbsp; Reproducing the Results

Random seed is **42** everywhere (data split, Random Forest, cross-validation).

```bash
# Random Forest vs baselines (single 70/30 split + 3-fold x 10 cross-validation)
python models/model_evaluation.py            # also rewrites data/evaluation_results.csv

# Train and save the Random Forest used in the comparison
python models/random_forest.py

# Held-out check of the live rule-based pipeline (30 second-set resumes)
python evaluation/run_custom_evaluation.py   # writes evaluation/results/*

# Rebuild the feature files from the PDFs (optional)
python models/pdf_extraction.py
python -m models.model_integration
```

<br/>

---

## 📊 &nbsp; Results

<div align="center">

**A. Random Forest comparison** (test set of 9 resumes, 70/30 split, seed 42)

| Model | Accuracy | Precision | Recall | Weighted F1 |
|:-----:|:--------:|:---------:|:------:|:-----------:|
| Keyword baseline | 0.556 | 0.528 | 0.556 | 0.530 |
| Semantic matching only | 0.444 | 0.417 | 0.444 | 0.429 |
| **Random Forest (combined)** | **0.778** | **0.806** | **0.778** | **0.775** |

3-fold × 10 repeated cross-validation: weighted F1 **0.966** (± 0.061). The gap to 0.775 is mostly because 9 test resumes is a tiny test set (one mistake = 11 points).

**B. Live pipeline on the second set** (30 held-out resumes, not used to tune anything)

| Job | Resumes | Correct | Accuracy |
|:---:|:-------:|:-------:|:--------:|
| Senior Java Backend Engineer | 10 | 10 | 100% |
| Frontend Engineer (React) | 10 | 8 | 80% |
| AI/ML Engineer | 10 | 10 | 100% |
| **Overall** | **30** | **28** | **93.3%** (weighted F1 0.933) |

Mean prediction time: **290 ms** per resume (median 269 ms), excluding PDF reading and model loading.

</div>

These numbers come from small, synthetic data with the team's own labels, so they show the method works on this data. They are **not proof of real-world hiring accuracy.** Error analysis is in the report.

<br/>

---

## 🧪 &nbsp; Testing

```bash
pytest
```

18 offline unit tests (no model download needed) cover: experience extraction, feature creation, keyword matching, skill extraction, label thresholds, baselines, PDF reading and end-to-end scoring with empty or poor input.

<br/>

---

## 🧾 &nbsp; Model Summary

| | |
|:--|:--|
| **Intended use** | Decision support for a first read of IT resumes. Not for automatic rejection. |
| **Training data** | 30 synthetic resumes for the Random Forest only; the live scorer uses rules and a pre-trained embedding model |
| **Metrics** | Accuracy, weighted precision / recall / F1, confusion matrix |
| **Known limits** | See below |

## ⚠️ &nbsp; Limitations

- Small, synthetic data (30 + 30 resumes); labels are the team's rubric, not real hiring results
- English, text-based PDFs only. Scanned resumes are skipped (no OCR)
- Rules can over-reward long skill lists or under-penalise a missing core skill (see the two errors in the Frontend job)
- Only 3 of the 17 jobs were checked on the held-out set; the other jobs and custom descriptions were not evaluated
- The job description is re-processed for each resume (slow for very large batches)
- Resumes with unusual layouts or non-standard wording may score lower

## 🤝 &nbsp; Responsible Use

- SmartHire **suggests**; a person decides. Always read the evidence before rejecting anyone.
- Names, gender, age and photos are **not** used for scoring. Skipped files are listed, never silently dropped.
- Resumes with long, continuous careers can score higher on experience. Check results by group before real use.
- Uploaded files are not saved, and **no API keys or personal data are in this repository.**

## 🤖 &nbsp; AI-Use Disclosure

Claude (Anthropic, Claude Sonnet 5.5) was used for: debugging help, code clean-up suggestions, the unit tests, this README, and re-drafting report and guide text from the team's own notes and results. The team reviewed and ran everything and can explain all code and text. The idea, data, labelling rubric, feature design, evaluation design and interpretation of results are the team's own.

<br/>

---

## 👩‍💻 &nbsp; Team

<div align="center">

| Member | ID | Areas led |
|:------:|:--:|:---------:|
| Malaika Sajid | 4634-FOC/BSSE/F23-C | Modelling, Application |
| Laiba Tanveer | 4655-FOC/BSSE/F23-C | Evaluation, Application |
| Muqadas Fatima | 4675-FOC/BSSE/F23-C | Data, Pipeline Testing |

*BS Software Engineering, Batch F23, Section C*

</div>
