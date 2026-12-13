
"""
SmartHire Held-Out Evaluation
Evaluates the LIVE custom prediction pipeline.

Run from the SmartHire project root:
python evaluation/run_custom_evaluation.py

Test data location:
data/test_dataset/

This calls:
utils.prediction_service.predict_custom_single_resume

It does not train or tune a model on the test dataset.
"""

from pathlib import Path
import sys
import time
import pandas as pd
import matplotlib.pyplot as plt

from pypdf import PdfReader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.prediction_service import predict_custom_single_resume

# CORRECTED PATH: No extra "SmartHire Test Dataset" folder
DATA = ROOT / "data" / "test_dataset"

OUT = ROOT / "evaluation" / "results"
OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TEST GROUPS
# --------------------------------------------------

GROUPS = [
    (
        "JD1_Senior_Java_Backend_Engineer",
        "JD_Senior_Java_Backend_Engineer.pdf"
    ),
    (
        "JD2_Frontend_Engineer_React",
        "JD_Frontend_Engineer_React.pdf"
    ),
    (
        "JD3_AI_Machine_Learning_Engineer",
        "JD_AI_Machine_Learning_Engineer.pdf"
    )
]


# --------------------------------------------------
# 3. GROUND-TRUTH LABELS
# --------------------------------------------------

# Transcribed from the supplied answer key.
# Strong -> Strong
# Partial -> Moderate
# Weak -> Low

LABELS = {
    "JD1_Senior_Java_Backend_Engineer": {
        "Resume_01_Ayesha_Rehman.pdf": "Strong",
        "Resume_02_Danish_Mirza.pdf": "Moderate",
        "Resume_03_Mehwish_Anwar.pdf": "Low",
        "Resume_04_Talha_Siddiqui.pdf": "Strong",
        "Resume_05_Rabia_Chaudhry.pdf": "Moderate",
        "Resume_06_Kamran_Yousaf.pdf": "Moderate",
        "Resume_07_Sidra_Butt.pdf": "Low",
        "Resume_08_Noman_Ghani.pdf": "Strong",
        "Resume_09_Areeba_Javed.pdf": "Moderate",
        "Resume_10_Faizan_Qureshi.pdf": "Low"
    },

    "JD2_Frontend_Engineer_React": {
        "Resume_01_Maryam_Aslam.pdf": "Strong",
        "Resume_02_Shahzaib_Khan.pdf": "Moderate",
        "Resume_03_Iqra_Hameed.pdf": "Strong",
        "Resume_04_Junaid_Akram.pdf": "Low",
        "Resume_05_Lubna_Saeed.pdf": "Moderate",
        "Resume_06_Waqar_Ali.pdf": "Moderate",
        "Resume_07_Nimra_Zafar.pdf": "Low",
        "Resume_08_Haris_Mehmood.pdf": "Strong",
        "Resume_09_Amna_Sheikh.pdf": "Moderate",
        "Resume_10_Daniyal_Rauf.pdf": "Low"
    },

    "JD3_AI_Machine_Learning_Engineer": {
        "Resume_01_Anum_Farooqi.pdf": "Strong",
        "Resume_02_Rehan_Abbasi.pdf": "Moderate",
        "Resume_03_Kinza_Latif.pdf": "Low",
        "Resume_04_Saad_Bukhari.pdf": "Strong",
        "Resume_05_Mahnoor_Tahir.pdf": "Moderate",
        "Resume_06_Adeel_Hussain.pdf": "Moderate",
        "Resume_07_Zoya_Mansoor.pdf": "Strong",
        "Resume_08_Taimoor_Nadeem.pdf": "Moderate",
        "Resume_09_Sumaira_Gill.pdf": "Low",
        "Resume_10_Arslan_Dar.pdf": "Low"
    }
}


ORDER = ["Strong", "Moderate", "Low"]


# --------------------------------------------------
# 4. PDF TEXT EXTRACTION
# --------------------------------------------------

def pdf_text(path):
    reader = PdfReader(str(path))

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    return text.strip()


# --------------------------------------------------
# 5. VALIDATE TEST DATA
# --------------------------------------------------

def validate_test_data():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Test data folder not found: {DATA}"
        )

    for group, jdfile in GROUPS:

        folder = DATA / group

        if not folder.exists():
            raise FileNotFoundError(
                f"Job group folder not found: {folder}"
            )

        jdpath = folder / jdfile

        if not jdpath.exists():
            raise FileNotFoundError(
                f"Job description not found: {jdpath}"
            )

        for filename in LABELS[group]:

            resume_path = folder / filename

            if not resume_path.exists():
                raise FileNotFoundError(
                    f"Resume not found: {resume_path}"
                )

    print("All three test groups and their files were found.")


# --------------------------------------------------
# 6. RUN CUSTOM PIPELINE
# --------------------------------------------------

def run_predictions():

    rows = []

    total = sum(len(labels) for labels in LABELS.values())
    count = 0

    for group, jdfile in GROUPS:

        print(f"\nProcessing: {group}")

        folder = DATA / group
        jdpath = folder / jdfile

        jd = pdf_text(jdpath)

        if len(jd) < 50:
            raise ValueError(
                f"Could not extract sufficient job description text: {jdpath}"
            )

        for filename, expected in LABELS[group].items():

            count += 1

            resume_path = folder / filename
            resume = pdf_text(resume_path)

            if len(resume) < 30:
                raise ValueError(
                    f"Could not extract sufficient resume text: {resume_path}"
                )

            started = time.perf_counter()

            # Call the actual SmartHire custom prediction function.
            result = predict_custom_single_resume(resume, jd)

            elapsed = (time.perf_counter() - started) * 1000

            if not isinstance(result, dict):
                raise TypeError(
                    f"Unexpected prediction output for {filename}: "
                    f"{type(result)}"
                )

            predicted = result.get("predicted_label")

            if predicted not in ORDER:
                raise ValueError(
                    f"Unexpected predicted label for {filename}: {predicted}"
                )

            breakdown = result.get("score_breakdown", {})

            if not isinstance(breakdown, dict):
                breakdown = {}

            rows.append({
                "job_group": group,
                "resume_file": filename,
                "expected_label": expected,
                "predicted_label": predicted,
                "correct": expected == predicted,

                "custom_score": result.get("custom_score"),

                "technical_adjusted":
                    breakdown.get("technical_adjusted"),

                "technical_skills":
                    breakdown.get("technical_skills"),

                "soft_skills":
                    breakdown.get("soft_skills"),

                "semantic_similarity":
                    breakdown.get("semantic_similarity"),

                "experience_status":
                    result.get("experience_status"),

                "education_status":
                    result.get("education_status"),

                "label_notes": "; ".join(
                    result.get("label_notes", [])
                ),

                "matched_technical_skills": "; ".join(
                    result.get("matched_technical_skills", [])
                ),

                "missing_technical_skills": "; ".join(
                    result.get("missing_technical_skills", [])
                ),

                "elapsed_ms": round(elapsed, 2)
            })

            print(
                f"[{count}/{total}] {filename} | "
                f"Expected: {expected} | "
                f"Predicted: {predicted} | "
                f"{'CORRECT' if expected == predicted else 'INCORRECT'}"
            )

    return pd.DataFrame(rows)


# --------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(df):

    summary = []

    scopes = [
        ("OVERALL", df)
    ]

    for group, _ in GROUPS:
        scopes.append(
            (group, df[df["job_group"] == group])
        )

    for scope, sub in scopes:

        y_true = sub["expected_label"]
        y_pred = sub["predicted_label"]

        precision, recall, weighted_f1, _ = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=ORDER,
                average="weighted",
                zero_division=0
            )
        )

        macro_f1 = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ORDER,
            average="macro",
            zero_division=0
        )[2]

        summary.append({
            "scope": scope,
            "samples": len(sub),
            "accuracy": accuracy_score(y_true, y_pred),
            "weighted_precision": precision,
            "weighted_recall": recall,
            "weighted_f1": weighted_f1,
            "macro_f1": macro_f1,
            "mean_prediction_ms": sub["elapsed_ms"].mean(),
            "median_prediction_ms": sub["elapsed_ms"].median()
        })

    return pd.DataFrame(summary)


# --------------------------------------------------
# 8. GENERATE CONFUSION MATRIX
# --------------------------------------------------

def generate_confusion_matrix(df):

    cm = confusion_matrix(
        df["expected_label"],
        df["predicted_label"],
        labels=ORDER
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {x}" for x in ORDER],
        columns=[f"Predicted {x}" for x in ORDER]
    )

    cm_df.to_csv(
        OUT / "confusion_matrix.csv"
    )

    plt.figure(figsize=(8, 6))

    plt.imshow(cm, interpolation="nearest")

    plt.title(
        "SmartHire Custom Pipeline - Confusion Matrix"
    )

    plt.colorbar()

    plt.xticks(range(3), ORDER)
    plt.yticks(range(3), ORDER)

    plt.xlabel("Predicted Label")
    plt.ylabel("Expected Label")

    for i in range(3):
        for j in range(3):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        OUT / "confusion_matrix.png",
        dpi=180
    )

    plt.close()


# --------------------------------------------------
# 9. SAVE ALL RESULTS
# --------------------------------------------------

def save_results(df):

    # Individual resume predictions
    df.to_csv(
        OUT / "test_predictions.csv",
        index=False
    )

    # Overall and per-job metrics
    metrics = calculate_metrics(df)

    metrics.to_csv(
        OUT / "metrics_summary.csv",
        index=False
    )

    # Classification report
    report = classification_report(
        df["expected_label"],
        df["predicted_label"],
        labels=ORDER,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUT / "classification_report.csv"
    )

    # Confusion matrix
    generate_confusion_matrix(df)

    # Incorrect predictions
    errors = df[~df["correct"]]

    errors.to_csv(
        OUT / "error_analysis.csv",
        index=False
    )

    return metrics


# --------------------------------------------------
# 10. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("SMART HIRE - HELD-OUT EVALUATION")
    print("=" * 60)

    print(f"\nProject folder: {ROOT}")
    print(f"Test dataset: {DATA}")
    print(f"Results folder: {OUT}")

    validate_test_data()

    df = run_predictions()

    if len(df) != 30:
        raise ValueError(
            f"Expected 30 predictions, but generated {len(df)}."
        )

    metrics = save_results(df)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("\nMETRICS SUMMARY:\n")

    print(
        metrics.to_string(index=False)
    )

    correct = int(df["correct"].sum())
    total = len(df)

    print(
        f"\nCorrect predictions: {correct}/{total}"
    )

    print(
        f"Accuracy: {correct / total * 100:.2f}%"
    )

    print(
        f"\nIncorrect predictions: {total - correct}"
    )

    print(
        f"\nAll evaluation files saved in:\n{OUT}"
    )


if __name__ == "__main__":
    main()
