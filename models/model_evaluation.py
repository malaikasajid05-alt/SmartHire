from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_val_score,
    train_test_split,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "combined_features.csv"
RESULTS_FILE = BASE_DIR / "data" / "evaluation_results.csv"   # rewritten on every run
SEED = 42

LABELS = ["Strong", "Moderate", "Low"]
TARGET = "match_label"          # = validated_match_label


def keyword_baseline(X):
    """Fixed rule on keyword match ratio (no tuning on test data)."""
    def rule(r):
        if r >= 0.70:
            return "Strong"
        if r >= 0.40:
            return "Moderate"
        return "Low"
    return X["keyword_match_ratio"].apply(rule)


def semantic_baseline(X_train, y_train, X_test):
    """Cutoffs = midpoints between class mean similarity, learned on TRAIN only."""
    m = X_train["semantic_similarity"].groupby(y_train).mean()
    low_mod = (m["Low"] + m["Moderate"]) / 2
    mod_strong = (m["Moderate"] + m["Strong"]) / 2

    def rule(s):
        if s >= mod_strong:
            return "Strong"
        if s >= low_mod:
            return "Moderate"
        return "Low"
    return X_test["semantic_similarity"].apply(rule)


def report(name, y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    print(f"\n===== {name} =====")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred; Strong, Moderate, Low):")
    print(confusion_matrix(y_true, y_pred, labels=LABELS))
    return {"model": name,
            "accuracy": round(accuracy_score(y_true, y_pred), 3),
            "precision": round(p, 3),
            "recall": round(r, 3), "weighted_f1": round(f1, 3)}


def new_forest():
    return RandomForestClassifier(
        n_estimators=100, random_state=SEED, class_weight="balanced"
    )


def main():
    df = pd.read_csv(DATA_FILE)

    # resume_id and the target are never features
    X = df.drop(columns=["resume_id", TARGET])
    y = df[TARGET]
    print("Features used:", X.columns.tolist())

    # Same split as random_forest.py so results are comparable
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    print("Train rows:", len(X_train), "| Test rows:", len(X_test))

    results = []
    results.append(report("Keyword baseline", y_test, keyword_baseline(X_test)))
    results.append(report("Semantic matching", y_test,
                          semantic_baseline(X_train, y_train, X_test)))

    rf = new_forest()
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results.append(report("Random Forest (combined)", y_test, rf_pred))

    comparison = pd.DataFrame(results)
    print("\n===== COMPARISON (single 70/30 split) =====")
    print(comparison.to_string(index=False))

    # Always regenerate the results file so it can never go stale
    comparison.to_csv(RESULTS_FILE, index=False)
    print("Results written to:", RESULTS_FILE)

    # Cross-validation: a steadier estimate than one 9-row test set
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=SEED)
    scores = cross_val_score(new_forest(), X, y, cv=cv, scoring="f1_weighted")
    print(f"\nCross-validated weighted F1 (3-fold x 10): "
          f"{scores.mean():.3f} (+/- {scores.std():.3f})")

    # Review wrong predictions
    wrong = pd.DataFrame({
        "resume_id": df.loc[X_test.index, "resume_id"],
        "true": y_test,
        "predicted": rf_pred,
    })
    wrong = wrong[wrong["true"] != wrong["predicted"]]
    print("\nRF misclassified rows:", len(wrong))
    print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()