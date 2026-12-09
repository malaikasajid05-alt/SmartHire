
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Input dataset
DATA_FILE = BASE_DIR / "data" / "combined_features.csv"

# Model save location
MODEL_FILE = BASE_DIR / "artifacts" / "random_forest_model.joblib"


# Target labels
TARGET_COLUMN = "match_label"

# Columns that are not input features
NON_FEATURE_COLUMNS = ["resume_id", TARGET_COLUMN]


def prepare_features(df):
    """
    Separate numerical input features (X) and target labels (y).
    """

    X = df.drop(columns=NON_FEATURE_COLUMNS)
    y = df[TARGET_COLUMN]

    return X, y


def train_random_forest(df):
    """
    Train and evaluate a Random Forest classifier.
    """

    # Prepare input features and target labels
    X, y = prepare_features(df)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Create the Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    # Train the model
    model.fit(X_train, y_train)

    # Predict labels for the test data
    y_pred = model.predict(X_test)

    # Evaluate the model
    print("\n========== MODEL EVALUATION ==========")

    print("\nAccuracy:")
    print(round(accuracy_score(y_test, y_pred), 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=["Strong", "Moderate", "Low"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=["Strong", "Moderate", "Low"]
        )
    )

    # Train the final model using all available labelled data
    final_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    final_model.fit(X, y)

    # Store the model and its required feature columns
    model_bundle = {
        "model": final_model,
        "feature_columns": X.columns.tolist()
    }

    return model_bundle


def save_model(model_bundle):
    """
    Save the trained model to a file.
    """

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model_bundle, MODEL_FILE)

    print("\nModel saved successfully!")
    print("Location:", MODEL_FILE)


def load_model():
    """
    Load a previously saved Random Forest model.
    """

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Train the model first."
        )

    model_bundle = joblib.load(MODEL_FILE)

    print("\nModel loaded successfully!")

    return model_bundle


def predict_candidates(candidate_features, model_bundle=None):
    """
    Predict Strong, Moderate or Low for candidate feature data.
    """

    # Load the saved model if one was not provided
    if model_bundle is None:
        model_bundle = load_model()

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    # Check that all required features are present
    missing_columns = [
        column for column in feature_columns
        if column not in candidate_features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    # Arrange features in the same order used during training
    X_new = candidate_features[feature_columns]

    # Generate predictions
    predictions = model.predict(X_new)

    # Prepare prediction results
    results = pd.DataFrame({
        "predicted_label": predictions
    })

    # Include resume IDs if they are available
    if "resume_id" in candidate_features.columns:
        results.insert(
            0,
            "resume_id",
            candidate_features["resume_id"].values
        )

    return results


def main():

    # Load the combined feature dataset
    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Train and evaluate Random Forest
    model_bundle = train_random_forest(df)

    # Save the trained model
    save_model(model_bundle)

    # Load the saved model to verify it works
    loaded_bundle = load_model()

    # Prepare a few existing records for a prediction test
    sample_features = df.drop(
        columns=[TARGET_COLUMN]
    ).head(5)

    # Generate sample predictions
    predictions = predict_candidates(
        sample_features,
        loaded_bundle
    )

    print("\n========== SAMPLE PREDICTIONS ==========")
    print(predictions)


if __name__ == "__main__":
    main()
