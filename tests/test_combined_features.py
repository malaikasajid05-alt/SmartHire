
import pandas as pd

from sklearn.model_selection import train_test_split


# Load the final combined dataset
df = pd.read_csv("../data/combined_features.csv")


# Separate input features and target labels
X = df.drop(columns=["resume_id", "match_label"])
y = df["match_label"]


# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Display the results
print("\nFinal Feature Dataset Shape:")
print(X.shape)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Labels:")
print(y_train.value_counts())

print("\nTesting Labels:")
print(y_test.value_counts())

print("\nFeature Columns:")
print(X.columns.tolist())

print("\nMissing Values:")
print(X.isnull().sum())
