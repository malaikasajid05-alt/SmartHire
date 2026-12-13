import pandas as pd

from models.feature_engineering import create_features
from sklearn.model_selection import train_test_split

# Load keyword matching results
df = pd.read_csv("../data/keyword_matching_results.csv")

# Generate numerical features and target labels
X, y = create_features(df)

# Display the numerical features
print("\nNumerical Features:")
print(X)

# Display target labels
print("\nTarget Labels:")
print(y)

# Display the shape of the feature dataset
print("\nFeature Dataset Shape:")
print(X.shape)

print("\nTotal Labels:")
print(len(y))

# Check feature column names
print("\nFeature Columns:")
print(X.columns.tolist())

# Check data types
print("\nFeature Data Types:")
print(X.dtypes)

# Check missing values
print("\nMissing Values:")
print(X.isnull().sum())

# Check label distribution
print("\nLabel Distribution:")
print(y.value_counts())

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Display the sizes
print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Labels:")
print(y_train.value_counts())

print("\nTesting Labels:")
print(y_test.value_counts())