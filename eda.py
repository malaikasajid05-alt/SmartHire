
import os
import pandas as pd
import matplotlib.pyplot as plt

# Dataset path
DATA_FILE = os.path.join("data", "ml_ready_dataset.csv")

# Check dataset
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# Load dataset
df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 1. Basic information
print("\n--- Dataset Information ---")
print(df.info())

# 2. Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 3. Category distribution
print("\n--- Resumes by Category ---")
print(df["category"].value_counts())

# 4. Match label distribution
print("\n--- Match Label Distribution ---")
print(df["match_label"].value_counts())

# 5. Resume text length
df["text_length"] = df["anonymized_text"].astype(str).apply(len)

print("\n--- Resume Text Length Statistics ---")
print(df["text_length"].describe())

# 6. Graph: Resume distribution by category
plt.figure(figsize=(8, 5))
df["category"].value_counts().plot(kind="bar")
plt.title("Number of Resumes by Category")
plt.xlabel("Resume Category")
plt.ylabel("Number of Resumes")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# 7. Graph: Match label distribution
plt.figure(figsize=(7, 5))
df["match_label"].value_counts().reindex(
    ["Strong", "Moderate", "Low"]
).plot(kind="bar")
plt.title("Distribution of Resume Match Labels")
plt.xlabel("Match Label")
plt.ylabel("Number of Resumes")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 8. Graph: Resume text length
plt.figure(figsize=(8, 5))
plt.hist(df["text_length"], bins=10)
plt.title("Distribution of Resume Text Length")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
