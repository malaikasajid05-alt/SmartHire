
import pandas as pd

from models.keyword_matching import match_job_requirements

# Step 1: Load all 30 resumes
df = pd.read_csv("../data/ml_ready_dataset.csv")

# Step 2: Create an empty list to store results
results = []

# Step 3: Process each resume
for index, resume in df.iterrows():

    result = match_job_requirements(
        resume["anonymized_text"],
        resume["job_id"]
    )

    required = result["required"]
    optional = result["optional"]

    # Step 4: Store the results of this resume
    row = {
        "resume_id": resume["resume_id"],
        "job_id": resume["job_id"],
        "target_job_title": resume["target_job_title"],
        "match_label": resume["match_label"],

        "keyword_match_ratio": required["keyword_match_ratio"],
        "keyword_match_percentage": required["keyword_match_percentage"],

        "matched_keywords": ", ".join(required["matched_keywords"]),
        "missing_keywords": ", ".join(required["missing_keywords"])
    }

    # Store optional scores where available
    if optional is not None:

        row["optional_match_ratio"] = optional["keyword_match_ratio"]
        row["optional_match_percentage"] = optional["keyword_match_percentage"]

        row["optional_matched_keywords"] = ", ".join(
            optional["matched_keywords"]
        )

        row["optional_missing_keywords"] = ", ".join(
            optional["missing_keywords"]
        )

    else:
        row["optional_match_ratio"] = None
        row["optional_match_percentage"] = None
        row["optional_matched_keywords"] = None
        row["optional_missing_keywords"] = None

    results.append(row)


# Step 5: Convert results into a DataFrame
results_df = pd.DataFrame(results)

# Step 6: Save results in a CSV file
results_df.to_csv(
    "data/keyword_matching_results.csv",
    index=False
)

# Step 7: Display results
print("Total resumes processed:", len(results_df))

print("\nKeyword matching results:")
print(results_df[[
    "resume_id",
    "job_id",
    "keyword_match_percentage",
    "match_label"
]])

print("\nResults saved successfully!")
print("File: data/keyword_matching_results.csv")
