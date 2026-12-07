
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the pretrained model
MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embedding(text):
    """
    Convert text into a numerical embedding.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty.")

    embedding = model.encode(text)

    return embedding


def calculate_similarity(jd_text, resume_text):
    """
    Calculate semantic similarity between a job description
    and a resume using cosine similarity.
    """

    # Generate embeddings
    jd_embedding = generate_embedding(jd_text)
    resume_embedding = generate_embedding(resume_text)

    # Calculate cosine similarity
    similarity = cosine_similarity(
        [jd_embedding],
        [resume_embedding]
    )[0][0]

    return float(similarity)


if __name__ == "__main__":

    jd = """
    Looking for a Python developer with experience in
    Machine Learning, SQL and data analysis.
    """

    resume = """
    Experienced Python developer who has worked on
    machine learning projects and SQL databases.
    """

    score = calculate_similarity(jd, resume)

    print("Semantic Similarity:", round(score, 4))
    print("Similarity Percentage:", round(score * 100, 2), "%")
