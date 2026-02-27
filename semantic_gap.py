import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
jobs = pd.read_csv("job_postings.csv")
skills = pd.read_csv("job_skills.csv")

# Clean column names
jobs.columns = jobs.columns.str.strip().str.lower()
skills.columns = skills.columns.str.strip().str.lower()

# Merge jobs and skills
merged = pd.merge(jobs, skills, on="job_id", how="inner")

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Take subset for speed
sample_jobs = merged[["job_id", "description"]].dropna().drop_duplicates().head(200)

job_texts = sample_jobs["description"].tolist()

# Encode job descriptions
job_embeddings = model.encode(job_texts)

# User input
user_text = "I know Python, machine learning, SQL and data analysis"

# Encode user input
user_embedding = model.encode([user_text])

# Compute similarity
similarities = cosine_similarity(user_embedding, job_embeddings)

# Find best match
best_match_index = similarities.argmax()
best_job_id = sample_jobs.iloc[best_match_index]["job_id"]

print("\nBest Matching Job ID:", best_job_id)

# Get required skills for that job
required_skills = merged[merged["job_id"] == best_job_id]["skill_abr"].unique()

print("\nRequired Skills for Matched Job:")
print(required_skills)

# Compare with user skills
print("\nSkill Category Recommendation:")
for skill in required_skills:
    print(f"You should strengthen skills in: {skill}")
