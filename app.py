import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pdfplumber
from io import BytesIO
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="AI Skill Gap Analyzer", layout="wide")

# ------------------ CUSTOM BACKGROUND ------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #1f4037, #99f2c8);
        color: white;
    }

    h1, h2, h3, h4 {
        color: white;
    }

    .stTextArea textarea {
        background-color: #ffffff;
        color: black;
    }

    .stButton>button {
        background-color: #000000;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("AI Skill Gap Analyzer")

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    jobs = pd.read_csv("job_postings.csv")
    skills = pd.read_csv("job_skills.csv")
    jobs.columns = jobs.columns.str.strip().str.lower()
    skills.columns = skills.columns.str.strip().str.lower()
    merged = pd.merge(jobs, skills, on="job_id", how="inner")
    return merged

merged = load_data()

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ------------------ RESUME UPLOAD / USER INPUT ------------------
st.subheader("Enter your skills or upload your resume")

uploaded_file = st.file_uploader("Upload PDF Resume", type=["pdf"])

user_text = ""  # Initialize

if uploaded_file is not None:
    try:
        # Read PDF as bytes
        pdf_bytes = uploaded_file.read()
        pdf_file = BytesIO(pdf_bytes)
        resume_text = ""
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    resume_text += text
        st.success("Resume uploaded successfully!")
        st.text_area("Extracted Resume Text (for verification)", resume_text, height=200)
        user_text = resume_text
    except Exception as e:
        st.error(f" Failed to read PDF. Error: {e}")
        user_text = st.text_area(
            "Enter your skills manually (Example: Python, SQL, Machine Learning)",
            key="manual_input"
        )
else:
    # Manual input if no resume
    user_text = st.text_area(
        "Enter your skills manually (Example: Python, SQL, Machine Learning)",
        key="manual_input"
    )

# ------------------ ANALYZE BUTTON ------------------
if st.button("Analyze"):

    if user_text.strip() == "":
        st.warning("Please enter your skills.")
    else:
        st.subheader("Analyzing Your Skills...")

        sample_jobs = (
            merged[["job_id", "description"]]
            .dropna()
            .drop_duplicates()
            .head(100)
        )

        job_texts = sample_jobs["description"].tolist()
        job_embeddings = model.encode(job_texts)
        user_embedding = model.encode([user_text])
        similarities = cosine_similarity(user_embedding, job_embeddings)[0]

        top_indices = similarities.argsort()[-3:][::-1]
        st.subheader("Top 3 Matching Jobs")

        user_skills = [skill.strip().lower() for skill in user_text.split(",")]

        for idx in top_indices:
            job_id = sample_jobs.iloc[idx]["job_id"]
            score = similarities[idx] * 100

            st.markdown("---")
            job_info = merged[merged["job_id"] == job_id].iloc[0]
            job_title = job_info.get("title", "Not Available")
            company_name = job_info.get("company_name", "Unknown Company")

            st.markdown(f"## 💼 {job_title}")
            st.write(f"Company: {company_name}")
            st.write(f"Job ID: {job_id}")
            st.write(f"Match Score: {round(score, 2)} %")
            st.progress(int(score))

            job_skill_data = merged[merged["job_id"] == job_id]
            required_skills = job_skill_data["skill_abr"].dropna().unique()
            required_skills = [skill.lower() for skill in required_skills]

            matched_skills = [skill for skill in user_skills if skill in required_skills]
            missing_skills = [skill for skill in required_skills if skill not in user_skills]

            col1, col2 = st.columns(2)
            with col1:
                st.write("Required Skills")
                st.write(required_skills)
            with col2:
                st.write("Missing Skills")
                st.write(missing_skills if missing_skills else "None ")

        # ------------------ MARKET DEMAND CHART ------------------
        st.markdown("---")
        st.subheader("Top 10 Most Demanded Skill Categories")
        top_skills = merged["skill_abr"].value_counts().head(10)
        fig, ax = plt.subplots()
        top_skills.plot(kind="bar", ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)