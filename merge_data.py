import pandas as pd

# Load data
jobs = pd.read_csv("job_postings.csv")
skills = pd.read_csv("job_skills.csv")

# Clean column names
jobs.columns = jobs.columns.str.strip().str.lower()
skills.columns = skills.columns.str.strip().str.lower()

# Merge on job_id
merged = pd.merge(jobs, skills, on="job_id", how="inner")

print("Merge successful ")
print("Total rows:", len(merged))

print("\nFirst 5 rows:")
print(merged.head())
print("\nTop 20 Most Demanded Skills:\n")

top_skills = merged["skill_abr"].value_counts().head(20)

print(top_skills)
skill_mapping = {
    "IT": "Information Technology",
    "SALE": "Sales",
    "MGMT": "Management",
    "MNFC": "Manufacturing",
    "ENG": "Engineering",
    "BD": "Business Development",
    "OTHR": "Other",
    "HCPR": "Healthcare Professional",
    "FIN": "Finance",
    "ACCT": "Accounting",
    "MRKT": "Marketing",
    "PRJM": "Project Management",
    "ADM": "Administration",
    "ANLS": "Analysis",
    "RSCH": "Research",
    "CUST": "Customer Service",
    "HR": "Human Resources",
    "DSGN": "Design",
    "LGL": "Legal",
    "CNSL": "Consulting"
}

# Convert abbreviations
top_skills_named = top_skills.rename(index=skill_mapping)

print("\nTop Skills (Full Names):\n")
print(top_skills_named)
# -----------------------------
# SKILL GAP ANALYZER
# -----------------------------

# Convert top skills to list
market_skills = list(top_skills.index)

# Example user input (later we take from website)
user_input = "IT, MGMT, FIN"

# Convert user skills to list
user_skills = [skill.strip().upper() for skill in user_input.split(",")]

print("\nUser Skills:", user_skills)

# Find missing skills
missing_skills = [skill for skill in market_skills if skill not in user_skills]

print("\nMissing High-Demand Skills:")
print(missing_skills[:10])