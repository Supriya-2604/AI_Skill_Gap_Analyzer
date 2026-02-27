import pandas as pd

jobs = pd.read_csv("job_postings.csv")
skills = pd.read_csv("job_skills.csv")

print('jobs columns:')
print(jobs.columns)

print("\nskills columns:")
print(skills.columns)

#print(jobs.head())
#print(skills.head())