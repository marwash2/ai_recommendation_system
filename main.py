# Project 3 - AI Recommendation System
# DecodeLabs AI Internship

# Import libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import jobs

# Show available skills
print("===================================")
print(" AI Tech Career Recommender ")
print("===================================")

print("\nEnter your skills/interests:")
print("Example: Python Machine Learning SQL\n")

# Get user input
user_input = input("Your Skills: ")

#handle empty input
if user_input.strip() == "":
    print("Please enter some skills.")
    user_input = input("Your Skills: ")

# Create list of job descriptions
job_titles = list(jobs.keys())
job_skills = list(jobs.values())

# Add user input to dataset
all_data = job_skills + [user_input]

# Convert text into vectors
vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(all_data)

# Compare user profile with jobs
similarity = cosine_similarity(
    tfidf_matrix[-1],
    tfidf_matrix[:-1]
)

# Store scores
scores = similarity.flatten()

# Combine jobs with scores
job_scores = list(zip(job_titles, scores))

# Sort recommendations
job_scores = sorted(
    job_scores,
    key=lambda x: x[1],
    reverse=True
)

# Display recommendations
print("\nTop Career Recommendations:\n")

for job, score in job_scores[:3]:
    print(f"{job} ({score:.2f} match)")