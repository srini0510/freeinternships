# AI-Based Project Topic Recommendation System
# Using NLP, TF-IDF and Cosine Similarity

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ProjectTopicRecommender:

    def __init__(self):
        self.topics_df = self.load_topics()
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000
        )
        self.topic_vectors = self.create_topic_vectors()

    # ------------------------------------------------
    # 1. Load project topic dataset
    # ------------------------------------------------
    def load_topics(self):

        data = {
            'topic_id': [
                'T001', 'T002', 'T003', 'T004', 'T005',
                'T006', 'T007', 'T008', 'T009', 'T010',
                'T011', 'T012'
            ],

            'title': [
                'AI Chatbot for Healthcare Support',
                'Predictive Maintenance Using Machine Learning',
                'Real Time Object Detection System',
                'Fraud Detection in Financial Transactions',
                'Sentiment Analysis on Social Media',
                'Smart Agriculture Using IoT and AI',
                'Disease Prediction Using Machine Learning',
                'E Commerce Recommendation System',
                'NLP Customer Support Chatbot',
                'Energy Consumption Prediction',
                'Student Performance Prediction System',
                'Cybersecurity Threat Detection'
            ],

            'domain': [
                'Healthcare',
                'Industrial',
                'Computer Vision',
                'Finance',
                'Social Media',
                'Agriculture',
                'Healthcare',
                'E Commerce',
                'Customer Service',
                'Energy',
                'Education',
                'Cybersecurity'
            ],

            'tech_stack': [
                'Python NLP Machine Learning Chatbot',
                'Python Machine Learning Pandas Prediction',
                'Python OpenCV TensorFlow YOLO Computer Vision',
                'Python Machine Learning Finance Fraud Detection',
                'Python NLP NLTK Sentiment Analysis',
                'Python IoT Machine Learning Agriculture',
                'Python Machine Learning Healthcare Prediction',
                'Python Recommendation Django Machine Learning',
                'Python NLP Transformers Chatbot',
                'Python Time Series Forecasting',
                'Python Machine Learning Data Analysis',
                'Python Cybersecurity Machine Learning'
            ],

            'difficulty': [
                'Beginner', 'Advanced', 'Advanced', 'Intermediate',
                'Beginner', 'Intermediate', 'Advanced',
                'Intermediate', 'Beginner', 'Intermediate',
                'Beginner', 'Advanced'
            ],

            'duration': [
                '3 weeks', '6 weeks', '8 weeks', '4 weeks',
                '3 weeks', '6 weeks', '8 weeks', '4 weeks',
                '3 weeks', '6 weeks', '3 weeks', '8 weeks'
            ]
        }

        df = pd.DataFrame(data)

        # Combine topic details for NLP processing
        df['combined_text'] = (
            df['title'] + ' ' +
            df['domain'] + ' ' +
            df['tech_stack']
        )

        # Preprocess project descriptions
        df['clean_text'] = df['combined_text'].apply(
            self.preprocess_text
        )

        return df

    # ------------------------------------------------
    # 2. Text preprocessing
    # ------------------------------------------------
    def preprocess_text(self, text):

        text = text.lower()

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)

        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    # ------------------------------------------------
    # 3. Create TF-IDF vectors
    # ------------------------------------------------
    def create_topic_vectors(self):

        return self.vectorizer.fit_transform(
            self.topics_df['clean_text']
        )

    # ------------------------------------------------
    # 4. Recommend projects based on student profile
    # ------------------------------------------------
    def recommend_projects(
        self,
        interests,
        skills,
        career_goal,
        experience_level,
        top_n=5
    ):

        # Combine student profile
        profile_text = (
            interests + ' ' +
            skills + ' ' +
            career_goal + ' ' +
            experience_level
        )

        # Preprocess profile
        clean_profile = self.preprocess_text(profile_text)

        # Convert student profile into TF-IDF vector
        student_vector = self.vectorizer.transform(
            [clean_profile]
        )

        # Calculate cosine similarity
        similarities = cosine_similarity(
            student_vector,
            self.topic_vectors
        )[0]

        # Get top matching topics
        top_indices = np.argsort(similarities)[::-1][:top_n]

        recommendations = []

        for idx in top_indices:

            topic = self.topics_df.iloc[idx]

            recommendations.append({
                'Topic ID': topic['topic_id'],
                'Project Title': topic['title'],
                'Domain': topic['domain'],
                'Difficulty': topic['difficulty'],
                'Duration': topic['duration'],
                'Technology': topic['tech_stack'],
                'Match Score': round(similarities[idx] * 100, 2)
            })

        return recommendations

    # ------------------------------------------------
    # 5. Filter projects by difficulty
    # ------------------------------------------------
    def filter_by_difficulty(self, difficulty):

        result = self.topics_df[
            self.topics_df['difficulty'].str.lower()
            == difficulty.lower()
        ]

        return result[['title', 'domain', 'difficulty', 'duration']]

    # ------------------------------------------------
    # 6. Filter projects by domain
    # ------------------------------------------------
    def filter_by_domain(self, domain):

        result = self.topics_df[
            self.topics_df['domain'].str.lower()
            == domain.lower()
        ]

        return result[['title', 'domain', 'difficulty', 'duration']]

    # ------------------------------------------------
    # 7. Display all available project topics
    # ------------------------------------------------
    def display_all_topics(self):

        return self.topics_df[
            ['topic_id', 'title', 'domain', 'difficulty', 'duration']
        ]


# ====================================================
# MAIN PROGRAM
# ====================================================

# Create recommendation system object
recommender = ProjectTopicRecommender()

print("=" * 65)
print("       AI PROJECT TOPIC RECOMMENDATION SYSTEM")
print("=" * 65)

# Get student information
interests = input("\nEnter your interests: ")
skills = input("Enter your technical skills: ")
career_goal = input("Enter your career goal: ")
experience_level = input("Enter your experience level (Beginner/Intermediate/Advanced): ")

# Generate project recommendations
recommendations = recommender.recommend_projects(
    interests=interests,
    skills=skills,
    career_goal=career_goal,
    experience_level=experience_level,
    top_n=5
)

# Display recommendations
print("\n" + "=" * 65)
print("             TOP PROJECT RECOMMENDATIONS")
print("=" * 65)

for i, rec in enumerate(recommendations, 1):

    print(f"\nRecommendation {i}")
    print("-" * 50)

    print("Project ID       :", rec['Topic ID'])
    print("Project Title    :", rec['Project Title'])
    print("Domain           :", rec['Domain'])
    print("Difficulty        :", rec['Difficulty'])
    print("Duration         :", rec['Duration'])
    print("Technology Stack  :", rec['Technology'])
    print("Match Score      :", str(rec['Match Score']) + "%")


# ====================================================
# FILTERING OPTIONS
# ====================================================

print("\n\n" + "=" * 65)
print("             FILTER PROJECTS")
print("=" * 65)

print("\nAvailable Difficulty Levels:")
print("Beginner | Intermediate | Advanced")

difficulty = input("\nEnter difficulty to filter (or type skip): ")

if difficulty.lower() != 'skip':

    filtered_projects = recommender.filter_by_difficulty(
        difficulty
    )

    print("\nProjects matching difficulty:", difficulty)
    print(filtered_projects.to_string(index=False))


print("\nAvailable Domains:")
print("Healthcare, Industrial, Computer Vision, Finance,")
print("Social Media, Agriculture, E Commerce, Energy,")
print("Education, Cybersecurity, Customer Service")

domain = input("\nEnter domain to filter (or type skip): ")

if domain.lower() != 'skip':

    filtered_domain = recommender.filter_by_domain(domain)

    print("\nProjects matching domain:", domain)
    print(filtered_domain.to_string(index=False))


# ====================================================
# DISPLAY COMPLETE DATASET
# ====================================================

print("\n\n" + "=" * 65)
print("             AVAILABLE PROJECT TOPICS")
print("=" * 65)

print(recommender.display_all_topics().to_string(index=False))

print("\nRecommendation System Completed Successfully!")