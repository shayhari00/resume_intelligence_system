import os, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from joblib import dump, load

MODEL_PATH = 'models/ranker.joblib'
VECT_PATH = 'models/tfidf_vectorizer.joblib'

# Expanded skill list for better matching
COMMON_SKILLS = [
    'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust', 'swift', 'kotlin',
    'machine learning', 'deep learning', 'nlp', 'computer vision', 'data science', 'statistics',
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'seaborn',
    'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch',
    'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'terraform', 'jenkins', 'git', 'github', 'gitlab',
    'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask', 'spring', 'laravel',
    'agile', 'scrum', 'devops', 'ci/cd', 'microservices', 'api', 'rest', 'graphql'
]


def compute_features(preprocessed_resume, job_description):
    # Feature 1: TF-IDF cosine similarity (resume vs job description)
    vect = None
    if os.path.exists(VECT_PATH):
        try:
            vect = load(VECT_PATH)
        except Exception:
            vect = TfidfVectorizer(max_features=2000)
    else:
        vect = TfidfVectorizer(max_features=2000)
    corpus = [preprocessed_resume, job_description]
    X = vect.fit_transform(corpus)
    res_vec = X[0].toarray()[0]
    jd_vec = X[1].toarray()[0]
    # cosine similarity
    cos_sim = np.dot(res_vec, jd_vec) / (np.linalg.norm(res_vec)+1e-9) / (np.linalg.norm(jd_vec)+1e-9)
    
    # Enhanced skill analysis with better matching
    resume_tokens = set(preprocessed_resume.split())
    job_tokens = set(job_description.lower().split())
    
    # Skills found in resume
    resume_skills = [s for s in COMMON_SKILLS if s in resume_tokens]
    # Skills required in job description
    job_skills = [s for s in COMMON_SKILLS if s in job_tokens]
    # Skills missing from resume
    missing_skills = [s for s in job_skills if s not in resume_tokens]
    
    skill_overlap = len(resume_skills)
    # Fix skill match ratio - should never exceed 100%
    skill_match_ratio = min(len(resume_skills) / max(len(job_skills), 1), 1.0) if job_skills else 0.0
    
    # Enhanced experience extraction
    years = 0
    try:
        import re
        # Look for various patterns: "5 years", "5+ years", "5+ years of experience"
        patterns = [
            r'(\d{1,2})\+?\s*years?\s*(?:of\s*experience)?',
            r'(\d{1,2})\+?\s*years?\s*in\s*',
            r'experience[:\s]*(\d{1,2})\+?\s*years?'
        ]
        for pattern in patterns:
            m = re.search(pattern, preprocessed_resume, re.IGNORECASE)
            if m:
                years = max(years, int(m.group(1)))
    except Exception:
        years = 0
    
    # Education level detection
    education_score = 0
    edu_keywords = ['bachelor', 'master', 'phd', 'doctorate', 'degree', 'university', 'college']
    if any(edu in preprocessed_resume for edu in edu_keywords):
        education_score = 1
    
    # Project/achievement indicators
    project_score = 0
    project_keywords = ['project', 'achievement', 'implemented', 'developed', 'built', 'created', 'led']
    project_count = sum(1 for keyword in project_keywords if keyword in preprocessed_resume)
    project_score = min(project_count / 3, 1)  # Normalize to 0-1
    
    # Improved keyword density analysis
    job_keywords = [word for word in job_description.lower().split() if len(word) > 3 and word not in ['with', 'and', 'the', 'for', 'are', 'you', 'will', 'have', 'this', 'that']]
    keyword_matches = sum(1 for word in job_keywords if word in preprocessed_resume)
    keyword_density = min(keyword_matches / max(len(job_keywords), 1), 1.0) if job_keywords else 0.0
    
    features = {
        'cos_sim': float(cos_sim),
        'skill_overlap': int(skill_overlap),
        'skill_match_ratio': float(skill_match_ratio),
        'missing_skills_count': len(missing_skills),
        'years_exp': int(years),
        'education_score': float(education_score),
        'project_score': float(project_score),
        'keyword_density': float(keyword_density),
        'resume_skills': resume_skills,
        'missing_skills': missing_skills
    }
    
    # save vectorizer for later (if not saved)
    try:
        dump(vect, VECT_PATH)
    except Exception:
        pass
    return features

def train_or_load_model():
    # Always create a new model for now to avoid compatibility issues
    print("Training new model with 8 features...")
    
    # create synthetic training data with enhanced features
    import numpy as np
    X = []
    y = []
    # Generate more realistic training data
    rng = np.random.RandomState(42)
    
    # Good matches (positive examples)
    for _ in range(200):
        cos_sim = rng.uniform(0.5, 0.9)  # Good textual similarity
        skill_overlap = rng.randint(3, 8)  # Multiple skills
        skill_match_ratio = rng.uniform(0.6, 1.0)  # High skill match
        missing_skills_count = rng.randint(0, 2)  # Few missing skills
        years = rng.randint(2, 10)  # Good experience
        education_score = rng.choice([0, 1], p=[0.1, 0.9])  # Usually has education
        project_score = rng.uniform(0.4, 1.0)  # Good project indicators
        keyword_density = rng.uniform(0.4, 0.8)  # Good keyword match
        X.append([cos_sim, skill_overlap, skill_match_ratio, missing_skills_count, years, education_score, project_score, keyword_density])
        y.append(1)
    
    # Poor matches (negative examples)
    for _ in range(400):
        cos_sim = rng.uniform(0.0, 0.4)  # Low textual similarity
        skill_overlap = rng.randint(0, 3)  # Few skills
        skill_match_ratio = rng.uniform(0.0, 0.5)  # Low skill match
        missing_skills_count = rng.randint(3, 10)  # Many missing skills
        years = rng.randint(0, 5)  # Limited experience
        education_score = rng.choice([0, 1], p=[0.4, 0.6])  # Mixed education
        project_score = rng.uniform(0.0, 0.4)  # Few project indicators
        keyword_density = rng.uniform(0.0, 0.3)  # Poor keyword match
        X.append([cos_sim, skill_overlap, skill_match_ratio, missing_skills_count, years, education_score, project_score, keyword_density])
        y.append(0)
    X = np.array(X); y = np.array(y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X,y)
    
    # Simple wrapper that converts dict features to array
    class ModelWrapper:
        def __init__(self, model):
            self.model = model
            self.feature_order = ['cos_sim', 'skill_overlap', 'skill_match_ratio', 'missing_skills_count', 'years_exp', 'education_score', 'project_score', 'keyword_density']
        
        def predict_proba(self, features_list):
            # Convert list of feature dicts to numpy array
            X_array = []
            for features in features_list:
                row = [features.get(key, 0) for key in self.feature_order]
                X_array.append(row)
            return self.model.predict_proba(np.array(X_array))
        
        def predict(self, features_list):
            # Convert list of feature dicts to numpy array
            X_array = []
            for features in features_list:
                row = [features.get(key, 0) for key in self.feature_order]
                X_array.append(row)
            return self.model.predict(np.array(X_array))
    
    return ModelWrapper(model)
