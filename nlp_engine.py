"""
AI Resume Screening System - NLP Engine
Includes Skill Taxonomy Extraction, TF-IDF Vectorization, Cosine Similarity Calculation,
and Weighted Multi-Dimensional Matching Algorithm.
"""

import re
import math
from collections import Counter

# Try importing scikit-learn TF-IDF vectorizer, fallback to pure Python vectorizer if absent
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# --- Comprehensive Skill Taxonomy Dictionary ---
SKILL_TAXONOMY = {
    # Programming Languages
    "python": ["python", "py", "python3"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "j2ee"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", ".net"],
    "go": ["golang", "go language", "go"],
    "rust": ["rust"],
    "ruby": ["ruby", "rails", "ruby on rails"],
    "php": ["php", "laravel"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "sqlite", "pl/sql", "tsql"],
    "r": ["r language", "r programming"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "sass", "scss"],
    "swift": ["swift", "ios"],
    "kotlin": ["kotlin", "android"],

    # Web & Frontend Frameworks
    "react": ["react", "react.js", "reactjs", "react native"],
    "vue": ["vue", "vue.js", "vuejs"],
    "angular": ["angular", "angularjs"],
    "next.js": ["next.js", "nextjs"],
    "node.js": ["node", "node.js", "nodejs", "express", "express.js"],
    "tailwind": ["tailwind", "tailwindcss"],
    "bootstrap": ["bootstrap"],
    "webpack": ["webpack", "vite"],

    # Backend & Databases
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "spring boot": ["spring", "spring boot", "springboot"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch"],
    "graphql": ["graphql"],
    "rest api": ["rest", "restful", "rest api", "web apis"],

    # Cloud, DevOps & Infrastructure
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ci/cd": ["ci/cd", "jenkins", "github actions", "gitlab ci", "circleci"],
    "linux": ["linux", "bash", "shell scripting", "ubuntu"],
    "git": ["git", "github", "gitlab", "version control"],

    # AI, Data Science & Machine Learning
    "machine learning": ["machine learning", "ml", "supervised learning", "unsupervised learning"],
    "deep learning": ["deep learning", "dl", "neural networks", "cnn", "rnn"],
    "nlp": ["nlp", "natural language processing", "text mining", "spacy", "nltk"],
    "tensorflow": ["tensorflow", "tf"],
    "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "computer vision": ["computer vision", "opencv"],
    "large language models": ["llm", "llms", "large language models", "gpt", "transformers", "langchain"],

    # Software Engineering & Methodology
    "agile": ["agile", "scrum", "kanban"],
    "system design": ["system design", "microservices", "distributed systems"],
    "unit testing": ["unit testing", "jest", "pytest", "junit", "tdd"],
    "object oriented programming": ["oop", "object oriented"],
    "cybersecurity": ["cybersecurity", "infosec", "pen testing", "oauth"],

    # Soft Skills & Management
    "leadership": ["leadership", "team lead", "engineering manager"],
    "communication": ["communication", "presentation"],
    "problem solving": ["problem solving", "analytical skills"],
    "project management": ["project management", "jira", "confluence"]
}

# Mapping education levels to ordinal numeric ranks
EDUCATION_RANKS = {
    "high school / certificate": 0,
    "associate / diploma": 1,
    "bachelor's degree": 2,
    "bachelor": 2,
    "master's degree": 3,
    "master": 3,
    "doctorate / ph.d.": 4,
    "phd": 4
}

def extract_skills(text):
    """
    Extracts standardized skills present in the given text using 
    dictionary-based keyword and synonym matching.
    """
    if not text:
        return []
    
    text_lower = text.lower()
    found_skills = set()

    for canonical_skill, synonyms in SKILL_TAXONOMY.items():
        for syn in synonyms:
            # Word boundary regex search to prevent false positives (e.g. "go" inside "good")
            pattern = r'\b' + re.escape(syn) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.add(canonical_skill)
                break

    return sorted(list(found_skills))

# --- Pure Python Fallback Vectorizer ---
def _tokenize(text):
    words = re.findall(r'\b[a-zA-Z0-9+#.]+\b', text.lower())
    return [w for w in words if len(w) > 1]

def calculate_pure_tfidf_cosine_similarity(text1, text2):
    """Fallback TF-IDF Cosine Similarity without external sklearn dependency."""
    tokens1 = _tokenize(text1)
    tokens2 = _tokenize(text2)

    if not tokens1 or not tokens2:
        return 0.0

    tf1 = Counter(tokens1)
    tf2 = Counter(tokens2)

    all_words = set(tf1.keys()).union(set(tf2.keys()))
    doc_count = 2

    # IDF calculation
    idf = {}
    for word in all_words:
        df = (1 if word in tf1 else 0) + (1 if word in tf2 else 0)
        idf[word] = math.log((1 + doc_count) / (1 + df)) + 1.0

    # TF-IDF vectors
    vec1 = [tf1.get(word, 0) * idf[word] for word in all_words]
    vec2 = [tf2.get(word, 0) * idf[word] for word in all_words]

    dot_product = sum(v1 * v2 for v1, v2 in zip(vec1, vec2))
    mag1 = math.sqrt(sum(v1 ** 2 for v1 in vec1))
    mag2 = math.sqrt(sum(v2 ** 2 for v2 in vec2))

    if mag1 == 0 or mag2 == 0:
        return 0.0

    return float(dot_product / (mag1 * mag2))

def calculate_tfidf_similarity(jd_text, resume_text):
    """
    Computes text similarity score between Job Description and Resume (0.0 to 1.0).
    """
    if not jd_text or not resume_text:
        return 0.0

    if HAS_SKLEARN:
        try:
            vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform([jd_text, resume_text])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(sim)
        except Exception:
            return calculate_pure_tfidf_cosine_similarity(jd_text, resume_text)
    else:
        return calculate_pure_tfidf_cosine_similarity(jd_text, resume_text)

def evaluate_match(job, resume, custom_weights=None):
    """
    Comprehensive Screening Match Engine:
    Matches a Resume against a Job Description across 4 dimensions:
    1. Skill Overlap (0 - 100%)
    2. Experience Years Ratio (0 - 100%)
    3. Education Rank Match (0 - 100%)
    4. Text TF-IDF Semantic Relevance (0 - 100%)
    
    Returns composite overall match score and breakdown details.
    """
    # 1. Weights Setup
    if custom_weights:
        w_skill = custom_weights.get("skills", job.get("weight_skills", 0.45))
        w_exp = custom_weights.get("experience", job.get("weight_experience", 0.25))
        w_edu = custom_weights.get("education", job.get("weight_education", 0.15))
        w_tfidf = custom_weights.get("tfidf", job.get("weight_tfidf", 0.15))
    else:
        w_skill = job.get("weight_skills", 0.45)
        w_exp = job.get("weight_experience", 0.25)
        w_edu = job.get("weight_education", 0.15)
        w_tfidf = job.get("weight_tfidf", 0.15)

    # Normalize weights sum to 1.0
    weight_sum = w_skill + w_exp + w_edu + w_tfidf
    if weight_sum > 0:
        w_skill /= weight_sum
        w_exp /= weight_sum
        w_edu /= weight_sum
        w_tfidf /= weight_sum

    # 2. Skill Score Calculation
    required_skills = job.get("required_skills", [])
    if isinstance(required_skills, str):
        import json
        required_skills = json.loads(required_skills)
    
    if not required_skills:
        # Extract skills from job description text if not explicitly provided
        required_skills = extract_skills(job.get("description", ""))

    candidate_skills = resume.get("parsed_skills", [])
    if isinstance(candidate_skills, str):
        import json
        candidate_skills = json.loads(candidate_skills)

    if not candidate_skills:
        candidate_skills = extract_skills(resume.get("raw_text", ""))

    req_skills_lower = [s.lower() for s in required_skills]
    cand_skills_lower = [s.lower() for s in candidate_skills]

    matched_skills = [s for s in required_skills if s.lower() in cand_skills_lower]
    missing_skills = [s for s in required_skills if s.lower() not in cand_skills_lower]

    if required_skills:
        skill_score = (len(matched_skills) / len(required_skills)) * 100.0
    else:
        skill_score = 100.0 if candidate_skills else 50.0

    # 3. Experience Score Calculation
    req_exp = float(job.get("min_experience_years", 0))
    cand_exp = float(resume.get("experience_years", 0))

    if req_exp == 0:
        exp_score = 100.0
    elif cand_exp >= req_exp:
        # Full score + slight bonus for senior experience up to 100
        exp_score = 100.0
    else:
        exp_score = (cand_exp / req_exp) * 100.0

    # 4. Education Score Calculation
    req_edu_str = str(job.get("education_requirement", "Bachelor")).lower()
    cand_edu_str = str(resume.get("education_level", "Unknown")).lower()

    req_rank = 2  # Default bachelor rank
    for edu_key, rank_val in EDUCATION_RANKS.items():
        if edu_key in req_edu_str:
            req_rank = rank_val
            break

    cand_rank = 1  # Default diploma
    for edu_key, rank_val in EDUCATION_RANKS.items():
        if edu_key in cand_edu_str:
            cand_rank = rank_val
            break

    if cand_rank >= req_rank:
        edu_score = 100.0
    else:
        edu_score = max(50.0, (cand_rank / max(1, req_rank)) * 100.0)

    # 5. TF-IDF Semantic Score Calculation
    jd_full_text = f"{job.get('title', '')} {' '.join(required_skills)} {job.get('description', '')}"
    res_full_text = resume.get("raw_text", "")
    
    raw_sim = calculate_tfidf_similarity(jd_full_text, res_full_text)
    # Scale cosine similarity (typically 0.1 to 0.7 for document text) to a 0-100 score
    tfidf_score = min(100.0, raw_sim * 150.0)

    # 6. Composite Overall Score
    overall_score = (
        (w_skill * skill_score) +
        (w_exp * exp_score) +
        (w_edu * edu_score) +
        (w_tfidf * tfidf_score)
    )

    # Round all scores to 1 decimal place
    overall_score = round(min(100.0, max(0.0, overall_score)), 1)
    skill_score = round(min(100.0, max(0.0, skill_score)), 1)
    exp_score = round(min(100.0, max(0.0, exp_score)), 1)
    edu_score = round(min(100.0, max(0.0, edu_score)), 1)
    tfidf_score = round(min(100.0, max(0.0, tfidf_score)), 1)

    # Generate constructive feedback summary
    feedback_points = []
    if overall_score >= 80:
        feedback_points.append("Strong candidate match with high skill and experience overlap.")
    elif overall_score >= 60:
        feedback_points.append("Moderate candidate match. Candidate meets several key qualifications.")
    else:
        feedback_points.append("Low qualification overlap for this position.")

    if missing_skills:
        feedback_points.append(f"Missing key required skills: {', '.join(missing_skills[:4])}.")
    if cand_exp < req_exp:
        feedback_points.append(f"Candidate experience ({cand_exp} yrs) is below requested {req_exp} yrs.")

    return {
        "overall_score": overall_score,
        "skill_score": skill_score,
        "experience_score": exp_score,
        "education_score": edu_score,
        "tfidf_score": tfidf_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "feedback": " ".join(feedback_points)
    }
