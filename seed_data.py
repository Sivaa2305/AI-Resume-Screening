"""
AI Resume Screening System - Seed Data Module
Provides realistic pre-loaded Job Descriptions and Resumes for instant 1-click demonstration.
"""

import uuid
from database import create_job, create_resume, save_screening_result
from parser_service import parse_resume_metadata
from nlp_engine import extract_skills, evaluate_match

SAMPLE_JOBS = [
    {
        "id": "job-fullstack-001",
        "title": "Senior Full Stack Engineer",
        "department": "Engineering",
        "location": "San Francisco, CA (Hybrid)",
        "job_type": "Full-Time",
        "description": "We are seeking a Senior Full Stack Engineer to lead the design and development of scalable web applications. The ideal candidate has deep expertise in React, TypeScript, Node.js, Python, PostgreSQL, and cloud deployments on AWS using Docker.",
        "required_skills": ["React", "TypeScript", "Node.js", "Python", "SQL", "Docker", "AWS", "REST API", "Git"],
        "min_experience_years": 5.0,
        "education_requirement": "Bachelor's Degree",
        "weight_skills": 0.45,
        "weight_experience": 0.25,
        "weight_education": 0.15,
        "weight_tfidf": 0.15
    },
    {
        "id": "job-datascience-002",
        "title": "Lead Data Scientist & AI Specialist",
        "department": "AI Research",
        "location": "Remote",
        "job_type": "Full-Time",
        "description": "Join our AI research team to build cutting-edge Natural Language Processing and Machine Learning models. Requires strong proficiency in Python, PyTorch or TensorFlow, Deep Learning, Scikit-Learn, NLP algorithms, and SQL.",
        "required_skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch", "NLP", "Scikit-Learn", "SQL", "Pandas", "NumPy"],
        "min_experience_years": 6.0,
        "education_requirement": "Master's Degree",
        "weight_skills": 0.40,
        "weight_experience": 0.30,
        "weight_education": 0.15,
        "weight_tfidf": 0.15
    },
    {
        "id": "job-devops-003",
        "title": "DevOps & Cloud Infrastructure Lead",
        "department": "Infrastructure",
        "location": "Austin, TX",
        "job_type": "Full-Time",
        "description": "Looking for an experienced DevOps Lead to manage multi-cloud Kubernetes clusters, automated CI/CD pipelines, and infrastructure as code with Terraform. Hands-on experience with AWS, Linux, Docker, and Shell Scripting is mandatory.",
        "required_skills": ["Kubernetes", "Docker", "Terraform", "AWS", "CI/CD", "Linux", "Python", "Git", "System Design"],
        "min_experience_years": 5.0,
        "education_requirement": "Bachelor's Degree",
        "weight_skills": 0.45,
        "weight_experience": 0.25,
        "weight_education": 0.15,
        "weight_tfidf": 0.15
    }
]

SAMPLE_RESUMES = [
    {
        "file_name": "Alex_Morgan_Senior_FullStack.txt",
        "raw_text": """
Alex Morgan
Email: alex.morgan@example.com | Phone: (555) 234-5678 | Location: San Francisco, CA
LinkedIn: linkedin.com/in/alexmorgan-dev | GitHub: github.com/alexmorgan

SUMMARY:
Results-driven Senior Full Stack Engineer with over 8 years of experience designing, architecting, and building resilient web applications. Proven track record of driving technical leadership and delivering scalable SaaS systems.

TECHNICAL SKILLS:
- Languages & Frameworks: JavaScript, TypeScript, React, Node.js, Python, Django, HTML, CSS, Next.js
- Databases & Cloud: PostgreSQL, SQL, MongoDB, Redis, AWS, Docker, Git, CI/CD, REST API
- Architecture: Microservices, System Design, Unit Testing, Agile/Scrum

PROFESSIONAL EXPERIENCE:
Senior Full Stack Architect | TechNova Solutions (2021 - Present)
- Architected high-throughput microservices using Node.js, TypeScript, and React serving 2M+ active users.
- Automated CI/CD deployment pipelines on AWS using Docker containers and Terraform.
- Spearheaded database performance tuning on PostgreSQL resulting in 40% query latency reduction.

Lead Software Engineer | Apex Digital (2017 - 2021)
- Developed responsive single-page web applications with React, TypeScript, and Redux.
- Built backend REST APIs in Python (Django & Flask) integrated with Redis caching.

EDUCATION:
Master's Degree in Computer Science | Stanford University (2015 - 2017)
Bachelor's Degree in Software Engineering | UC Berkeley (2011 - 2015)
        """
    },
    {
        "file_name": "Dr_Sarah_Chen_AI_DataScientist.txt",
        "raw_text": """
Dr. Sarah Chen, Ph.D.
Email: sarah.chen@ai-research.org | Phone: (555) 876-5432 | Location: Remote
LinkedIn: linkedin.com/in/drsarahchen | Portfolio: sarahchen-ai.io

SUMMARY:
Lead AI Research Scientist and Data Scientist with 7 years of industrial and academic research experience specializing in Natural Language Processing (NLP), Deep Learning, and Large Language Models.

TECHNICAL SKILLS:
- Core AI/ML: Python, Machine Learning, Deep Learning, NLP, PyTorch, TensorFlow, Scikit-Learn, Computer Vision
- Data Science: Pandas, NumPy, SQL, R, Data Mining, Transformers, LLM, LangChain
- Infrastructure: AWS, Docker, Git, Linux, Jupyter

WORK EXPERIENCE:
Lead Machine Learning Scientist | NeuralCognition AI (2020 - Present)
- Developed state-of-the-art NLP transformers and text classification pipelines in PyTorch and Python.
- Trained multi-modal deep learning models deployed via Docker microservices on AWS GPU instances.
- Published 6 peer-reviewed papers in top AI conferences (NeurIPS, ACL).

Senior Data Scientist | Quantum Data Labs (2018 - 2020)
- Designed predictive predictive ML models using Scikit-Learn, Pandas, and SQL for customer churn analysis.
- Built automated data extraction and feature engineering pipelines.

EDUCATION:
Doctorate / Ph.D. in Artificial Intelligence | MIT (2014 - 2018)
Master's Degree in Applied Mathematics | Columbia University (2012 - 2014)
        """
    },
    {
        "file_name": "Marcus_Vance_Cloud_DevOps.txt",
        "raw_text": """
Marcus Vance
Email: marcus.vance@devops.net | Phone: (555) 345-6789 | Location: Austin, TX

PROFESSIONAL SUMMARY:
Senior Cloud & DevOps Infrastructure Lead with 6+ years of hands-on expertise building cloud-native infrastructure, managing production Kubernetes clusters, and implementing infrastructure-as-code.

TECHNICAL SKILLS:
- Cloud & DevOps: AWS, Kubernetes, Docker, Terraform, CI/CD, Jenkins, GitHub Actions
- Operating Systems & Tools: Linux, Bash, Shell Scripting, Git, Python, Go, System Design
- Monitoring & Security: Prometheus, Grafana, Cybersecurity, OAuth, Networking

WORK EXPERIENCE:
DevOps Infrastructure Lead | CloudScale Tech (2021 - Present)
- Managed production multi-region Kubernetes clusters on AWS EKS utilizing Terraform and Helm.
- Built end-to-end zero-downtime CI/CD deployment workflows reducing deployment cycle from 2 hours to 5 minutes.
- Authored custom automation and infrastructure monitoring scripts in Python and Linux Bash.

Cloud Operations Engineer | DataNexus (2019 - 2021)
- Provisioned enterprise AWS network architecture (VPC, IAM, EC2, S3, RDS) using Terraform.
- Administered Linux servers and Docker containerized applications.

EDUCATION:
Bachelor's Degree in Information Technology | University of Texas at Austin (2015 - 2019)
        """
    },
    {
        "file_name": "Carlos_Rodriguez_FullStack_Dev.txt",
        "raw_text": """
Carlos Rodriguez
Email: carlos.r@devmail.com | Phone: (555) 901-2345 | Location: Seattle, WA

SUMMARY:
Versatile Full Stack Web Developer with 6 years of experience building modern web applications using Python, Django, React, JavaScript, Docker, and SQL databases.

SKILLS:
Python, Django, JavaScript, React, HTML, CSS, Bootstrap, SQL, PostgreSQL, Docker, Git, REST API, Agile

EXPERIENCE:
Full Stack Developer | WebCraft Systems (2020 - Present)
- Developed customer portals using Django, REST API, and React frontend components.
- Integrated PostgreSQL database and containerized application stack with Docker.

Software Engineer | NextGen Solutions (2018 - 2020)
- Maintained web applications with HTML, CSS, JavaScript, and Python backend scripts.

EDUCATION:
Bachelor's Degree in Computer Science | University of Washington (2014 - 2018)
        """
    },
    {
        "file_name": "Priya_Sharma_ML_Engineer.txt",
        "raw_text": """
Priya Sharma
Email: priya.sharma@mltech.com | Phone: (555) 456-7890 | Location: San Jose, CA

SUMMARY:
Machine Learning Engineer with 5 years of experience deploying production ML models, building data pipelines, and implementing deep learning algorithms.

SKILLS:
Python, Machine Learning, Deep Learning, PyTorch, TensorFlow, Scikit-Learn, Pandas, NumPy, SQL, AWS, Git, REST API

EXPERIENCE:
Machine Learning Engineer | Visionary AI (2021 - Present)
- Built NLP recommendation engine using Python, PyTorch, and Scikit-Learn.
- Deployed ML API endpoints on AWS cloud serverless infrastructure.

Data Analyst | InfoAnalytics (2019 - 2021)
- Performed statistical modeling and data transformation with Pandas, NumPy, and SQL.

EDUCATION:
Master's Degree in Data Science | San Jose State University (2017 - 2019)
Bachelor's Degree in Computer Engineering | VTU (2013 - 2017)
        """
    },
    {
        "file_name": "Emily_Watson_Frontend_Dev.txt",
        "raw_text": """
Emily Watson
Email: emily.w@frontend.io | Location: Chicago, IL

SUMMARY:
Passionate Frontend Developer with 4 years of experience crafting intuitive user interfaces using React, TypeScript, HTML, CSS, Tailwind CSS, and Next.js.

SKILLS:
React, TypeScript, JavaScript, HTML, CSS, Tailwind, Webpack, Git, Figma, REST API

EXPERIENCE:
Frontend Developer | UI Studio (2021 - Present)
- Built interactive UI dashboards with React, TypeScript, and Tailwind CSS.
        """
    }
]

def seed_database():
    """Seeds the database with sample jobs, resumes, and initial screening results."""
    # 1. Create Jobs
    created_jobs = []
    for j_data in SAMPLE_JOBS:
        j = create_job(j_data)
        created_jobs.append(j)

    # 2. Create Resumes
    created_resumes = []
    for r_data in SAMPLE_RESUMES:
        meta = parse_resume_metadata(r_data["raw_text"], r_data["file_name"])
        skills = extract_skills(r_data["raw_text"])
        
        r_payload = {
            "id": f"res-{uuid.uuid4().hex[:8]}",
            "candidate_name": meta["candidate_name"],
            "email": meta["email"],
            "phone": meta["phone"],
            "location": meta["location"],
            "raw_text": r_data["raw_text"],
            "file_name": r_data["file_name"],
            "parsed_skills": skills,
            "experience_years": meta["experience_years"],
            "education_level": meta["education_level"],
            "parsed_sections": meta["parsed_sections"]
        }
        res = create_resume(r_payload)
        created_resumes.append(res)

    # 3. Perform Initial Screening Matches across all jobs and resumes
    total_screenings = 0
    for job in created_jobs:
        for resume in created_resumes:
            eval_res = evaluate_match(job, resume)
            
            # Initial status workflow assignment based on score thresholds
            status = "NEW"
            if eval_res["overall_score"] >= 80.0:
                status = "SHORTLISTED"
            elif eval_res["overall_score"] >= 60.0:
                status = "UNDER_REVIEW"

            result_payload = {
                "id": f"scr-{uuid.uuid4().hex[:8]}",
                "job_id": job["id"],
                "resume_id": resume["id"],
                "overall_score": eval_res["overall_score"],
                "skill_score": eval_res["skill_score"],
                "experience_score": eval_res["experience_score"],
                "education_score": eval_res["education_score"],
                "tfidf_score": eval_res["tfidf_score"],
                "matched_skills": eval_res["matched_skills"],
                "missing_skills": eval_res["missing_skills"],
                "status": status,
                "feedback": eval_res["feedback"]
            }
            save_screening_result(result_payload)
            total_screenings += 1

    return len(created_jobs), len(created_resumes), total_screenings
