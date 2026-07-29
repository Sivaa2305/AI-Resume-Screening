"""
AI Resume Screening System - Database Access Layer
Built with SQLite3 for fast, persistent, zero-configuration database operations.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_FILE = os.path.join(os.path.dirname(__file__), "resume_screening.db")

def get_connection():
    """Establish and return a database connection with dictionary row formatting."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables if they do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Jobs Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        department TEXT,
        location TEXT,
        job_type TEXT DEFAULT 'Full-Time',
        description TEXT NOT NULL,
        required_skills TEXT NOT NULL, -- JSON array of strings
        min_experience_years REAL DEFAULT 0,
        education_requirement TEXT DEFAULT 'Bachelor',
        weight_skills REAL DEFAULT 0.45,
        weight_experience REAL DEFAULT 0.25,
        weight_education REAL DEFAULT 0.15,
        weight_tfidf REAL DEFAULT 0.15,
        created_at TEXT NOT NULL
    );
    """)

    # Resumes Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS resumes (
        id TEXT PRIMARY KEY,
        candidate_name TEXT NOT NULL,
        email TEXT,
        phone TEXT,
        location TEXT,
        raw_text TEXT NOT NULL,
        file_name TEXT,
        parsed_skills TEXT, -- JSON array of strings
        experience_years REAL DEFAULT 0,
        education_level TEXT,
        parsed_sections TEXT, -- JSON object of extracted sections
        created_at TEXT NOT NULL
    );
    """)

    # Screening Results Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS screening_results (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL,
        resume_id TEXT NOT NULL,
        overall_score REAL NOT NULL,
        skill_score REAL NOT NULL,
        experience_score REAL NOT NULL,
        education_score REAL NOT NULL,
        tfidf_score REAL NOT NULL,
        matched_skills TEXT, -- JSON array
        missing_skills TEXT, -- JSON array
        status TEXT DEFAULT 'NEW', -- NEW, SHORTLISTED, UNDER_REVIEW, REJECTED
        notes TEXT DEFAULT '',
        screened_at TEXT NOT NULL,
        FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE,
        FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE CASCADE
    );
    """)

    conn.commit()
    conn.close()

# --- Job CRUD Operations ---

def create_job(job_data):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    cursor.execute("""
        INSERT OR REPLACE INTO jobs (id, title, department, location, job_type, description, required_skills, 
                          min_experience_years, education_requirement, weight_skills, weight_experience, 
                          weight_education, weight_tfidf, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        job_data["id"],
        job_data["title"],
        job_data.get("department", "Engineering"),
        job_data.get("location", "Remote"),
        job_data.get("job_type", "Full-Time"),
        job_data["description"],
        json.dumps(job_data.get("required_skills", [])),
        job_data.get("min_experience_years", 0),
        job_data.get("education_requirement", "Bachelor"),
        job_data.get("weight_skills", 0.45),
        job_data.get("weight_experience", 0.25),
        job_data.get("weight_education", 0.15),
        job_data.get("weight_tfidf", 0.15),
        now
    ))
    conn.commit()
    conn.close()
    return get_job_by_id(job_data["id"])

def get_jobs():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM jobs ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for r in rows:
        job = dict(r)
        job["required_skills"] = json.loads(job["required_skills"]) if job["required_skills"] else []
        result.append(job)
    return result

def get_job_by_id(job_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    job = dict(row)
    job["required_skills"] = json.loads(job["required_skills"]) if job["required_skills"] else []
    return job

def delete_job(job_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    cursor.execute("DELETE FROM screening_results WHERE job_id = ?", (job_id,))
    conn.commit()
    conn.close()
    return True

# --- Resume CRUD Operations ---

def create_resume(resume_data):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    cursor.execute("""
        INSERT OR REPLACE INTO resumes (id, candidate_name, email, phone, location, raw_text, file_name,
                            parsed_skills, experience_years, education_level, parsed_sections, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        resume_data["id"],
        resume_data["candidate_name"],
        resume_data.get("email", ""),
        resume_data.get("phone", ""),
        resume_data.get("location", ""),
        resume_data["raw_text"],
        resume_data.get("file_name", ""),
        json.dumps(resume_data.get("parsed_skills", [])),
        resume_data.get("experience_years", 0),
        resume_data.get("education_level", "Unknown"),
        json.dumps(resume_data.get("parsed_sections", {})),
        now
    ))
    conn.commit()
    conn.close()
    return get_resume_by_id(resume_data["id"])

def get_resumes():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resumes ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for r in rows:
        res = dict(r)
        res["parsed_skills"] = json.loads(res["parsed_skills"]) if res["parsed_skills"] else []
        res["parsed_sections"] = json.loads(res["parsed_sections"]) if res["parsed_sections"] else {}
        result.append(res)
    return result

def get_resume_by_id(resume_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM resumes WHERE id = ?", (resume_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    res = dict(row)
    res["parsed_skills"] = json.loads(res["parsed_skills"]) if res["parsed_skills"] else []
    res["parsed_sections"] = json.loads(res["parsed_sections"]) if res["parsed_sections"] else {}
    return res

def delete_resume(resume_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM resumes WHERE id = ?", (resume_id,))
    cursor.execute("DELETE FROM screening_results WHERE resume_id = ?", (resume_id,))
    conn.commit()
    conn.close()
    return True

def clear_resumes():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM resumes")
    cursor.execute("DELETE FROM screening_results")
    conn.commit()
    conn.close()

# --- Screening Results Operations ---

def save_screening_result(result_data):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    # Check if existing result for job + resume
    cursor.execute("SELECT id FROM screening_results WHERE job_id = ? AND resume_id = ?", 
                   (result_data["job_id"], result_data["resume_id"]))
    existing = cursor.fetchone()
    
    if existing:
        cursor.execute("""
            UPDATE screening_results
            SET overall_score = ?, skill_score = ?, experience_score = ?, education_score = ?,
                tfidf_score = ?, matched_skills = ?, missing_skills = ?, screened_at = ?
            WHERE id = ?
        """, (
            result_data["overall_score"],
            result_data["skill_score"],
            result_data["experience_score"],
            result_data["education_score"],
            result_data["tfidf_score"],
            json.dumps(result_data.get("matched_skills", [])),
            json.dumps(result_data.get("missing_skills", [])),
            now,
            existing["id"]
        ))
    else:
        cursor.execute("""
            INSERT INTO screening_results (id, job_id, resume_id, overall_score, skill_score,
                                          experience_score, education_score, tfidf_score,
                                          matched_skills, missing_skills, status, notes, screened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result_data["id"],
            result_data["job_id"],
            result_data["resume_id"],
            result_data["overall_score"],
            result_data["skill_score"],
            result_data["experience_score"],
            result_data["education_score"],
            result_data["tfidf_score"],
            json.dumps(result_data.get("matched_skills", [])),
            json.dumps(result_data.get("missing_skills", [])),
            result_data.get("status", "NEW"),
            result_data.get("notes", ""),
            now
        ))
    conn.commit()
    conn.close()

def get_screening_results_for_job(job_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT sr.*, r.candidate_name, r.email, r.phone, r.location, r.experience_years as candidate_exp,
               r.education_level as candidate_edu, r.parsed_skills as candidate_skills, r.file_name, r.raw_text
        FROM screening_results sr
        JOIN resumes r ON sr.resume_id = r.id
        WHERE sr.job_id = ?
        ORDER BY sr.overall_score DESC
    """, (job_id,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        item["matched_skills"] = json.loads(item["matched_skills"]) if item["matched_skills"] else []
        item["missing_skills"] = json.loads(item["missing_skills"]) if item["missing_skills"] else []
        item["candidate_skills"] = json.loads(item["candidate_skills"]) if item["candidate_skills"] else []
        results.append(item)
    return results

def update_screening_status(result_id, status, notes=None):
    conn = get_connection()
    cursor = conn.cursor()
    if notes is not None:
        cursor.execute("UPDATE screening_results SET status = ?, notes = ? WHERE id = ?", (status, notes, result_id))
    else:
        cursor.execute("UPDATE screening_results SET status = ? WHERE id = ?", (status, result_id))
    conn.commit()
    conn.close()
    return True

# --- Analytics Operations ---

def get_analytics_summary():
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) as cnt FROM jobs")
    total_jobs = cursor.fetchone()["cnt"]

    cursor.execute("SELECT COUNT(*) as cnt FROM resumes")
    total_resumes = cursor.fetchone()["cnt"]

    cursor.execute("SELECT COUNT(*) as cnt, AVG(overall_score) as avg_score FROM screening_results")
    res = cursor.fetchone()
    total_screenings = res["cnt"]
    avg_score = round(res["avg_score"] or 0, 1)

    cursor.execute("""
        SELECT status, COUNT(*) as cnt FROM screening_results GROUP BY status
    """)
    status_rows = cursor.fetchall()
    status_funnel = {row["status"]: row["cnt"] for row in status_rows}

    # Extract all matched skills across all screening results
    cursor.execute("SELECT matched_skills FROM screening_results")
    skills_rows = cursor.fetchall()

    skill_counts = {}
    for r in skills_rows:
        if r["matched_skills"]:
            try:
                skills_list = json.loads(r["matched_skills"])
                for s in skills_list:
                    skill_counts[s] = skill_counts.get(s, 0) + 1
            except Exception:
                pass

    top_skills = sorted([{"skill": k, "count": v} for k, v in skill_counts.items()], key=lambda x: x["count"], reverse=True)[:10]

    conn.close()

    return {
        "total_jobs": total_jobs,
        "total_resumes": total_resumes,
        "total_screenings": total_screenings,
        "avg_match_score": avg_score,
        "status_funnel": status_funnel,
        "top_matched_skills": top_skills
    }
