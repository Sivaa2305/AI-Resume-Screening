"""
AI Resume Screening System - Comprehensive Unit & Integration Test Suite
Executes end-to-end verification of NLP matching, document parsing, database operations, and REST API endpoints.
"""

import unittest
import json
import os
import sqlite3

# Import modules to test
import database as db
import parser_service as parser
import nlp_engine as nlp
from app import app

class TestNLPAndParserEngine(unittest.TestCase):
    
    def test_extract_skills(self):
        sample_text = "Experienced Senior Software Engineer with deep expertise in Python, React, Docker, AWS, and PostgreSQL."
        skills = nlp.extract_skills(sample_text)
        self.assertIn("python", skills)
        self.assertIn("react", skills)
        self.assertIn("docker", skills)
        self.assertIn("aws", skills)

    def test_tfidf_similarity(self):
        jd_text = "Senior Python Developer with Docker, React, and Machine Learning experience."
        resume_text = "Python developer building machine learning systems with Docker and React."
        unrelated_text = "Chef with 10 years experience in Italian cuisine and baking."

        sim_high = nlp.calculate_tfidf_similarity(jd_text, resume_text)
        sim_low = nlp.calculate_tfidf_similarity(jd_text, unrelated_text)

        self.assertGreater(sim_high, sim_low)
        self.assertGreaterEqual(sim_high, 0.0)

    def test_resume_metadata_parser(self):
        sample_resume = """
Johnathan Doe
Email: john.doe@techdev.com | Phone: (555) 123-4567 | Location: San Francisco
5 years of experience building Python and React applications.
Master's Degree in Computer Science from Stanford.
        """
        meta = parser.parse_resume_metadata(sample_resume, "John_Doe_Resume.pdf")
        self.assertEqual(meta["email"], "john.doe@techdev.com")
        self.assertIn("555", meta["phone"])
        self.assertGreaterEqual(meta["experience_years"], 5.0)
        self.assertEqual(meta["education_level"], "Master's Degree")

    def test_evaluate_match_scoring(self):
        job = {
            "title": "Python Developer",
            "required_skills": ["Python", "Docker", "SQL"],
            "min_experience_years": 3.0,
            "education_requirement": "Bachelor's Degree",
            "weight_skills": 0.5,
            "weight_experience": 0.3,
            "weight_education": 0.2,
            "weight_tfidf": 0.0
        }
        perfect_resume = {
            "parsed_skills": ["Python", "Docker", "SQL", "Git"],
            "experience_years": 5.0,
            "education_level": "Bachelor's Degree",
            "raw_text": "Python Docker SQL developer with 5 years experience."
        }
        result = nlp.evaluate_match(job, perfect_resume)
        self.assertGreaterEqual(result["overall_score"], 90.0)
        self.assertEqual(len(result["missing_skills"]), 0)


class TestDatabaseAndAPIIntegration(unittest.TestCase):

    def setUp(self):
        # Setup Flask test client and initialize database
        self.app = app.test_client()
        self.app.testing = True
        db.init_db()

    def test_01_health_check(self):
        response = self.app.get('/api/health')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data["status"], "healthy")

    def test_02_seed_demo_data(self):
        response = self.app.post('/api/v1/seed')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])

    def test_03_get_jobs_api(self):
        response = self.app.get('/api/v1/jobs')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertGreater(data["count"], 0)

    def test_04_get_resumes_api(self):
        response = self.app.get('/api/v1/resumes')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertGreater(data["count"], 0)

    def test_05_screen_leaderboard_api(self):
        jobs_res = self.app.get('/api/v1/jobs')
        jobs = json.loads(jobs_res.data)["data"]
        self.assertGreater(len(jobs), 0)
        job_id = jobs[0]["id"]

        screen_res = self.app.get(f'/api/v1/screen/results/{job_id}')
        self.assertEqual(screen_res.status_code, 200)
        screen_data = json.loads(screen_res.data)
        self.assertTrue(screen_data["success"])
        self.assertGreater(len(screen_data["data"]), 0)

        # Check ranking order (descending scores)
        scores = [item["overall_score"] for item in screen_data["data"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_06_analytics_summary_api(self):
        response = self.app.get('/api/v1/analytics/summary')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertIn("total_jobs", data["data"])
        self.assertIn("total_resumes", data["data"])

    def test_07_create_and_delete_job(self):
        new_job_payload = {
            "title": "QA Test Automation Engineer",
            "department": "Quality",
            "description": "Looking for a QA engineer skilled in Python, PyTest, Selenium, and CI/CD.",
            "required_skills": ["Python", "Selenium", "CI/CD"],
            "min_experience_years": 2.0
        }
        create_res = self.app.post('/api/v1/jobs', data=json.dumps(new_job_payload), content_type='application/json')
        self.assertEqual(create_res.status_code, 201)
        created_job = json.loads(create_res.data)["data"]
        job_id = created_job["id"]

        del_res = self.app.delete(f'/api/v1/jobs/{job_id}')
        self.assertEqual(del_res.status_code, 200)

if __name__ == '__main__':
    unittest.main()
