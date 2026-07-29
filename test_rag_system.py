"""
RAG-Based PDF Chatbot - Comprehensive Unit & Integration Test Suite
Verifies PDF parsing, recursive chunking, vector embeddings, cosine search, RAG synthesis, and REST API endpoints.
"""

import unittest
import json
import os
import uuid

import database_rag as db
from parser_rag import extract_pages_from_pdf, chunk_pdf_pages
from vector_store import VectorStore
from rag_engine import process_rag_query
from app import app

class TestRAGCoreEngine(unittest.TestCase):

    def setUp(self):
        self.vector_store = VectorStore()

    def test_chunking_logic(self):
        doc_id = "doc-test-123"
        pages = [
            {"page_number": 1, "text": "Retrieval-Augmented Generation (RAG) combines search with LLMs. Vector embeddings enable similarity search."},
            {"page_number": 2, "text": "Cosine similarity measures vector distance. Source citations provide verifiable attribution."}
        ]
        chunks = chunk_pdf_pages(doc_id, pages, chunk_size=100, chunk_overlap=20)
        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0]["doc_id"], doc_id)
        self.assertEqual(chunks[0]["page_number"], 1)

    def test_vector_store_similarity(self):
        chunks = [
            {"id": "c1", "doc_id": "d1", "page_number": 1, "text_content": "Deep Learning and Neural Networks in PyTorch."},
            {"id": "c2", "doc_id": "d1", "page_number": 2, "text_content": "Baking sourdough bread and pastries in Italian culinary arts."}
        ]
        transformed = self.vector_store.fit_transform_chunks(chunks)
        self.assertEqual(len(transformed), 2)
        self.assertIn("embedding_vector", transformed[0])

        results = self.vector_store.search_similar_chunks("neural networks pytorch", transformed, top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "c1")

class TestRAGDatabaseAndAPIIntegration(unittest.TestCase):

    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True
        db.init_db()

    def test_01_health_check(self):
        response = self.app.get('/api/health')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data["status"], "healthy")

    def test_02_seed_demo_kb(self):
        response = self.app.post('/api/v1/seed')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertIn("session_id", data)

    def test_03_get_documents_api(self):
        response = self.app.get('/api/v1/documents')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertGreater(data["count"], 0)

    def test_04_chat_query_rag_api(self):
        payload = {
            "query": "What is Retrieval-Augmented Generation?",
            "top_k": 3
        }
        response = self.app.post('/api/v1/chat/query', data=json.dumps(payload), content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])
        self.assertIn("answer", data["data"])
        self.assertGreater(len(data["data"]["citations"]), 0)

    def test_05_chat_sessions_api(self):
        response = self.app.get('/api/v1/chat/sessions')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertTrue(data["success"])

if __name__ == '__main__':
    unittest.main()
