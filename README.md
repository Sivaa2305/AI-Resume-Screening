<<<<<<< HEAD
# ⚡ Enterprise AI Platform: RAG PDF Chatbot & Resume Screening System

A production-grade, full-stack Enterprise AI platform featuring two core modules:
1. **RAG-Based PDF Chatbot**: Upload PDFs and ask questions using a high-performance vector database, cosine similarity search, and interactive source citations.
2. **AI Resume Screening System**: Parse, match, and rank candidate resumes against job descriptions using NLP, skill taxonomy matching, TF-IDF vectorization, and customizable weighted scoring algorithms.

---

## 🌟 RAG PDF Chatbot Capabilities

- **PDF Ingestion & Recursive Chunking**: Extracts text page-by-page from `.pdf` documents and splits them into semantically coherent passages with character overlap.
- **Vector Space Embedding & Cosine Search**: Generates sparse/dense vector embeddings and computes vector similarity scores for $k$-nearest neighbor context retrieval.
- **Grounded Answer Synthesis & Citations**: Synthesizes answers strictly using retrieved context blocks and attributes exact source citations (PDF filename, page number, chunk ID, match %).
- **Interactive Citation Inspector**: Click any citation badge (`[1] Document.pdf (Page 1)`) in the chat UI to open a live modal displaying the raw source text passage.
- **Dynamic Parameter Controls**: Top-$K$ retrieval limit slider (1 to 10 chunks) and similarity threshold slider (0% to 50%).

---

## 🌟 AI Resume Screening Capabilities

- **Multi-Format Resume Processing**: Parses `.pdf`, `.docx`, and `.txt` candidate resumes.
- **Entity & Metadata Extractor**: Candidate Name, Email, Phone, Location, Experience Years, Education Level, and Section splitting.
- **Comprehensive Skill Taxonomy**: 200+ technology, AI/ML, data science, and soft skills with synonym normalization.
- **Multi-Dimensional Weighted Score Algorithm**:
  $$\text{Score} = w_{\text{skill}} \cdot S_{\text{skill}} + w_{\text{exp}} \cdot S_{\text{exp}} + w_{\text{edu}} \cdot S_{\text{edu}} + w_{\text{tfidf}} \cdot S_{\text{tfidf}}$$
- **Leaderboard & Weight Tuning Simulator**: Rank candidate cards, view matched vs missing skills, update review status (`SHORTLISTED`, `UNDER_REVIEW`, `REJECTED`), and export CSV reports.

---

## 📁 System Architecture & Directory Structure

```
proj/
├── app.py                     # Unified Flask REST API & Web Application Server
├── database_rag.py            # SQLite storage for PDF documents, chunks, vectors, chat history
├── parser_rag.py              # PDF extraction & Recursive Character Text Chunking engine
├── vector_store.py            # Vector Indexing & Cosine Similarity Nearest Neighbor Search Engine
├── rag_engine.py              # RAG Query Synthesis & Source Citation Pipeline
├── seed_rag_data.py           # Demo Knowledge Base Seeder
├── test_rag_system.py         # Test Suite for RAG PDF Chatbot
├── database.py                # SQLite storage for jobs, resumes, screening rankings
├── nlp_engine.py              # Skill Taxonomy, TF-IDF Vectorizer & Resume Matcher
├── parser_service.py          # PDF, DOCX, TXT resume parser
├── seed_data.py               # Demo Resume & Job Seeder
├── test_system.py             # Test Suite for Resume Screener
├── Dockerfile                 # Production Dockerfile container build
├── docker-compose.yml         # Container orchestration setup
├── swagger.json               # OpenAPI / REST API Specifications
├── static/
│   ├── css/
│   │   └── styles.css         # Glassmorphism design system with Light/Dark modes
│   └── js/
│       └── app.js             # Interactive Chat UI, Citation Drawer, Parameter Sliders
└── templates/
    └── index.html             # Unified Web Application Single Page View
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.7+ (or Docker)

### 1. Installation

```bash
py -m pip install flask pypdf python-docx scikit-learn numpy
```

### 2. Run the Application Server

```bash
py app.py
```

Open your web browser and navigate to:
👉 **`http://localhost:5000`**

Click **"🌱 Seed Demo Knowledge Base"** to load the pre-chunked RAG Technical Architecture guide and test Q&A out of the box!

---

## 🧪 Running Unit & Integration Tests

Run the test suites to verify PDF chunking, vector search, RAG synthesis, resume matching, database operations, and REST API endpoints:

```bash
# Test RAG PDF Chatbot
py test_rag_system.py

# Test AI Resume Screener
py test_system.py
```

All 18 unit & integration tests should pass cleanly (`OK`).

---

## 🐳 Docker Deployment

### Run with Docker

```bash
docker build -t enterprise-rag-platform .
docker run -p 5000:5000 enterprise-rag-platform
```

### Run with Docker Compose

```bash
docker-compose up -d
```

---

## 🔌 REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status and NLP package availability |
| `POST` | `/api/v1/documents/upload` | Upload & chunk PDF document |
| `GET` | `/api/v1/documents` | List stored PDF documents in Knowledge Base |
| `POST` | `/api/v1/chat/query` | RAG Query endpoint (returns answer + citations) |
| `GET` | `/api/v1/chat/sessions` | List chat session history |
| `GET` | `/api/v1/jobs` | Retrieve all job descriptions |
| `POST` | `/api/v1/resumes/upload` | Upload candidate resumes (PDF, DOCX, TXT) |
| `POST` | `/api/v1/screen` | Execute screening match with custom weights |
| `POST` | `/api/v1/seed` | Seed demo PDF knowledge base & sample jobs |

View full OpenAPI specs at `http://localhost:5000/api-docs`.

---

## 📄 License
MIT License - Enterprise RAG Architecture & AI Talent Screening Platform.
=======
# AI-Resume-Screening-
>>>>>>> db6f5820dd8f9643c5b8d1b9654a80415a19766a
