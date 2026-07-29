"""
RAG-Based PDF Chatbot - Demo Seed Data Module
Pre-loads sample PDF documents into the Knowledge Base for instant 1-click live testing.
"""

import uuid
import database_rag as db
from parser_rag import chunk_pdf_pages
from vector_store import VectorStore

vector_store = VectorStore()

SAMPLE_PDF_DOC = {
    "id": "doc-rag-architecture-001",
    "filename": "RAG_System_Architecture_Guide.pdf",
    "title": "Retrieval-Augmented Generation Architecture & AI Engineering Manual",
    "pages": [
        {
            "page_number": 1,
            "text": """
CHAPTER 1: INTRODUCTION TO RETRIEVAL-AUGMENTED GENERATION (RAG)

Retrieval-Augmented Generation (RAG) is an architectural pattern that combines neural retrieval systems with generative large language models (LLMs). By fetching external domain-specific knowledge from vector stores at query time, RAG mitigates model hallucinations, eliminates outdated knowledge boundaries, and ensures verifiable source attribution.

Key Components of RAG:
1. Document Ingestion Engine: Converts raw PDF, Word, or text files into structured text streams.
2. Text Chunking Service: Recursively splits document text into smaller, semantically coherent passages (typically 500 to 1000 characters) with overlapping windows to preserve contextual continuity across chunk boundaries.
3. Vector Store & Embedding Engine: Maps text chunks into high-dimensional vector space representations and performs fast Cosine Similarity nearest-neighbor searches.
            """
        },
        {
            "page_number": 2,
            "text": """
CHAPTER 2: VECTOR EMBEDDINGS & NEAREST NEIGHBOR SEARCH

Vector embeddings are numerical vector representations of text where semantically similar concepts map to nearby points in multi-dimensional space. Distance metrics such as Cosine Similarity, Dot Product, and Euclidean Distance determine document chunk relevance.

Cosine Similarity Equation:
Similarity(A, B) = (A . B) / (||A|| * ||B||)

When a user submits a natural language question, the RAG query pipeline embeds the query string and computes cosine similarity against all chunk vectors in the database. The top K highest-scoring chunks are retrieved and reranked.
            """
        },
        {
            "page_number": 3,
            "text": """
CHAPTER 3: SOURCE CITATION & CONTEXT SYNTHESIS

A critical advantage of RAG systems over standard generative AI models is verifiable source attribution. Every generated response includes explicit citations referencing the original document filename, exact page number, chunk identifier, and similarity match percentage.

Benefits of Source Citations:
- Enterprise Verification: Enables auditors, recruiters, and researchers to double-check AI answers against underlying PDF contracts, research papers, or manuals.
- Reduced Hallucinations: Confines the generative model's output strictly to facts present in the retrieved passages.
- Interactive Source Previewing: Allows users to click on citation badges to inspect source text snippets in real-time.
            """
        }
    ]
}

def seed_rag_database():
    """Seeds the database with sample PDF documents, chunks, and vector embeddings."""
    db.init_db()

    # 1. Create Document Record
    doc_payload = {
        "id": SAMPLE_PDF_DOC["id"],
        "filename": SAMPLE_PDF_DOC["filename"],
        "title": SAMPLE_PDF_DOC["title"],
        "file_size": 1024 * 45, # 45 KB
        "total_pages": len(SAMPLE_PDF_DOC["pages"]),
        "total_chunks": 0
    }
    
    # 2. Chunk Pages
    chunks = chunk_pdf_pages(
        doc_id=SAMPLE_PDF_DOC["id"],
        pages=SAMPLE_PDF_DOC["pages"],
        chunk_size=400,
        chunk_overlap=80
    )

    doc_payload["total_chunks"] = len(chunks)
    db.create_document(doc_payload)

    # 3. Vectorize and Save Chunks
    vectorized_chunks = vector_store.fit_transform_chunks(chunks)
    db.save_chunks(vectorized_chunks)

    # 4. Create Initial Chat Session
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    db.create_chat_session(session_id, title="RAG Architecture Q&A")

    return len(chunks), session_id
