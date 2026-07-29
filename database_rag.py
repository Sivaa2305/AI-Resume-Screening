"""
RAG-Based PDF Chatbot - Database Layer
SQLite storage for PDF Documents, Chunks, Vector Embeddings, Chat Sessions, and Q&A Messages.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_FILE = os.path.join(os.path.dirname(__file__), "rag_chatbot.db")

def get_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables for documents, chunks, and chat history."""
    conn = get_connection()
    cursor = conn.cursor()

    # Documents Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        title TEXT NOT NULL,
        file_size INTEGER DEFAULT 0,
        total_pages INTEGER DEFAULT 0,
        total_chunks INTEGER DEFAULT 0,
        uploaded_at TEXT NOT NULL
    );
    """)

    # Chunks Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS document_chunks (
        id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        page_number INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        text_content TEXT NOT NULL,
        embedding_vector TEXT, -- JSON serialized float vector
        char_length INTEGER DEFAULT 0,
        FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
    );
    """)

    # Chat Sessions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id TEXT PRIMARY KEY,
        title TEXT DEFAULT 'New Conversation',
        created_at TEXT NOT NULL
    );
    """)

    # Chat Messages Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL, -- 'user' or 'assistant'
        content TEXT NOT NULL,
        citations TEXT, -- JSON array of citation objects
        top_k_retrieved INTEGER DEFAULT 3,
        created_at TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
    );
    """)

    conn.commit()
    conn.close()

# --- Document Operations ---

def create_document(doc_data):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    cursor.execute("""
        INSERT OR REPLACE INTO documents (id, filename, title, file_size, total_pages, total_chunks, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_data["id"],
        doc_data["filename"],
        doc_data.get("title", doc_data["filename"]),
        doc_data.get("file_size", 0),
        doc_data.get("total_pages", 0),
        doc_data.get("total_chunks", 0),
        now
    ))
    conn.commit()
    conn.close()
    return get_document_by_id(doc_data["id"])

def get_documents():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY uploaded_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_document_by_id(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def delete_document(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    cursor.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
    conn.commit()
    conn.close()
    return True

# --- Chunk Operations ---

def save_chunks(chunks_list):
    conn = get_connection()
    cursor = conn.cursor()
    for c in chunks_list:
        embedding_str = json.dumps(c.get("embedding_vector", [])) if c.get("embedding_vector") else None
        cursor.execute("""
            INSERT OR REPLACE INTO document_chunks (id, doc_id, page_number, chunk_index, text_content, embedding_vector, char_length)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            c["id"],
            c["doc_id"],
            c["page_number"],
            c["chunk_index"],
            c["text_content"],
            embedding_str,
            len(c["text_content"])
        ))
    conn.commit()
    conn.close()

def get_all_chunks():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.*, d.filename, d.title
        FROM document_chunks c
        JOIN documents d ON c.doc_id = d.id
    """)
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        if item["embedding_vector"]:
            item["embedding_vector"] = json.loads(item["embedding_vector"])
        else:
            item["embedding_vector"] = []
        results.append(item)
    return results

def get_chunks_for_document(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM document_chunks WHERE doc_id = ? ORDER BY page_number, chunk_index", (doc_id,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        if item["embedding_vector"]:
            item["embedding_vector"] = json.loads(item["embedding_vector"])
        results.append(item)
    return results

# --- Chat Operations ---

def create_chat_session(session_id, title="New Conversation"):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    cursor.execute("INSERT OR REPLACE INTO chat_sessions (id, title, created_at) VALUES (?, ?, ?)", (session_id, title, now))
    conn.commit()
    conn.close()
    return {"id": session_id, "title": title, "created_at": now}

def get_chat_sessions():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chat_sessions ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def save_chat_message(msg_data):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    citations_str = json.dumps(msg_data.get("citations", [])) if msg_data.get("citations") else None
    cursor.execute("""
        INSERT INTO chat_messages (id, session_id, role, content, citations, top_k_retrieved, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        msg_data["id"],
        msg_data["session_id"],
        msg_data["role"],
        msg_data["content"],
        citations_str,
        msg_data.get("top_k_retrieved", 3),
        now
    ))
    conn.commit()
    conn.close()

def get_chat_messages(session_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC", (session_id,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        if item["citations"]:
            item["citations"] = json.loads(item["citations"])
        else:
            item["citations"] = []
        results.append(item)
    return results
