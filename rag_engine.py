"""
RAG-Based PDF Chatbot - RAG Query Engine & Synthesis Pipeline
Retrieves relevant PDF context chunks, synthesizes grounded responses, and formats source citations.
"""

import re
import os
from vector_store import VectorStore
import database_rag as db

vector_store = VectorStore()

def process_rag_query(query_text, session_id=None, top_k=3, doc_id_filter=None):
    """
    Executes end-to-end RAG Q&A Pipeline:
    1. Fetch all PDF chunks from database.
    2. Run vector similarity search against query.
    3. Synthesize grounded answer using context.
    4. Format source citations with exact page numbers and text snippets.
    """
    all_chunks = db.get_all_chunks()
    
    if doc_id_filter:
        all_chunks = [c for c in all_chunks if c["doc_id"] == doc_id_filter]

    if not all_chunks:
        return {
            "answer": "No PDF documents found in the Knowledge Base. Please upload a PDF document first to ask questions.",
            "citations": [],
            "retrieved_chunks": []
        }

    # Vector Search
    retrieved_chunks = vector_store.search_similar_chunks(query_text, all_chunks, top_k=top_k)

    if not retrieved_chunks:
        return {
            "answer": "I searched the knowledge base, but could not find relevant context to accurately answer your question.",
            "citations": [],
            "retrieved_chunks": []
        }

    # Format Citations
    citations = []
    context_blocks = []

    for i, chunk in enumerate(retrieved_chunks):
        c_num = i + 1
        citation_item = {
            "ref_id": f"[{c_num}]",
            "doc_id": chunk["doc_id"],
            "filename": chunk.get("filename", "PDF Document"),
            "page_number": chunk["page_number"],
            "chunk_id": chunk["id"],
            "similarity_score": chunk.get("similarity_score", 0.0),
            "snippet": chunk["text_content"][:250] + ("..." if len(chunk["text_content"]) > 250 else "")
        }
        citations.append(citation_item)
        context_blocks.append(f"Source [{c_num}] (File: {citation_item['filename']}, Page {chunk['page_number']}):\n{chunk['text_content']}")

    context_str = "\n\n---\n\n".join(context_blocks)

    # Synthesize Grounded Answer
    answer_text = _synthesize_answer(query_text, context_str, citations)

    return {
        "answer": answer_text,
        "citations": citations,
        "retrieved_chunks": retrieved_chunks
    }

def _synthesize_answer(query_text, context_str, citations):
    """
    RAG Synthesis Engine:
    Parses context blocks and synthesizes natural language answers 
    attributing exact source citations [1], [2], etc.
    """
    # Key concept extractor for natural synthesis
    q_words = re.findall(r'\b[a-zA-Z]{3,}\b', query_text.lower())
    relevant_sentences = []

    for cit in citations:
        ref_id = cit["ref_id"]
        snippet = cit["snippet"]
        lines = [s.strip() for s in snippet.split('\n') if len(s.strip()) > 15]

        matched = []
        for line in lines:
            if any(w in line.lower() for w in q_words if w not in ['what', 'where', 'when', 'how', 'which', 'tell', 'show', 'pdf', 'document']):
                matched.append(line)
        
        if matched:
            relevant_sentences.append(f"{' '.join(matched[:2])} {ref_id}")
        else:
            first_sentence = lines[0] if lines else snippet[:150]
            relevant_sentences.append(f"{first_sentence} {ref_id}")

    if relevant_sentences:
        synthesis = "Based on the uploaded PDF document(s):\n\n"
        for sent in relevant_sentences:
            synthesis += f"• {sent}\n\n"
        synthesis += f"Summary: The retrieved sections from **{citations[0]['filename']}** (Page {citations[0]['page_number']}) directly detail this information."
        return synthesis
    else:
        return f"According to **{citations[0]['filename']}** (Page {citations[0]['page_number']}) [{citations[0]['ref_id']}]:\n\n{citations[0]['snippet']}"
