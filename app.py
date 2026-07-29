"""
Unified Enterprise AI Server - AI Resume Screening & RAG PDF Chatbot Systems
"""

import os
import uuid
import json
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Local Modules - Resume Screening
import database as db_screen
import parser_service as parser_screen
import nlp_engine as nlp_screen
from seed_data import seed_database as seed_screening_db

# Local Modules - RAG PDF Chatbot
import database_rag as db_rag
import parser_rag
from vector_store import VectorStore
import rag_engine
from seed_rag_data import seed_rag_database

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64MB Max Upload Limit
ALLOWED_EXTENSIONS = {"pdf", "docx", "doc", "txt"}

# Initialize Databases on startup
db_screen.init_db()
db_rag.init_db()

vector_store = VectorStore()

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# --- WEB APPLICATION ROUTES ---

@app.route("/")
def index():
    """Serves the Single Page Web Application."""
    return render_template("index.html")

@app.route("/api-docs")
def api_docs():
    """Serves OpenAPI / Swagger specification."""
    docs_path = os.path.join(os.path.dirname(__file__), "swagger.json")
    if os.path.exists(docs_path):
        with open(docs_path, "r") as f:
            return jsonify(json.load(f))
    return jsonify({"message": "Enterprise AI System API Docs", "version": "1.0.0"})

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "RAG-Based PDF Chatbot & AI Resume Screening System API",
        "version": "1.0.0",
        "pypdf_available": parser_rag.HAS_PYPDF,
        "docx_available": parser_screen.HAS_DOCX,
        "sklearn_available": nlp_screen.HAS_SKLEARN
    }), 200

# ==========================================
# --- RESUME SCREENING SYSTEM ENDPOINTS ---
# ==========================================

@app.route("/api/v1/jobs", methods=["GET"])
def get_jobs():
    jobs_list = db_screen.get_jobs()
    return jsonify({"success": True, "count": len(jobs_list), "data": jobs_list})

@app.route("/api/v1/jobs", methods=["POST"])
def create_job():
    payload = request.get_json() or {}
    if not payload.get("title") or not payload.get("description"):
        return jsonify({"success": False, "error": "Title and description are required fields."}), 400

    job_id = payload.get("id") or f"job-{uuid.uuid4().hex[:8]}"
    req_skills = payload.get("required_skills", [])
    if not req_skills:
        req_skills = nlp_screen.extract_skills(payload["description"])

    job_data = {
        "id": job_id,
        "title": payload["title"],
        "department": payload.get("department", "Engineering"),
        "location": payload.get("location", "Remote"),
        "job_type": payload.get("job_type", "Full-Time"),
        "description": payload["description"],
        "required_skills": req_skills,
        "min_experience_years": float(payload.get("min_experience_years", 0)),
        "education_requirement": payload.get("education_requirement", "Bachelor's Degree"),
        "weight_skills": float(payload.get("weight_skills", 0.45)),
        "weight_experience": float(payload.get("weight_experience", 0.25)),
        "weight_education": float(payload.get("weight_education", 0.15)),
        "weight_tfidf": float(payload.get("weight_tfidf", 0.15))
    }

    job = db_screen.create_job(job_data)

    resumes = db_screen.get_resumes()
    for res in resumes:
        eval_res = nlp_screen.evaluate_match(job, res)
        db_screen.save_screening_result({
            "id": f"scr-{uuid.uuid4().hex[:8]}",
            "job_id": job["id"],
            "resume_id": res["id"],
            "overall_score": eval_res["overall_score"],
            "skill_score": eval_res["skill_score"],
            "experience_score": eval_res["experience_score"],
            "education_score": eval_res["education_score"],
            "tfidf_score": eval_res["tfidf_score"],
            "matched_skills": eval_res["matched_skills"],
            "missing_skills": eval_res["missing_skills"],
            "status": "NEW",
            "feedback": eval_res["feedback"]
        })

    return jsonify({"success": True, "data": job}), 201

@app.route("/api/v1/jobs/<job_id>", methods=["GET"])
def get_job(job_id):
    job = db_screen.get_job_by_id(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found"}), 404
    return jsonify({"success": True, "data": job})

@app.route("/api/v1/jobs/<job_id>", methods=["DELETE"])
def delete_job(job_id):
    success = db_screen.delete_job(job_id)
    return jsonify({"success": success, "message": "Job deleted successfully"})

@app.route("/api/v1/resumes/upload", methods=["POST"])
def upload_resumes():
    if "files" not in request.files and "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400

    uploaded_files = request.files.getlist("files") or [request.files.get("file")]
    processed_resumes = []

    for file_obj in uploaded_files:
        if not file_obj or file_obj.filename == "":
            continue
        
        filename = secure_filename(file_obj.filename)
        if not allowed_file(filename):
            continue

        file_bytes = file_obj.read()
        raw_text = parser_screen.extract_text_from_file(file_bytes, filename)
        
        if not raw_text or len(raw_text.strip()) < 10:
            continue

        meta = parser_screen.parse_resume_metadata(raw_text, filename)
        skills = nlp_screen.extract_skills(raw_text)

        resume_id = f"res-{uuid.uuid4().hex[:8]}"
        res_payload = {
            "id": resume_id,
            "candidate_name": meta["candidate_name"],
            "email": meta["email"],
            "phone": meta["phone"],
            "location": meta["location"],
            "raw_text": raw_text,
            "file_name": filename,
            "parsed_skills": skills,
            "experience_years": meta["experience_years"],
            "education_level": meta["education_level"],
            "parsed_sections": meta["parsed_sections"]
        }

        res = db_screen.create_resume(res_payload)
        processed_resumes.append(res)

        jobs = db_screen.get_jobs()
        for job in jobs:
            eval_res = nlp_screen.evaluate_match(job, res)
            db_screen.save_screening_result({
                "id": f"scr-{uuid.uuid4().hex[:8]}",
                "job_id": job["id"],
                "resume_id": res["id"],
                "overall_score": eval_res["overall_score"],
                "skill_score": eval_res["skill_score"],
                "experience_score": eval_res["experience_score"],
                "education_score": eval_res["education_score"],
                "tfidf_score": eval_res["tfidf_score"],
                "matched_skills": eval_res["matched_skills"],
                "missing_skills": eval_res["missing_skills"],
                "status": "NEW",
                "feedback": eval_res["feedback"]
            })

    return jsonify({"success": True, "count": len(processed_resumes), "data": processed_resumes}), 201

@app.route("/api/v1/resumes", methods=["GET"])
def get_resumes():
    resumes_list = db_screen.get_resumes()
    return jsonify({"success": True, "count": len(resumes_list), "data": resumes_list})

@app.route("/api/v1/resumes/<resume_id>", methods=["DELETE"])
def delete_resume(resume_id):
    success = db_screen.delete_resume(resume_id)
    return jsonify({"success": success, "message": "Resume deleted"})

@app.route("/api/v1/resumes/clear", methods=["POST"])
def clear_resumes():
    db_screen.clear_resumes()
    return jsonify({"success": True, "message": "All resumes and screening results cleared."})

@app.route("/api/v1/screen", methods=["POST"])
def run_screening():
    payload = request.get_json() or {}
    job_id = payload.get("job_id")
    if not job_id:
        return jsonify({"success": False, "error": "job_id is required"}), 400

    job = db_screen.get_job_by_id(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found"}), 404

    custom_weights = payload.get("weights")
    resumes = db_screen.get_resumes()
    updated_results = []

    for res in resumes:
        eval_res = nlp_screen.evaluate_match(job, res, custom_weights=custom_weights)
        scr_payload = {
            "id": f"scr-{uuid.uuid4().hex[:8]}",
            "job_id": job["id"],
            "resume_id": res["id"],
            "overall_score": eval_res["overall_score"],
            "skill_score": eval_res["skill_score"],
            "experience_score": eval_res["experience_score"],
            "education_score": eval_res["education_score"],
            "tfidf_score": eval_res["tfidf_score"],
            "matched_skills": eval_res["matched_skills"],
            "missing_skills": eval_res["missing_skills"],
            "feedback": eval_res["feedback"]
        }
        db_screen.save_screening_result(scr_payload)
        updated_results.append(scr_payload)

    ranked_results = db_screen.get_screening_results_for_job(job_id)
    return jsonify({"success": True, "count": len(ranked_results), "data": ranked_results})

@app.route("/api/v1/screen/results/<job_id>", methods=["GET"])
def get_screening_results(job_id):
    results = db_screen.get_screening_results_for_job(job_id)
    return jsonify({"success": True, "count": len(results), "data": results})

@app.route("/api/v1/screen/status/<result_id>", methods=["PATCH"])
def update_status(result_id):
    payload = request.get_json() or {}
    status = payload.get("status")
    notes = payload.get("notes")

    if not status or status not in ["NEW", "SHORTLISTED", "UNDER_REVIEW", "REJECTED"]:
        return jsonify({"success": False, "error": "Invalid status value"}), 400

    db_screen.update_screening_status(result_id, status, notes)
    return jsonify({"success": True, "message": "Candidate status updated"})

@app.route("/api/v1/analytics/summary", methods=["GET"])
def get_analytics():
    summary = db_screen.get_analytics_summary()
    return jsonify({"success": True, "data": summary})


# ==========================================
# --- RAG PDF CHATBOT SYSTEM ENDPOINTS ---
# ==========================================

@app.route("/api/v1/documents", methods=["GET"])
def get_documents():
    docs = db_rag.get_documents()
    return jsonify({"success": True, "count": len(docs), "data": docs})

@app.route("/api/v1/documents/upload", methods=["POST"])
def upload_pdf_document():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded."}), 400

    file_obj = request.files["file"]
    if not file_obj or file_obj.filename == "":
        return jsonify({"success": False, "error": "Empty file."}), 400

    filename = secure_filename(file_obj.filename)
    if not filename.lower().endswith(".pdf"):
        return jsonify({"success": False, "error": "Only PDF files are supported for RAG Chatbot."}), 400

    file_bytes = file_obj.read()
    pages = parser_rag.extract_pages_from_pdf(file_bytes, filename)
    
    if not pages:
        return jsonify({"success": False, "error": "Could not extract text from PDF document."}), 400

    doc_id = f"doc-{uuid.uuid4().hex[:8]}"
    chunks = parser_rag.chunk_pdf_pages(doc_id, pages, chunk_size=500, chunk_overlap=100)

    doc_payload = {
        "id": doc_id,
        "filename": filename,
        "title": filename,
        "file_size": len(file_bytes),
        "total_pages": len(pages),
        "total_chunks": len(chunks)
    }

    doc = db_rag.create_document(doc_payload)
    vectorized_chunks = vector_store.fit_transform_chunks(chunks)
    db_rag.save_chunks(vectorized_chunks)

    return jsonify({"success": True, "data": doc}), 201

@app.route("/api/v1/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    db_rag.delete_document(doc_id)
    return jsonify({"success": True, "message": "Document deleted from Knowledge Base."})

@app.route("/api/v1/documents/<doc_id>/chunks", methods=["GET"])
def get_document_chunks(doc_id):
    chunks = db_rag.get_chunks_for_document(doc_id)
    return jsonify({"success": True, "count": len(chunks), "data": chunks})

@app.route("/api/v1/chat/sessions", methods=["GET"])
def get_chat_sessions():
    sessions = db_rag.get_chat_sessions()
    return jsonify({"success": True, "data": sessions})

@app.route("/api/v1/chat/sessions", methods=["POST"])
def create_chat_session():
    payload = request.get_json() or {}
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    title = payload.get("title", "New Conversation")
    sess = db_rag.create_chat_session(session_id, title)
    return jsonify({"success": True, "data": sess}), 201

@app.route("/api/v1/chat/messages/<session_id>", methods=["GET"])
def get_chat_messages(session_id):
    messages = db_rag.get_chat_messages(session_id)
    return jsonify({"success": True, "data": messages})

@app.route("/api/v1/chat/query", methods=["POST"])
def chat_query():
    payload = request.get_json() or {}
    query = payload.get("query")
    if not query:
        return jsonify({"success": False, "error": "query parameter is required."}), 400

    session_id = payload.get("session_id")
    if not session_id:
        sess = db_rag.create_chat_session(f"sess-{uuid.uuid4().hex[:8]}", title=query[:30] + "...")
        session_id = sess["id"]

    top_k = int(payload.get("top_k", 3))
    doc_id = payload.get("doc_id")

    user_msg_id = f"msg-{uuid.uuid4().hex[:8]}"
    db_rag.save_chat_message({
        "id": user_msg_id,
        "session_id": session_id,
        "role": "user",
        "content": query,
        "top_k_retrieved": top_k
    })

    rag_result = rag_engine.process_rag_query(query, session_id=session_id, top_k=top_k, doc_id_filter=doc_id)

    assistant_msg_id = f"msg-{uuid.uuid4().hex[:8]}"
    db_rag.save_chat_message({
        "id": assistant_msg_id,
        "session_id": session_id,
        "role": "assistant",
        "content": rag_result["answer"],
        "citations": rag_result["citations"],
        "top_k_retrieved": top_k
    })

    return jsonify({
        "success": True,
        "session_id": session_id,
        "data": {
            "query": query,
            "answer": rag_result["answer"],
            "citations": rag_result["citations"],
            "retrieved_chunks": rag_result["retrieved_chunks"]
        }
    })

# --- DEMO SEED ENDPOINTS ---

@app.route("/api/v1/seed", methods=["POST"])
def seed_all():
    # Seeds both Screening and RAG Knowledge Base
    n_jobs, n_res, n_screenings = seed_screening_db()
    n_chunks, session_id = seed_rag_database()
    return jsonify({
        "success": True,
        "session_id": session_id,
        "message": f"Successfully seeded system with {n_jobs} jobs, {n_res} candidate resumes, and RAG PDF Knowledge Base ({n_chunks} chunks)."
    })

if __name__ == "__main__":
    print("Starting Enterprise AI Server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
