"""
RAG-Based PDF Chatbot - PDF Parser & Text Chunking Engine
Extracts page-by-page text from PDF files and performs recursive text splitting with metadata tracking.
"""

import re
import os
import uuid
from io import BytesIO

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

def extract_pages_from_pdf(file_bytes, filename):
    """
    Extracts text page-by-page from uploaded PDF bytes.
    Returns a list of dicts: [{"page_number": 1, "text": "..."}, ...]
    """
    pages = []
    
    if HAS_PYPDF:
        try:
            reader = pypdf.PdfReader(BytesIO(file_bytes))
            for i, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                cleaned = _clean_text(txt)
                if cleaned:
                    pages.append({"page_number": i + 1, "text": cleaned})
        except Exception:
            pages = _fallback_page_extraction(file_bytes)
    else:
        pages = _fallback_page_extraction(file_bytes)

    # Fallback if no pages extracted
    if not pages:
        try:
            raw = file_bytes.decode('utf-8', errors='ignore')
            cleaned = _clean_text(raw)
            if cleaned:
                pages.append({"page_number": 1, "text": cleaned})
        except Exception:
            pass

    return pages

def _clean_text(text):
    """Normalizes whitespace and removes unprintable artifacts."""
    if not text:
        return ""
    # Replace multiple spaces/newlines
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

def _fallback_page_extraction(raw_bytes):
    """Fallback text extractor using printable regex search for PDF bytes."""
    try:
        text = raw_bytes.decode('ascii', errors='ignore')
        printable = re.sub(r'[^\x20-\x7E\n\t]', ' ', text)
        lines = [line.strip() for line in printable.split('\n') if len(line.strip()) > 3]
        full_text = "\n".join(lines)
        if full_text:
            return [{"page_number": 1, "text": full_text}]
    except Exception:
        pass
    return []

def chunk_pdf_pages(doc_id, pages, chunk_size=500, chunk_overlap=100):
    """
    Recursive Character Text Splitter:
    Splits page texts into chunks of target size with character overlap.
    Preserves exact page number and chunk index metadata.
    """
    all_chunks = []

    for page in pages:
        page_num = page["page_number"]
        p_text = page["text"]
        
        if not p_text:
            continue

        # Split page into logical paragraphs first
        paragraphs = p_text.split('\n\n')
        current_chunk = ""
        chunk_idx_in_doc = len(all_chunks) + 1

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk += ("\n\n" + para) if current_chunk else para
            else:
                if current_chunk:
                    chunk_id = f"chk-{doc_id[:8]}-p{page_num}-c{chunk_idx_in_doc}"
                    all_chunks.append({
                        "id": chunk_id,
                        "doc_id": doc_id,
                        "page_number": page_num,
                        "chunk_index": chunk_idx_in_doc,
                        "text_content": current_chunk.strip()
                    })
                    chunk_idx_in_doc += 1
                    
                    # Prepare next chunk with overlap
                    overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else ""
                    current_chunk = overlap_text + "\n\n" + para
                else:
                    # Single paragraph exceeds chunk size, split by sentences or hard length
                    sub_chunks = _split_long_text(para, chunk_size, chunk_overlap)
                    for sub in sub_chunks:
                        chunk_id = f"chk-{doc_id[:8]}-p{page_num}-c{chunk_idx_in_doc}"
                        all_chunks.append({
                            "id": chunk_id,
                            "doc_id": doc_id,
                            "page_number": page_num,
                            "chunk_index": chunk_idx_in_doc,
                            "text_content": sub.strip()
                        })
                        chunk_idx_in_doc += 1
                    current_chunk = ""

        # Flush trailing chunk for page
        if current_chunk.strip():
            chunk_id = f"chk-{doc_id[:8]}-p{page_num}-c{chunk_idx_in_doc}"
            all_chunks.append({
                "id": chunk_id,
                "doc_id": doc_id,
                "page_number": page_num,
                "chunk_index": chunk_idx_in_doc,
                "text_content": current_chunk.strip()
            })

    return all_chunks

def _split_long_text(text, chunk_size, chunk_overlap):
    """Splits long text blocks by sentence delimiters or character windowing."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    curr = ""
    for s in sentences:
        if len(curr) + len(s) + 1 <= chunk_size:
            curr += (" " + s) if curr else s
        else:
            if curr:
                chunks.append(curr)
                overlap = curr[-chunk_overlap:] if len(curr) > chunk_overlap else ""
                curr = overlap + " " + s
            else:
                # Force slice if sentence itself > chunk_size
                for start in range(0, len(s), chunk_size - chunk_overlap):
                    chunks.append(s[start:start + chunk_size])
                curr = ""
    if curr:
        chunks.append(curr)
    return chunks
