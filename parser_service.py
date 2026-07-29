"""
AI Resume Screening System - Parser Service
Extracts text from PDF, DOCX, and TXT files, and performs initial metadata parsing.
"""

import re
import os
from io import BytesIO

# Try importing PDF and DOCX libraries, with fallback handling
try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

def extract_text_from_file(file_bytes, filename):
    """Extract raw text content from uploaded file bytes depending on extension."""
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".txt":
        try:
            return file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return file_bytes.decode("latin-1", errors="ignore")
            
    elif ext == ".pdf":
        if HAS_PYPDF:
            try:
                reader = pypdf.PdfReader(BytesIO(file_bytes))
                extracted = []
                for page in reader.pages:
                    txt = page.extract_text()
                    if txt:
                        extracted.append(txt)
                return "\n".join(extracted)
            except Exception as e:
                # Fallback simple string extraction
                return _fallback_string_extraction(file_bytes)
        else:
            return _fallback_string_extraction(file_bytes)
            
    elif ext in [".docx", ".doc"]:
        if HAS_DOCX:
            try:
                doc = docx.Document(BytesIO(file_bytes))
                full_text = []
                for para in doc.paragraphs:
                    full_text.append(para.text)
                for table in doc.tables:
                    for row in table.rows:
                        full_text.append(" | ".join([cell.text.strip() for cell in row.cells]))
                return "\n".join(full_text)
            except Exception:
                return _fallback_string_extraction(file_bytes)
        else:
            return _fallback_string_extraction(file_bytes)
    else:
        # Default try plain text
        try:
            return file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return _fallback_string_extraction(file_bytes)

def _fallback_string_extraction(raw_bytes):
    """Fallback text extractor using printable regex for unparsed PDF/binary formats."""
    try:
        text = raw_bytes.decode('ascii', errors='ignore')
        printable = re.sub(r'[^\x20-\x7E\n\t]', ' ', text)
        lines = [line.strip() for line in printable.split('\n') if len(line.strip()) > 3]
        return "\n".join(lines)
    except Exception:
        return ""

def parse_resume_metadata(raw_text, file_name=""):
    """
    Parses key candidate details from raw resume text:
    Candidate Name, Email, Phone, Location, Experience Years, Education Level, Sections.
    """
    lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
    
    # 1. Candidate Name Extraction
    candidate_name = "Unknown Candidate"
    if file_name:
        # Use filename as candidate name fallback if formatted like "John_Doe_Resume.pdf"
        base_name = os.path.splitext(file_name)[0]
        cleaned_file = re.sub(r'[-_](resume|cv|biodata|doc)', '', base_name, flags=re.IGNORECASE)
        cleaned_file = re.sub(r'[-_]', ' ', cleaned_file).strip().title()
        if len(cleaned_file) > 2 and not cleaned_file.isdigit():
            candidate_name = cleaned_file

    if candidate_name == "Unknown Candidate" and len(lines) > 0:
        # First non-empty line usually contains the candidate's name
        first_line = lines[0]
        if len(first_line.split()) <= 4 and not re.search(r'@|http|phone|resume|cv', first_line, re.I):
            candidate_name = first_line.title()

    # 2. Email Extraction
    email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', raw_text)
    email = email_match.group(0) if email_match else ""

    # 3. Phone Extraction
    phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', raw_text)
    phone = phone_match.group(0) if phone_match else ""

    # 4. Location Extraction
    location = ""
    loc_match = re.search(r'\b(San Francisco|New York|Seattle|Austin|Boston|London|Toronto|Bangalore|Remote|Chicago|Los Angeles|Berlin|Singapore)\b', raw_text, re.I)
    if loc_match:
        location = loc_match.group(0).title()

    # 5. Experience Years Extraction
    exp_years = 0.0
    # Explicit regex search: e.g. "5 years of experience", "7+ yrs exp"
    exp_matches = re.findall(r'(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b', raw_text, re.IGNORECASE)
    if exp_matches:
        try:
            years = [float(x) for x in exp_matches if float(x) <= 40]
            if years:
                exp_years = max(years)
        except ValueError:
            pass

    # Date range heuristic if explicit years not mentioned (e.g. 2018 - 2023)
    if exp_years == 0.0:
        year_ranges = re.findall(r'\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(20\d{2}|Present|Current)\b', raw_text, re.IGNORECASE)
        total_months = 0
        current_year = 2026
        for start, end in year_ranges:
            try:
                start_y = int(start)
                end_y = current_year if end.lower() in ['present', 'current'] else int(end)
                if end_y >= start_y:
                    total_months += (end_y - start_y) * 12
            except ValueError:
                pass
        if total_months > 0:
            exp_years = round(total_months / 12.0, 1)

    # 6. Education Level Extraction
    education_level = "High School / Certificate"
    raw_lower = raw_text.lower()
    if any(term in raw_lower for term in ["ph.d", "phd", "doctorate"]):
        education_level = "Doctorate / Ph.D."
    elif any(term in raw_lower for term in ["master", "m.s.", "ms degree", "m.tech", "mba"]):
        education_level = "Master's Degree"
    elif any(term in raw_lower for term in ["bachelor", "b.s.", "bs degree", "b.tech", "b.e.", "ba degree"]):
        education_level = "Bachelor's Degree"
    elif any(term in raw_lower for term in ["associate", "diploma"]):
        education_level = "Associate / Diploma"

    # 7. Section Splitting
    sections = {
        "summary": "",
        "experience": "",
        "education": "",
        "skills": "",
        "projects": ""
    }
    
    current_section = "summary"
    for line in lines:
        l_lower = line.lower()
        if re.match(r'^(work\s+)?experience|employment|history|professional\s+experience', l_lower):
            current_section = "experience"
            continue
        elif re.match(r'^education|academic|qualifications', l_lower):
            current_section = "education"
            continue
        elif re.match(r'^skills|technical\s+skills|core\s+competencies|technologies', l_lower):
            current_section = "skills"
            continue
        elif re.match(r'^projects|key\tprojects|portfolio', l_lower):
            current_section = "projects"
            continue
        
        sections[current_section] += line + "\n"

    return {
        "candidate_name": candidate_name,
        "email": email,
        "phone": phone,
        "location": location,
        "experience_years": exp_years,
        "education_level": education_level,
        "parsed_sections": sections
    }
