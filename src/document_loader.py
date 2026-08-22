import os
from typing import List, Dict, Any
import PyPDF2
import docx

def load_pdf(file_path: str) -> List[Dict[str, Any]]:
    docs = []
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                docs.append({
                    "text": text.strip(),
                    "metadata": {"source": os.path.basename(file_path), "page": i + 1}
                })
    return docs

def load_docx(file_path: str) -> List[Dict[str, Any]]:
    doc = docx.Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs if para.text and para.text.strip()])
    return [{
        "text": text.strip(),
        "metadata": {"source": os.path.basename(file_path), "page": 1}
    }] if text.strip() else []

def load_txt(file_path: str) -> List[Dict[str, Any]]:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(file_path, 'r', encoding='latin-1') as f:
            text = f.read()
    return [{
        "text": text.strip(),
        "metadata": {"source": os.path.basename(file_path), "page": 1}
    }] if text.strip() else []

def load_document(file_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        return load_pdf(file_path)
    elif ext == '.docx':
        return load_docx(file_path)
    elif ext == '.txt':
        return load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
