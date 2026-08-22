# 🧭 Raahnuma — راہنما (Guide)

**Tagline:** "Justice shouldn't be a privilege. Raahnuma guides those who can't afford a lawyer."

Raahnuma is an AI Legal Document Assistant powered by Retrieval-Augmented Generation (RAG). It provides answers to your questions based on provided legal documents using local, open-source models, entirely offline.

## Architecture

```text
[Documents] -> Document Loader (PDF/DOCX/TXT) -> Chunker -> Embeddings (sentence-transformers) -> ChromaDB
                                                                                                      |
[User Query] -> Query Embeddings -> Retriever -> ChromaDB --------(returns top chunks)----------------|
                                      |
                                      v
                             Generator (Extractive/Local LLM)
                                      |
                                      v
                             Citation Verifier
                                      |
                                      v
[Final Answer w/ Citations & Confidence] -> Streamlit Dashboard (UI)
```

## Tech Stack
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit
- **ML/NLP:** sentence-transformers, ChromaDB, PyTorch, Transformers
- **Data Parsing:** PyPDF2, python-docx

## Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Backend (FastAPI):**
   ```bash
   python -m uvicorn api.main:app --reload --port 8000
   ```

3. **Run Frontend (Streamlit):**
   ```bash
   streamlit run app/dashboard.py
   ```

## Docker
```bash
docker build -t raahnuma .
docker run -p 8000:8000 -p 8501:8501 raahnuma
```
