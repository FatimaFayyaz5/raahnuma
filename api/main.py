import os
import sys
import tempfile
from pathlib import Path
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.schemas import AskRequest, AskResponse, DocumentItem, ChunkItem
from src.document_loader import load_document
from src.chunker import chunk_documents
from src.embeddings import EmbeddingService
from src.retriever import Retriever
from src.generator import Generator
from src.citation_verifier import CitationVerifier

app = FastAPI(title="Raahnuma API", description="AI Legal Document Assistant")

# Initialize services
DB_DIR = os.path.join(str(Path(__file__).resolve().parent.parent), "data", "chromadb")
embedding_service = EmbeddingService(db_path=DB_DIR)
retriever = Retriever(embedding_service)
extractive_generator = Generator(use_llm=False)
generative_generator = Generator(use_llm=True, model_name="distilgpt2")
verifier = CitationVerifier()

@app.get("/")
def health_check():
    return {"status": "ok", "app": "Raahnuma - AI Legal Document Assistant"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    temp_path = None
    try:
        # Save uploaded file temporarily and ensure it is closed before reading (Windows compatibility)
        suffix = os.path.splitext(file.filename or "")[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        # Load, chunk, embed
        docs = load_document(temp_path)
        # Override source name to actual filename instead of temp name
        for doc in docs:
            doc["metadata"]["source"] = file.filename or "uploaded_doc"
            
        chunks = chunk_documents(docs)
        embedding_service.embed_and_store(chunks)

        return {"message": f"Successfully processed {file.filename}", "chunks_created": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    # Retrieve
    context_chunks = retriever.retrieve_relevant_chunks(request.query, top_k=request.top_k)
    
    # Generate
    generator = generative_generator if request.use_llm else extractive_generator
    result = generator.generate_answer(request.query, context_chunks)
    
    # Verify
    verification = verifier.verify(result["answer"], context_chunks)
    
    return AskResponse(
        answer=result["answer"],
        confidence=result["confidence"],
        citations=result["citations"],
        verification=verification
    )

@app.get("/documents", response_model=List[DocumentItem])
async def list_documents():
    docs = embedding_service.get_all_documents()
    return [{"source": doc} for doc in docs]

@app.get("/chunks/{doc_id}", response_model=List[ChunkItem])
async def get_chunks(doc_id: str):
    chunks = embedding_service.get_chunks_for_doc(doc_id)
    return [{
        "text": c["text"], 
        "page": c["metadata"].get("page", 1), 
        "chunk_index": c["metadata"].get("chunk_index", 0)
    } for c in chunks]

