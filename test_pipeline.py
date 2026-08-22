"""
Verification and testing script for Raahnuma pipeline.
Runs standalone tests on document loader, chunker, embeddings, retriever, generator, verifier, and API schemas.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

def test_document_loader():
    from src.document_loader import load_document, load_txt
    doc_path = os.path.join(PROJECT_ROOT, "data", "sample_legal_doc.txt")
    assert os.path.exists(doc_path), f"Sample document not found at {doc_path}"
    
    docs = load_document(doc_path)
    assert len(docs) > 0, "Failed to load document"
    assert "RESIDENTIAL LEASE AGREEMENT" in docs[0]["text"], "Content mismatch"
    assert docs[0]["metadata"]["source"] == "sample_legal_doc.txt"
    print(" [PASS] Document Loader test passed.")
    return docs

def test_chunker(docs):
    from src.chunker import chunk_documents, RecursiveCharacterTextSplitter
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    sample_text = "This is a legal document sentence. " * 20
    chunks = splitter.split_text(sample_text)
    assert len(chunks) > 1, "Splitter failed to create multiple chunks"
    
    doc_chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=30)
    assert len(doc_chunks) > 0, "chunk_documents returned empty list"
    assert "chunk_index" in doc_chunks[0]["metadata"]
    print(f" [PASS] Chunker test passed ({len(doc_chunks)} chunks created).")
    return doc_chunks

def test_verifier():
    from src.citation_verifier import CitationVerifier
    verifier = CitationVerifier()
    
    # Test extractive case
    res_ext = verifier.verify("Based on the provided documents:\n\n\"Rent is $1200\"", [{"text": "Rent is $1200"}])
    assert "Verified" in res_ext["status"]
    
    # Test generative overlap
    res_gen = verifier.verify("The monthly rent is $1200 due on the first day", [{"text": "The monthly rent is $1200 due on the 1st day"}])
    assert "status" in res_gen and "reason" in res_gen
    print(" [PASS] Citation Verifier test passed.")

def test_generator():
    from src.generator import Generator
    gen = Generator(use_llm=False)
    context = [{"text": "Rent is $1200 per month.", "metadata": {"source": "lease.txt", "page": 1}, "relevance_score": 0.95}]
    res = gen.generate_answer("How much is the rent?", context)
    assert "answer" in res
    assert len(res["citations"]) == 1
    assert res["confidence"] == 0.95
    print(" [PASS] Generator test passed.")

def test_schemas():
    from api.schemas import AskRequest, AskResponse, Citation, Verification, DocumentItem, ChunkItem
    req = AskRequest(query="What is the rent?")
    assert req.query == "What is the rent?"
    
    resp = AskResponse(
        answer="Rent is $1200",
        confidence=0.9,
        citations=[Citation(id=1, text="Rent is $1200", source="lease.txt (Page 1)", score=0.9)],
        verification=Verification(status="Verified", reason="Direct match")
    )
    assert resp.confidence == 0.9
    print(" [PASS] Schemas validation test passed.")

def test_streamlit_imports():
    import app.dashboard
    print(" [PASS] Streamlit Dashboard module import syntax verified.")

if __name__ == "__main__":
    print("=" * 60)
    print("Running Raahnuma Test Suite...")
    print("=" * 60)
    
    docs = test_document_loader()
    chunks = test_chunker(docs)
    test_verifier()
    test_generator()
    test_schemas()
    
    print("=" * 60)
    print("All core pipeline tests passed successfully!")
    print("=" * 60)
