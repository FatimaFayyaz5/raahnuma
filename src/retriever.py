from src.embeddings import EmbeddingService
from typing import List, Dict, Any

class Retriever:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Retrieve chunks
        chunks = self.embedding_service.retrieve(query, top_k=top_k)
        if not chunks:
            return []
        
        # Simple Re-ranking (already sorted by ChromaDB usually, but we can do custom logic if needed)
        # ChromaDB returns L2 distance by default. Lower is better. 
        # We will map distance to a similarity score between 0.0 and 1.0.
        for chunk in chunks:
            dist = float(chunk.get("score", 0.0))
            similarity = min(1.0, max(0.0, 1.0 - (dist / 2.0)))
            chunk["relevance_score"] = round(similarity, 4)
            
        # Sort descending by relevance
        chunks = sorted(chunks, key=lambda x: x["relevance_score"], reverse=True)
        return chunks
