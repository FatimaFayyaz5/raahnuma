import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import uuid

class EmbeddingService:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', db_path: str = './data/chromadb'):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(name="raahnuma_docs")

    def embed_and_store(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return
        
        texts = [chunk["text"] for chunk in chunks]
        # Ensure metadata values are ChromaDB compatible (str, int, float, bool)
        metadatas = []
        for chunk in chunks:
            meta = {}
            for k, v in chunk.get("metadata", {}).items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
                else:
                    meta[k] = str(v)
            metadatas.append(meta)
            
        ids = [str(uuid.uuid4()) for _ in chunks]
        
        embeddings = self.model.encode(texts).tolist()
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        total_count = self.collection.count()
        if total_count == 0:
            return []
            
        n_results = min(top_k, total_count)
        query_embedding = self.model.encode([query]).tolist()
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        
        retrieved_chunks = []
        if results and results.get('documents') and len(results['documents']) > 0:
            docs = results['documents'][0]
            metas = results.get('metadatas', [[]])[0] if results.get('metadatas') else [{}] * len(docs)
            distances = results.get('distances', [[]])[0] if results.get('distances') else [0.0] * len(docs)
            
            for i in range(len(docs)):
                meta = metas[i] if i < len(metas) and metas[i] else {}
                score = distances[i] if i < len(distances) else 0.0
                retrieved_chunks.append({
                    "text": docs[i],
                    "metadata": meta,
                    "score": score
                })
                
        return retrieved_chunks

    def get_all_documents(self):
        if self.collection.count() == 0:
            return []
        results = self.collection.get()
        unique_docs = set()
        if results and results.get("metadatas"):
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    unique_docs.add(meta["source"])
        return list(unique_docs)

    def get_chunks_for_doc(self, source_name: str):
        if self.collection.count() == 0:
            return []
        results = self.collection.get(where={"source": source_name})
        chunks = []
        if results and results.get("documents"):
            metas = results.get("metadatas", [])
            for i in range(len(results["documents"])):
                meta = metas[i] if i < len(metas) and metas[i] else {}
                chunks.append({
                    "text": results["documents"][i],
                    "metadata": meta
                })
        return chunks
