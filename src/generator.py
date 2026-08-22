import logging
from typing import List, Dict, Any

class Generator:
    def __init__(self, use_llm: bool = False, model_name: str = "distilgpt2"):
        self.use_llm = use_llm
        self.model_name = model_name
        self._pipeline = None
        self._load_attempted = False

    @property
    def pipeline(self):
        if self.use_llm and not self._load_attempted:
            self._load_attempted = True
            try:
                from transformers import pipeline
                self._pipeline = pipeline("text-generation", model=self.model_name)
                logging.info(f"Loaded LLM model: {self.model_name}")
            except Exception as e:
                logging.warning(f"Failed to load LLM ({e}). Falling back to extractive mode.")
                self._pipeline = None
        return self._pipeline

    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not context_chunks:
            return {
                "answer": "I don't have enough information to answer that question.",
                "citations": [],
                "confidence": 0.0
            }

        # Calculate average confidence of top 3 chunks
        top_scores = [float(c.get("relevance_score", 0.0)) for c in context_chunks[:3]]
        confidence = round(sum(top_scores) / len(top_scores), 4) if top_scores else 0.0

        citations = []
        for i, chunk in enumerate(context_chunks):
            source = chunk.get("metadata", {}).get("source", "Unknown")
            page = chunk.get("metadata", {}).get("page", 1)
            citations.append({
                "id": i + 1,
                "text": chunk.get("text", ""),
                "source": f"{source} (Page {page})",
                "score": round(float(chunk.get("relevance_score", 0.0)), 4)
            })

        if self.use_llm and self.pipeline:
            # Construct a prompt for the local model
            context_text = "\n".join([f"[{i+1}] {c.get('text', '')}" for i, c in enumerate(context_chunks[:3])])
            prompt = f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer based on context:"
            
            try:
                output = self.pipeline(prompt, max_new_tokens=100, truncation=True)
                generated_text = output[0]['generated_text']
                # Extract just the answer part
                answer = generated_text.split("Answer based on context:")[-1].strip()
                if not answer:
                    answer = self._extractive_answer(context_chunks)
            except Exception as e:
                logging.warning(f"LLM generation failed ({e}). Falling back to extractive.")
                answer = self._extractive_answer(context_chunks)
        else:
            answer = self._extractive_answer(context_chunks)

        return {
            "answer": answer,
            "citations": citations,
            "confidence": confidence
        }
        
    def _extractive_answer(self, context_chunks: List[Dict[str, Any]]) -> str:
        # Simple extractive fallback: return the most relevant chunk text
        best_chunk = context_chunks[0]
        return f"Based on the provided documents:\n\n\"{best_chunk['text']}\""

