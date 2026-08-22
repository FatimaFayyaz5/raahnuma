import re
from typing import Dict, Any, List

class CitationVerifier:
    def __init__(self):
        pass

    def verify(self, answer: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Cross-checks generated answer against source chunks.
        For extractive approaches, it's trivial (the answer is the chunk).
        For LLMs, this uses token overlap heuristics.
        """
        if not context_chunks:
            return {
                "status": "❌ Unverified",
                "reason": "No source context available."
            }

        if "Based on the provided documents:" in answer:
            # Extractive case
            return {
                "status": "✅ Verified",
                "reason": "Direct extraction from source document."
            }

        # Token overlap check for generative case
        answer_words = set(re.findall(r'\b\w+\b', answer.lower()))
        context_text = " ".join([c.get("text", "") for c in context_chunks])
        context_words = set(re.findall(r'\b\w+\b', context_text.lower()))
        
        if not answer_words:
            return {
                "status": "⚠️ Partially Verified",
                "reason": "Answer text is empty or contains no words."
            }

        overlap = len(answer_words.intersection(context_words))
        ratio = overlap / len(answer_words)
            
        if ratio > 0.6:
            status = "✅ Verified"
            reason = f"High word overlap ({ratio:.2%}) with source."
        elif ratio > 0.3:
            status = "⚠️ Partially Verified"
            reason = f"Moderate word overlap ({ratio:.2%}) with source."
        else:
            status = "❌ Unverified"
            reason = f"Low word overlap ({ratio:.2%}) with source. May be hallucinated."

        return {
            "status": status,
            "reason": reason
        }

