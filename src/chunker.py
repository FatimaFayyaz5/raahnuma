import re
from typing import List, Dict, Any

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter as LangChainSplitter
    _HAS_LANGCHAIN = True
except ImportError:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter as LangChainSplitter
        _HAS_LANGCHAIN = True
    except ImportError:
        _HAS_LANGCHAIN = False

class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if _HAS_LANGCHAIN:
            self._splitter = LangChainSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            self._splitter = None

    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        if self._splitter:
            return self._splitter.split_text(text)
        
        # Robust fallback splitter
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            
            # If not at the end of the text, look for a separator to break cleanly
            if end < text_len:
                # Try finding double newline, newline, period, space
                best_break = -1
                for sep in ["\n\n", "\n", ". ", " "]:
                    idx = text.rfind(sep, start + self.chunk_overlap, end)
                    if idx != -1:
                        best_break = idx + len(sep)
                        break
                if best_break != -1:
                    end = best_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Advance start with overlap
            new_start = end - self.chunk_overlap
            if new_start <= start:
                new_start = end
            start = new_start
            
        return chunks

def chunk_documents(documents: List[Dict[str, Any]], chunk_size: int = 500, chunk_overlap: int = 50) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    
    for doc in documents:
        raw_text = doc.get("text", "")
        if not raw_text or not raw_text.strip():
            continue
        text_chunks = splitter.split_text(raw_text)
        for i, text in enumerate(text_chunks):
            if not text.strip():
                continue
            metadata = doc.get("metadata", {}).copy()
            metadata["chunk_index"] = i
            chunks.append({
                "text": text,
                "metadata": metadata
            })
    
    return chunks

