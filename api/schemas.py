from pydantic import BaseModel
from typing import List, Optional, Any

class AskRequest(BaseModel):
    query: str
    top_k: int = 5
    use_llm: bool = False

class Citation(BaseModel):
    id: int
    text: str
    source: str
    score: float

class Verification(BaseModel):
    status: str
    reason: str

class AskResponse(BaseModel):
    answer: str
    confidence: float
    citations: List[Citation]
    verification: Verification

class DocumentItem(BaseModel):
    source: str

class ChunkItem(BaseModel):
    text: str
    page: Optional[Any] = 1
    chunk_index: Optional[int] = 0

