from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class AskRequest(BaseModel):
    question: str | None = None


class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[Citation]


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    error: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    section_title: str
    text: str
    source_path: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    section_title: str = ""
    score: float
    text: str


class QueryResult(BaseModel):
    response: AskResponse
    retrieved_chunks: list[RetrievedChunk] = []
    latency_ms: float = 0.0


class EvalRecord(BaseModel):
    id: str
    question: str
    answered: bool
    answer: str
    citations: str
    outcome: str
    notes: str
