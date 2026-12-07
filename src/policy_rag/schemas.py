from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    question: str | None = None


class Citation(BaseModel):
    doc_id: str = Field(
        description="Exact doc_id attribute of the supporting <doc> block, e.g. '04_business_travel_policy'."
    )
    section: str = Field(
        description="Exact section attribute of the supporting <doc> block, e.g. '4'."
    )
    quote: str = Field(
        description="Short verbatim quote copied word-for-word from that <doc> block supporting the answer."
    )


class PolicyAnswer(BaseModel):
    reasoning: str = Field(
        description="Brief check of whether the retrieved policy excerpts directly answer the question."
    )
    refused: bool = Field(
        description="True if the policy context lacks explicit information to answer the question; otherwise False."
    )
    answer: str = Field(
        description="Concise plain-language answer grounded strictly in the policy context, or the exact refusal text when refused is True."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Supporting citations from retrieved <doc> blocks. Must be empty when refused is True.",
    )


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[Citation]


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    error: str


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
