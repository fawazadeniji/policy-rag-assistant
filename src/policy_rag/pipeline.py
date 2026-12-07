from __future__ import annotations

import re
import time
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import Settings, load_settings
from .embeddings import build_embeddings
from .generator import REFUSAL_TEXT, AnswerGenerator
from .ingest import chunk_documents, load_policy_documents
from .schemas import AskResponse, Citation, QueryResult, RetrievedChunk
from .vector_store import PolicyVectorStore


def _normalize_for_match(text: str) -> str:
    """Normalize markdown markers and whitespace for deterministic quote checks."""
    cleaned = re.sub(r"[*#`]", "", text)
    cleaned = re.sub(r"(?m)^\s*-\s+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


class PolicyQAPipeline:
    def __init__(
        self,
        policies_dir: Path | None = None,
        *,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        generator: AnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.policies_dir = policies_dir or self.settings.policies_dir
        self.raw_docs = load_policy_documents(self.policies_dir)
        self.chunked_docs = chunk_documents(
            self.raw_docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        self.vector_store = PolicyVectorStore(embeddings or build_embeddings())
        self.vector_store.index(self.chunked_docs)
        self.generator = generator or AnswerGenerator(self.settings)

    def list_policy_ids(self) -> list[str]:
        return sorted(
            {
                str(doc.metadata.get("doc_id", ""))
                for doc in self.raw_docs
                if doc.metadata.get("doc_id")
            }
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> AskResponse:
        return self.ask_with_details(
            question,
            top_k=top_k,
            doc_ids=doc_ids,
        ).response

    def ask_with_details(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> QueryResult:
        started = time.perf_counter()
        effective_top_k = max(1, int(top_k)) if top_k is not None else self.settings.top_k

        def _result(
            response: AskResponse,
            pairs: list[tuple[Document, float]] | None = None,
        ) -> QueryResult:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return QueryResult(
                response=response,
                retrieved_chunks=self._to_retrieved_chunks(pairs or []),
                latency_ms=latency_ms,
            )

        if not question.strip():
            return _result(self._refusal(question))

        selected_pairs = self.vector_store.search(
            question,
            k=effective_top_k,
            doc_ids=doc_ids,
        )
        if not selected_pairs:
            return _result(self._refusal(question))

        selected_docs = [doc for doc, _score in selected_pairs]
        draft = self.generator.generate(question, selected_docs)
        answer = draft.answer.strip()

        if draft.refused or not answer or answer == REFUSAL_TEXT:
            return _result(self._refusal(question), selected_pairs)

        verified_citations = self._validate_citations(draft.citations, selected_docs)
        if not verified_citations:
            return _result(self._refusal(question), selected_pairs)

        return _result(
            AskResponse(
                question=question,
                answered=True,
                answer=answer,
                citations=verified_citations,
            ),
            selected_pairs,
        )

    def _to_retrieved_chunks(
        self,
        pairs: list[tuple[Document, float]],
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=str(doc.metadata.get("chunk_id", "")),
                doc_id=str(doc.metadata.get("doc_id", "")),
                section=str(doc.metadata.get("section", "")),
                section_title=str(doc.metadata.get("section_title", "")),
                score=float(score),
                text=doc.page_content.strip(),
            )
            for doc, score in pairs
        ]

    def _refusal(self, question: str) -> AskResponse:
        return AskResponse(
            question=question,
            answered=False,
            answer=REFUSAL_TEXT,
            citations=[],
        )

    def _validate_citations(
        self,
        citations: list[Citation],
        selected_docs: list[Document],
    ) -> list[Citation]:
        docs_by_id: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for doc in selected_docs:
            doc_id = str(doc.metadata.get("doc_id", "")).strip()
            section = str(doc.metadata.get("section", "")).strip()
            if doc_id and section:
                docs_by_id[doc_id].append(
                    (section, _normalize_for_match(doc.page_content))
                )

        verified: list[Citation] = []
        seen: set[tuple[str, str, str]] = set()

        for citation in citations:
            doc_id = citation.doc_id.strip()
            quote = citation.quote.strip()
            candidates = docs_by_id.get(doc_id)
            if not candidates or not quote:
                continue

            normalized_quote = _normalize_for_match(quote)
            if not normalized_quote or not any(ch.isalnum() for ch in normalized_quote):
                continue

            requested_section = re.sub(
                r"^section\s+", "", citation.section.strip(), flags=re.IGNORECASE
            ).lstrip("#")

            matched_section: str | None = None
            for section, normalized_content in candidates:
                if section == requested_section and normalized_quote in normalized_content:
                    matched_section = section
                    break

            if matched_section is None:
                for section, normalized_content in candidates:
                    if normalized_quote in normalized_content:
                        matched_section = section
                        break

            if matched_section is None:
                continue

            key = (doc_id, matched_section, normalized_quote)
            if key not in seen:
                seen.add(key)
                verified.append(
                    Citation(doc_id=doc_id, section=matched_section, quote=quote)
                )

        return verified
