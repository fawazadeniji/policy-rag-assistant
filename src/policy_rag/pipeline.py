from __future__ import annotations

import re
import time
from pathlib import Path

from langchain_core.documents import Document

from .config import Settings, load_settings
from .embeddings import build_embeddings
from .generator import REFUSAL_TEXT, AnswerGenerator
from .ingest import chunk_documents, extract_quote_from_document, load_policy_documents
from .schemas import AskResponse, Citation, QueryResult, RetrievedChunk
from .vector_store import PolicyVectorStore

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "bring",
    "by",
    "can",
    "do",
    "for",
    "from",
    "get",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "my",
    "much",
    "of",
    "on",
    "or",
    "the",
    "to",
    "we",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}


class PolicyQAPipeline:
    def __init__(
        self,
        policies_dir: Path | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.policies_dir = policies_dir or self.settings.policies_dir
        self.raw_docs = load_policy_documents(self.policies_dir)
        self.chunked_docs = chunk_documents(
            self.raw_docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        self.vector_store = PolicyVectorStore(build_embeddings())
        self.vector_store.index(self.chunked_docs)
        self.generator = AnswerGenerator(self.settings)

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
        allowed_doc_ids = {d.strip() for d in doc_ids if d and d.strip()} if doc_ids else None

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

        search_k = (
            max(len(self.chunked_docs), effective_top_k)
            if allowed_doc_ids
            else max(effective_top_k * 4, 8)
        )
        retrieved = self.vector_store.search(question, k=search_k)
        if allowed_doc_ids:
            retrieved = [
                (doc, score)
                for doc, score in retrieved
                if str(doc.metadata.get("doc_id", "")) in allowed_doc_ids
            ]

        if not retrieved:
            return _result(self._refusal(question))

        question_tokens = self._tokens(question)
        scored = [
            (len(question_tokens & self._tokens(doc.page_content)), score, doc)
            for doc, score in retrieved
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        selected_pairs = [
            (doc, score)
            for overlap, score, doc in scored
            if overlap > 0
        ][:effective_top_k]

        if not selected_pairs:
            top_pairs = [
                (doc, score) for _overlap, score, doc in scored[:effective_top_k]
            ]
            return _result(self._refusal(question), top_pairs)

        selected_docs = [doc for doc, _score in selected_pairs]

        citations = self._build_citations(question, selected_docs)
        citation_tokens = self._citation_tokens(citations)
        if not citations or not self._supported_by_citations(
            question_tokens, citation_tokens
        ):
            return _result(self._refusal(question), selected_pairs)

        answer = self.generator.generate(
            question,
            selected_docs,
            preferred_quotes=[c.quote for c in citations],
        )
        if (
            not answer
            or answer.strip() == REFUSAL_TEXT
            or self._answer_unrelated(answer, citation_tokens)
        ):
            return _result(self._refusal(question), selected_pairs)

        return _result(
            AskResponse(
                question=question,
                answered=True,
                answer=answer.strip(),
                citations=citations,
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

    def _build_citations(self, question: str, docs: list[Document]) -> list[Citation]:
        citations: list[Citation] = []
        seen: set[tuple[str, str, str]] = set()

        for doc in docs:
            doc_id = str(doc.metadata.get("doc_id", ""))
            section = str(doc.metadata.get("section", ""))
            if not doc_id or not section:
                continue

            quote = extract_quote_from_document(doc, question)
            if not quote:
                continue

            key = (doc_id, section, quote)
            if key not in seen:
                seen.add(key)
                citations.append(Citation(doc_id=doc_id, section=section, quote=quote))

        return citations

    def _citation_tokens(self, citations: list[Citation]) -> set[str]:
        tokens: set[str] = set()
        for citation in citations:
            tokens |= self._tokens(citation.quote)
        return tokens

    def _answer_unrelated(self, answer: str, citation_tokens: set[str]) -> bool:
        answer_tokens = self._tokens(answer)
        if not answer_tokens:
            return True
        return not (answer_tokens & citation_tokens)

    def _supported_by_citations(
        self, question_tokens: set[str], citation_tokens: set[str]
    ) -> bool:
        if not question_tokens:
            return False

        overlap = len(question_tokens & citation_tokens)
        required = 1 if len(question_tokens) == 1 else 2
        return overlap >= required

    def _tokens(self, text: str) -> set[str]:
        raw = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {token for token in raw if token not in STOPWORDS and len(token) > 1}
