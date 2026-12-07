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
        policies_dir: Path,
        min_relevance_score: float = 0.2,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.policies_dir = policies_dir
        self.min_relevance_score = min_relevance_score
        self.raw_docs = load_policy_documents(self.policies_dir)
        self.chunked_docs = chunk_documents(
            self.raw_docs,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        embeddings = build_embeddings(self.settings)
        self.vector_store = PolicyVectorStore(embeddings)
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

        stripped = question.strip()
        if not stripped:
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

        reranked = sorted(
            retrieved,
            key=lambda item: (
                self._overlap_count(question, item[0].page_content),
                item[1],
            ),
            reverse=True,
        )

        best_overlap = self._overlap_count(question, reranked[0][0].page_content)
        best_score = reranked[0][1]
        if best_overlap == 0 and best_score < max(
            self.settings.score_threshold,
            self.min_relevance_score,
        ):
            return _result(self._refusal(question), reranked[:effective_top_k])

        selected_pairs = [
            (doc, score)
            for doc, score in reranked
            if self._overlap_count(question, doc.page_content) > 0
        ][:effective_top_k]

        if not selected_pairs:
            return _result(self._refusal(question), reranked[:effective_top_k])

        selected_docs = [doc for doc, _score in selected_pairs]

        citations = self._build_citations(question, selected_docs)
        if not citations:
            return _result(self._refusal(question), selected_pairs)
        if not self._supported_by_citations(question, citations):
            return _result(self._refusal(question), selected_pairs)

        answer = self.generator.generate(
            question,
            selected_docs,
            preferred_quotes=[c.quote for c in citations],
        )
        if not answer or answer.strip() == REFUSAL_TEXT:
            return _result(self._refusal(question), selected_pairs)

        if self._answer_unrelated(answer, citations):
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
        chunks: list[RetrievedChunk] = []
        for doc, score in pairs:
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(doc.metadata.get("chunk_id", "")),
                    doc_id=str(doc.metadata.get("doc_id", "")),
                    section=str(doc.metadata.get("section", "")),
                    section_title=str(doc.metadata.get("section_title", "")),
                    score=float(score),
                    text=doc.page_content.strip(),
                )
            )
        return chunks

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
            quote = extract_quote_from_document(doc, question)
            if not quote:
                continue

            citation = Citation(
                doc_id=str(doc.metadata.get("doc_id", "")),
                section=str(doc.metadata.get("section", "")),
                quote=quote,
            )
            key = (citation.doc_id, citation.section, citation.quote)
            if citation.doc_id and citation.section and key not in seen:
                seen.add(key)
                citations.append(citation)

        return citations

    def _answer_unrelated(self, answer: str, citations: list[Citation]) -> bool:
        answer_tokens = self._tokens(answer)
        citation_tokens: set[str] = set()
        for citation in citations:
            citation_tokens |= self._tokens(citation.quote)

        if not answer_tokens:
            return True

        overlap = len(answer_tokens & citation_tokens)
        return overlap == 0

    def _supported_by_citations(self, question: str, citations: list[Citation]) -> bool:
        question_tokens = self._tokens(question)
        if not question_tokens:
            return False

        citation_tokens: set[str] = set()
        for citation in citations:
            citation_tokens |= self._tokens(citation.quote)

        overlap = len(question_tokens & citation_tokens)
        if len(question_tokens) == 1:
            return overlap >= 1
        return overlap >= 2

    def _tokens(self, text: str) -> set[str]:
        raw = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {token for token in raw if token not in STOPWORDS and len(token) > 1}

    def _overlap_count(self, question: str, text: str) -> int:
        return len(self._tokens(question) & self._tokens(text))
