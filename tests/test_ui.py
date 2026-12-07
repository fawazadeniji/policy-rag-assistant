from __future__ import annotations

from dataclasses import replace
from typing import Any

import gradio as gr
from langchain_core.documents import Document

from policy_rag.config import load_settings
from policy_rag.schemas import AskResponse, Citation, QueryResult, RetrievedChunk
from policy_rag.ui import (
    DEFAULT_EMPTY_CITATIONS,
    DEFAULT_READY_STATUS,
    PolicyUIService,
    build_demo,
    format_citations_markdown,
    format_policy_label,
)


class MockDetailedPipeline:
    """Mock RAG pipeline supporting ask_with_details and index metadata."""

    def __init__(self, result: QueryResult | None = None, exc: Exception | None = None) -> None:
        self.result = result
        self.exc = exc
        self.calls: list[dict[str, Any]] = []
        self.raw_docs = [
            Document(
                page_content="Fathers and partners receive 10 working days of paternity leave.",
                metadata={"doc_id": "08_parental_leave_policy", "section": "2"},
            )
        ]
        self.chunked_docs = list(self.raw_docs)

    def list_policy_ids(self) -> list[str]:
        return ["08_parental_leave_policy", "01_annual_leave_policy"]

    def ask_with_details(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> QueryResult:
        self.calls.append({"question": question, "top_k": top_k, "doc_ids": doc_ids})
        if self.exc is not None:
            raise self.exc
        assert self.result is not None
        return self.result


class MockBasicPipeline:
    """Minimal mock implementing only ask(question) -> AskResponse."""

    def __init__(self, response: AskResponse) -> None:
        self.response = response
        self.questions: list[str] = []

    def ask(self, question: str) -> AskResponse:
        self.questions.append(question)
        return self.response


def test_format_policy_label() -> None:
    assert (
        format_policy_label("06_it_equipment_and_security_policy")
        == "IT Equipment And Security Policy (06_it_equipment_and_security_policy)"
    )
    assert (
        format_policy_label("08_parental_leave_policy")
        == "Parental Leave Policy (08_parental_leave_policy)"
    )


def test_answer_question_grounded_with_citations_and_filters() -> None:
    query_result = QueryResult(
        response=AskResponse(
            question="How much paternity leave do I get?",
            answered=True,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="Fathers and partners receive **10 working days** of paternity leave at full pay.",
                )
            ],
        ),
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id="chunk_0031",
                doc_id="08_parental_leave_policy",
                section="2",
                section_title="Paternity Leave",
                score=0.842,
                text="Fathers and partners receive **10 working days** of paternity leave at full pay.",
            )
        ],
        latency_ms=42.5,
    )
    mock_pipeline = MockDetailedPipeline(result=query_result)
    service = PolicyUIService(pipeline=mock_pipeline)

    # Simulate Gradio 6 structured history from a previous turn.
    prior_history = [
        {"role": "user", "content": [{"type": "text", "text": "Previous question"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Previous answer"}]},
    ]

    history, cleared_input, citations_md, status_md = service.answer_question(
        question="How much paternity leave do I get?",
        history=prior_history,
        top_k=3,
        selected_doc_ids=["08_parental_leave_policy"],
    )

    assert cleared_input == ""
    assert len(mock_pipeline.calls) == 1
    assert mock_pipeline.calls[0] == {
        "question": "How much paternity leave do I get?",
        "top_k": 3,
        "doc_ids": ["08_parental_leave_policy"],
    }

    assert len(history) == 4
    assert history[0] == {"role": "user", "content": "Previous question"}
    assert history[1] == {"role": "assistant", "content": "Previous answer"}
    assert history[2] == {"role": "user", "content": "How much paternity leave do I get?"}
    assert "10 working days of paternity leave" in history[3]["content"]
    assert "`08_parental_leave_policy#2`" in history[3]["content"]

    assert "Supporting Citations" in citations_md
    assert "Parental Leave Policy (08_parental_leave_policy)" in citations_md
    assert "Section `2`" in citations_md
    assert "Retrieved Context (1 chunks)" in citations_md
    assert "chunk_0031" in citations_md
    assert "0.842" in citations_md

    assert "Grounded answer" in status_md
    assert "1 citation(s)" in status_md
    assert "top_k=3" in status_md
    assert "Filter: 1 policy doc(s)" in status_md


def test_answer_question_refusal_formatting() -> None:
    refusal_result = QueryResult(
        response=AskResponse(
            question="Can I bring my dog to the office?",
            answered=False,
            answer="The policy documents do not contain information about this.",
            citations=[],
        ),
        retrieved_chunks=[],
        latency_ms=18.0,
    )
    service = PolicyUIService(pipeline=MockDetailedPipeline(result=refusal_result))

    history, cleared_input, citations_md, status_md = service.answer_question(
        question="Can I bring my dog to the office?",
        history=[],
        top_k=4,
    )

    assert cleared_input == ""
    assert len(history) == 2
    assert "Not found in policy documents" in history[1]["content"]
    assert "The policy documents do not contain information about this." in history[1]["content"]
    assert "No supporting citations" in citations_md
    assert "Refused (out of policy scope)" in status_md


def test_answer_question_supports_basic_ask_only_backend() -> None:
    basic_response = AskResponse(
        question="Which days am I expected to be in the office?",
        answered=True,
        answer="Tuesday and Thursday are anchor days.",
        citations=[
            Citation(
                doc_id="03_remote_and_hybrid_work_policy",
                section="1",
                quote="Tuesday and Thursday are anchor days: all hybrid staff are expected in the office on these days.",
            )
        ],
    )
    basic_pipeline = MockBasicPipeline(basic_response)
    service = PolicyUIService(pipeline=basic_pipeline)

    history, _, citations_md, status_md = service.answer_question(
        question="Which days am I expected to be in the office?",
        history=[],
    )

    assert basic_pipeline.questions == ["Which days am I expected to be in the office?"]
    assert len(history) == 2
    assert "Tuesday and Thursday are anchor days." in history[1]["content"]
    assert "03_remote_and_hybrid_work_policy" in citations_md
    assert "Grounded answer" in status_md


def test_answer_question_validates_empty_and_too_long_input() -> None:
    mock_pipeline = MockDetailedPipeline(exc=AssertionError("should not be called"))
    service = PolicyUIService(pipeline=mock_pipeline)

    history, cleared, _, status = service.answer_question("   ", history=[])
    assert history == []
    assert cleared == ""
    assert "Validation" in status
    assert mock_pipeline.calls == []

    long_question = "a" * 1001
    history, kept, _, status = service.answer_question(long_question, history=[])
    assert history == []
    assert kept == long_question
    assert "too long" in status
    assert mock_pipeline.calls == []


def test_answer_question_handles_timeout_and_auth_errors_gracefully() -> None:
    timeout_service = PolicyUIService(
        pipeline=MockDetailedPipeline(exc=TimeoutError("LLM request timed out"))
    )
    history, cleared, citations_md, status_md = timeout_service.answer_question(
        "What is the annual leave policy?",
        history=[{"role": "user", "content": "Hi"}],
    )
    assert cleared == ""
    assert len(history) == 3
    assert "timed out" in history[-1]["content"].lower()
    assert "timed out" in status_md.lower()
    assert "Error Details" in citations_md

    auth_service = PolicyUIService(
        pipeline=MockDetailedPipeline(exc=RuntimeError("401 Unauthorized: invalid_api_key"))
    )
    history, _, _, status_md = auth_service.answer_question(
        "What is the travel hotel limit?",
        history=[],
    )
    assert "Authentication failed" in history[-1]["content"]
    assert "API key" in status_md


def test_missing_dependency_during_init_does_not_crash_demo_build() -> None:
    def failing_factory(_settings):
        raise ModuleNotFoundError("No module named 'langchain_huggingface'", name="langchain_huggingface")

    service = PolicyUIService(pipeline_factory=failing_factory)
    demo = build_demo(service=service)
    assert isinstance(demo, gr.Blocks)

    status_md = service.format_system_status_markdown()
    assert "Backend notice" in status_md
    assert "langchain_huggingface" in status_md

    history, _, citations_md, query_status = service.answer_question("How much leave do I get?")
    assert len(history) == 2
    assert "Missing backend dependency" in history[1]["content"]
    assert "langchain_huggingface" in citations_md
    assert "Error" in query_status


def test_clear_conversation_resets_outputs() -> None:
    service = PolicyUIService(pipeline=MockDetailedPipeline())
    history, input_val, citations_md, status_md = service.clear_conversation()
    assert history == []
    assert input_val == ""
    assert citations_md == DEFAULT_EMPTY_CITATIONS
    assert status_md == DEFAULT_READY_STATUS


def test_system_status_and_build_demo_with_mock_pipeline() -> None:
    base_settings = load_settings()
    settings = replace(base_settings, llm_provider="openai", openai_api_key="test-key", openai_model="gpt-4o-mini")
    service = PolicyUIService(pipeline=MockDetailedPipeline(), settings=settings)

    status = service.get_system_status()
    assert "gpt-4o-mini" in status["model"]
    assert status["policy_count"] == 1
    assert status["section_count"] == 1
    assert status["chunk_count"] == 1

    demo = build_demo(service=service)
    assert isinstance(demo, gr.Blocks)


def test_format_citations_markdown_truncates_long_chunk_snippets() -> None:
    long_text = "Policy detail. " * 60
    response = AskResponse(
        question="Long policy question",
        answered=True,
        answer="Summary answer.",
        citations=[
            Citation(
                doc_id="01_annual_leave_policy",
                section="1",
                quote="Policy detail.",
            )
        ],
    )
    md = format_citations_markdown(
        response,
        [
            RetrievedChunk(
                chunk_id="chunk_0001",
                doc_id="01_annual_leave_policy",
                section="1",
                section_title="Overview",
                score=0.5,
                text=long_text,
            )
        ],
    )
    assert "..." in md
    assert "Overview" in md


def test_pipeline_ask_with_details_respects_top_k_and_doc_filter() -> None:
    import hashlib
    import math
    import re

    from langchain_core.embeddings import Embeddings

    from policy_rag.generator import AnswerGenerator
    from policy_rag.pipeline import PolicyQAPipeline
    from policy_rag.schemas import PolicyAnswer

    class _LocalEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._embed(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._embed(text)

        def _embed(self, text: str) -> list[float]:
            vec = [0.0] * 64
            for token in re.findall(r"[a-zA-Z0-9]+", text.lower()):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                vec[digest[0] % 64] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            return [v / norm for v in vec] if norm else vec

    class _ContextAwareChain:
        def invoke(self, payload: dict[str, str]) -> PolicyAnswer:
            match = re.search(
                r'<doc doc_id="08_parental_leave_policy" section="([^"]+)">\n([^\n]+)',
                payload["context"],
            )
            if match:
                section, first_line = match.group(1), match.group(2).strip()
                return PolicyAnswer(
                    reasoning="Found parental leave policy excerpt in retrieved context.",
                    refused=False,
                    answer=first_line,
                    citations=[
                        Citation(
                            doc_id="08_parental_leave_policy",
                            section=section,
                            quote=first_line,
                        )
                    ],
                )
            return PolicyAnswer(
                reasoning="Retrieved context does not mention parental leave.",
                refused=True,
                answer="The policy documents do not contain information about this.",
                citations=[],
            )

    settings = load_settings()
    pipeline = PolicyQAPipeline(
        settings=settings,
        embeddings=_LocalEmbeddings(),
        generator=AnswerGenerator(settings, chain=_ContextAwareChain()),
    )

    result = pipeline.ask_with_details(
        "How much paternity leave do I get?",
        top_k=2,
        doc_ids=["08_parental_leave_policy"],
    )
    assert result.response.answered is True
    assert result.latency_ms >= 0.0
    assert 1 <= len(result.retrieved_chunks) <= 2
    assert all(c.doc_id == "08_parental_leave_policy" for c in result.retrieved_chunks)
    assert all(c.doc_id == "08_parental_leave_policy" for c in result.response.citations)

    # Filtering to an unrelated policy document should only retrieve from that doc and refuse cleanly.
    unrelated = pipeline.ask_with_details(
        "How much paternity leave do I get?",
        top_k=2,
        doc_ids=["04_business_travel_policy"],
    )
    assert unrelated.response.answered is False
    assert unrelated.response.citations == []
    assert all(c.doc_id == "04_business_travel_policy" for c in unrelated.retrieved_chunks)
