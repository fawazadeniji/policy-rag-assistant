from __future__ import annotations

from dataclasses import replace

import pytest
from langchain_core.documents import Document

from policy_rag.config import load_settings
from policy_rag.embeddings import build_embeddings
from policy_rag.generator import REFUSAL_TEXT, AnswerGenerator
from policy_rag.pipeline import PolicyQAPipeline
from policy_rag.schemas import Citation, PolicyAnswer


class _StubChain:
    def __init__(self, result: PolicyAnswer) -> None:
        self.result = result
        self.calls: list[dict[str, str]] = []

    def invoke(self, payload: dict[str, str]) -> PolicyAnswer:
        self.calls.append(payload)
        return self.result


@pytest.fixture(scope="module")
def shared_embeddings():
    return build_embeddings()


def _make_pipeline(shared_embeddings, result: PolicyAnswer) -> tuple[PolicyQAPipeline, _StubChain]:
    settings = load_settings()
    chain = _StubChain(result)
    generator = AnswerGenerator(settings, chain=chain)
    pipeline = PolicyQAPipeline(
        settings=settings,
        embeddings=shared_embeddings,
        generator=generator,
    )
    return pipeline, chain


def test_refusal_for_out_of_scope_question(shared_embeddings) -> None:
    pipeline, chain = _make_pipeline(
        shared_embeddings,
        PolicyAnswer(
            reasoning="Retrieved policies do not mention bringing pets or dogs to the office.",
            refused=True,
            answer="Some custom refusal wording that should be normalized.",
            citations=[],
        ),
    )

    response = pipeline.ask("Can I bring my dog to the office?")
    assert len(chain.calls) == 1
    assert "<doc doc_id=" in chain.calls[0]["context"]
    assert response.answered is False
    assert response.citations == []
    assert response.answer == REFUSAL_TEXT


def test_citation_quote_exists_in_source_file(shared_embeddings) -> None:
    quote = "Fathers and partners receive **10 working days** of paternity leave at full pay."
    pipeline, _ = _make_pipeline(
        shared_embeddings,
        PolicyAnswer(
            reasoning="Section 2 of the parental leave policy states the paternity leave entitlement.",
            refused=False,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote=quote,
                )
            ],
        ),
    )

    response = pipeline.ask("How much paternity leave do I get?")
    assert response.answered is True
    assert len(response.citations) == 1

    citation = response.citations[0]
    source_file = pipeline.policies_dir / f"{citation.doc_id}.md"
    source_text = source_file.read_text(encoding="utf-8")
    assert citation.quote in source_text


def test_ungrounded_and_invalid_citations_are_dropped(shared_embeddings) -> None:
    valid_quote = "Fathers and partners receive 10 working days of paternity leave at full pay."
    pipeline, _ = _make_pipeline(
        shared_embeddings,
        PolicyAnswer(
            reasoning="Mix of valid and hallucinated citations.",
            refused=False,
            answer="Fathers and partners receive 10 working days of paternity leave at full pay.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="Section 2",
                    quote=valid_quote,
                ),
                Citation(
                    doc_id="99_fabricated_policy",
                    section="1",
                    quote="Employees get 100 days of paternity leave.",
                ),
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="This sentence does not appear in the retrieved chunk.",
                ),
            ],
        ),
    )

    response = pipeline.ask("How much paternity leave do I get?")
    assert response.answered is True
    assert len(response.citations) == 1
    assert response.citations[0].doc_id == "08_parental_leave_policy"
    assert response.citations[0].section == "2"
    assert response.citations[0].quote == valid_quote


def test_refuses_when_all_citations_fail_validation(shared_embeddings) -> None:
    pipeline, _ = _make_pipeline(
        shared_embeddings,
        PolicyAnswer(
            reasoning="Model answered without grounded citations.",
            refused=False,
            answer="You get 30 days of paternity leave.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="Completely fabricated quote not in the document.",
                )
            ],
        ),
    )

    response = pipeline.ask("How much paternity leave do I get?")
    assert response.answered is False
    assert response.citations == []
    assert response.answer == REFUSAL_TEXT


def test_generator_raises_when_no_llm_provider_configured() -> None:
    settings = replace(load_settings(), llm_provider="none")
    generator = AnswerGenerator(settings)
    doc = Document(
        page_content="Fathers and partners receive 10 working days of paternity leave.",
        metadata={"doc_id": "08_parental_leave_policy", "section": "2"},
    )
    with pytest.raises(RuntimeError, match="No LLM provider configured"):
        generator.generate("How much paternity leave do I get?", [doc])
