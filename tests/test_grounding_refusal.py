from __future__ import annotations

from policy_rag.config import load_settings
from policy_rag.pipeline import PolicyQAPipeline


def test_refusal_for_out_of_scope_question() -> None:
    settings = load_settings()
    pipeline = PolicyQAPipeline(
        policies_dir=settings.policies_dir,
        min_relevance_score=settings.min_relevance_score,
        settings=settings,
    )

    response = pipeline.ask("Can I bring my dog to the office?")
    assert response.answered is False
    assert response.citations == []
    assert (
        response.answer == "The policy documents do not contain information about this."
    )


def test_citation_quote_exists_in_source_file() -> None:
    settings = load_settings()
    pipeline = PolicyQAPipeline(
        policies_dir=settings.policies_dir,
        min_relevance_score=settings.min_relevance_score,
        settings=settings,
    )

    response = pipeline.ask("How much paternity leave do I get?")
    assert response.answered is True
    assert response.citations

    citation = response.citations[0]
    source_file = settings.policies_dir / f"{citation.doc_id}.md"
    source_text = source_file.read_text(encoding="utf-8")
    assert citation.quote in source_text
