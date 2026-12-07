from __future__ import annotations

from policy_rag.config import load_settings
from policy_rag.embeddings import HashEmbeddings
from policy_rag.ingest import chunk_documents, load_policy_documents
from policy_rag.vector_store import PolicyVectorStore


def test_ingest_builds_documents_and_chunks() -> None:
    settings = load_settings()
    docs = load_policy_documents(settings.policies_dir)
    assert docs, "expected section documents from policy markdown files"

    chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=40)
    assert chunks, "expected chunked documents"

    first = chunks[0]
    assert "doc_id" in first.metadata
    assert "section" in first.metadata
    assert "chunk_id" in first.metadata


def test_vector_search_returns_relevant_doc() -> None:
    settings = load_settings()
    docs = load_policy_documents(settings.policies_dir)
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=80)

    store = PolicyVectorStore(HashEmbeddings(dimension=256))
    store.index(chunks)

    results = store.search("How much paternity leave do I get?", k=3)
    assert results

    doc_ids = {doc.metadata.get("doc_id") for doc, _ in results}
    assert "08_parental_leave_policy" in doc_ids
