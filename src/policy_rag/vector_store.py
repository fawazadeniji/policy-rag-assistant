from __future__ import annotations

from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class PolicyVectorStore:
    def __init__(self, embeddings: Embeddings) -> None:
        self.store = InMemoryVectorStore(embedding=embeddings)

    def index(self, documents: list[Document]) -> None:
        if documents:
            self.store.add_documents(documents)

    def search(
        self,
        query: str,
        k: int,
        *,
        doc_ids: Iterable[str] | None = None,
    ) -> list[tuple[Document, float]]:
        allowed = {d.strip() for d in doc_ids if d and d.strip()} if doc_ids else None
        filter_fn = (
            (lambda doc: str(doc.metadata.get("doc_id", "")) in allowed)
            if allowed
            else None
        )
        return self.store.similarity_search_with_score(query, k=k, filter=filter_fn)
