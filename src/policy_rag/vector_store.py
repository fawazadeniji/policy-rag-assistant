from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


class PolicyVectorStore:
    def __init__(self, embeddings: Embeddings) -> None:
        self.store = InMemoryVectorStore(embedding=embeddings)

    def index(self, documents: list[Document]) -> None:
        if documents:
            self.store.add_documents(documents)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=k)
