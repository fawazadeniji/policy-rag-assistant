from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from .config import Settings, provider_configured
from .prompts import ANSWER_PROMPT

REFUSAL_TEXT = "The policy documents do not contain information about this."


class AnswerGenerator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chain = self._build_chain()

    def generate(
        self,
        question: str,
        docs: list[Document],
        preferred_quotes: list[str] | None = None,
    ) -> str:
        if not docs:
            return REFUSAL_TEXT

        context = self._build_context(docs)

        if self.chain is not None:
            text = self.chain.invoke({"question": question, "context": context}).strip()
            if text:
                return text

        # Fallback extractive response if no model is configured.
        source_quotes = (
            preferred_quotes if preferred_quotes else [doc.page_content for doc in docs]
        )
        quotes = [self._clean(q) for q in source_quotes if q]
        quotes = [q for q in quotes if q]
        if not quotes:
            return REFUSAL_TEXT
        return " ".join(dict.fromkeys(quotes))

    def _build_chain(self):
        if not provider_configured(self.settings):
            return None

        if self.settings.llm_provider == "azure":
            llm = AzureChatOpenAI(
                api_key=self.settings.azure_openai_api_key,
                azure_endpoint=self.settings.azure_openai_endpoint,
                api_version=self.settings.azure_openai_api_version,
                azure_deployment=self.settings.azure_openai_deployment_name,
                temperature=0,
            )
        elif self.settings.llm_provider == "openai":
            llm = ChatOpenAI(
                api_key=self.settings.openai_api_key,
                model=self.settings.openai_model or "gpt-4o-mini",
                temperature=0,
            )
        else:
            return None

        return ANSWER_PROMPT | llm | StrOutputParser()

    def _build_context(self, docs: list[Document]) -> str:
        blocks: list[str] = []
        for doc in docs:
            doc_id = doc.metadata.get("doc_id", "unknown")
            section = doc.metadata.get("section", "?")
            blocks.append(f"[{doc_id}#{section}]\n{doc.page_content.strip()}")
        return "\n\n".join(blocks)

    def _clean(self, text: str) -> str:
        cleaned = text.strip().removeprefix("- ")
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
        return cleaned
