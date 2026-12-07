from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from .config import Settings, provider_configured
from .prompts import ANSWER_PROMPT
from .schemas import PolicyAnswer

REFUSAL_TEXT = "The policy documents do not contain information about this."


class AnswerGenerator:
    def __init__(self, settings: Settings, *, chain: Any | None = None) -> None:
        self.settings = settings
        self.chain = chain if chain is not None else self._build_chain()

    def generate(self, question: str, docs: list[Document]) -> PolicyAnswer:
        if not docs:
            return PolicyAnswer(
                reasoning="No policy documents were retrieved.",
                refused=True,
                answer=REFUSAL_TEXT,
                citations=[],
            )

        if self.chain is None:
            raise RuntimeError(
                "No LLM provider configured. Set LLM_PROVIDER to 'openai' or "
                "'azure' with valid credentials in .env."
            )

        result = self.chain.invoke(
            {"question": question, "context": self._build_context(docs)}
        )
        if isinstance(result, PolicyAnswer):
            return result
        return PolicyAnswer.model_validate(result)

    def _build_chain(self) -> Any | None:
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
        else:
            llm = ChatOpenAI(
                api_key=self.settings.openai_api_key,
                model=self.settings.openai_model or "gpt-4o-mini",
                temperature=0,
            )

        return ANSWER_PROMPT | llm.with_structured_output(PolicyAnswer)

    def _build_context(self, docs: list[Document]) -> str:
        blocks = [
            f'<doc doc_id="{doc.metadata.get("doc_id", "unknown")}" '
            f'section="{doc.metadata.get("section", "?")}">\n'
            f"{doc.page_content.strip()}\n"
            "</doc>"
            for doc in docs
        ]
        return "\n\n".join(blocks)
