from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gradio as gr

from .config import Settings, load_settings, provider_configured
from .schemas import AskResponse, Citation, QueryResult, RetrievedChunk

MAX_QUESTION_LENGTH = 1000

DEFAULT_EMPTY_CITATIONS = (
    "_Ask a policy question to inspect supporting citations and retrieved context._"
)
DEFAULT_READY_STATUS = "Ready. Ask a question about Kestrel Nova Ltd company policies."

EXAMPLE_QUESTIONS: list[list[str]] = [
    ["How many days of annual leave do I get after my probation ends?"],
    ["How much paternity leave do I get?"],
    ["I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit?"],
    ["Which days am I expected to be in the office?"],
    ["When do I need a medical certificate for sick leave?"],
    ["Can I bring my dog to the office?"],
]

CUSTOM_CSS = """
.policy-header {
    margin-bottom: 0.25rem;
}
.status-banner {
    padding: 0.65rem 0.9rem;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    font-size: 0.92rem;
}
.citations-panel {
    max-height: 560px;
    overflow-y: auto;
    padding: 0.75rem 0.9rem;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
}
"""


def format_policy_label(doc_id: str) -> str:
    """Turn a filename stem like '01_annual_leave_policy' into a readable label."""
    cleaned = re.sub(r"^\d+_", "", doc_id).replace("_", " ").strip()
    if not cleaned:
        return doc_id
    titled = " ".join(
        word.upper() if word.lower() in {"it", "hr", "qa"} else word.capitalize()
        for word in cleaned.split()
    )
    return f"{titled} ({doc_id})"


def discover_policy_choices(policies_dir: Path) -> list[tuple[str, str]]:
    """Discover available policy documents for filter dropdowns without loading embeddings."""
    if not policies_dir.exists():
        return []
    choices: list[tuple[str, str]] = []
    for path in sorted(policies_dir.glob("*.md")):
        doc_id = path.stem
        choices.append((format_policy_label(doc_id), doc_id))
    return choices


def _friendly_error_message(exc: Exception) -> str:
    """Convert backend exceptions into clear, actionable UI messages."""
    raw = str(exc).strip()
    lower = raw.lower()

    if isinstance(exc, TimeoutError) or "timed out" in lower or "timeout" in lower:
        return (
            "The model or retrieval backend timed out while answering your question. "
            "Please try again in a moment."
        )

    if isinstance(exc, ModuleNotFoundError):
        missing = getattr(exc, "name", None) or raw
        return (
            f"Missing backend dependency (`{missing}`). "
            "Install required packages with `uv add` / `uv sync` and restart the UI."
        )

    if any(
        token in lower
        for token in (
            "api key",
            "api_key",
            "authentication",
            "unauthorized",
            "401",
            "invalid_api_key",
        )
    ):
        return (
            "Authentication failed with the configured LLM provider. "
            "Check your API key and provider settings in `.env`."
        )

    if isinstance(exc, FileNotFoundError):
        return f"Policy files could not be located: {raw}"

    if raw:
        return f"Could not process your request: {raw}"
    return "An unexpected error occurred while querying the policy assistant."


def format_assistant_message(response: AskResponse) -> str:
    """Format the assistant chat bubble text with concise inline citation tags."""
    if not response.answered:
        return f"**Not found in policy documents**\n\n{response.answer}"

    lines = [response.answer.strip()]
    if response.citations:
        refs: list[str] = []
        seen: set[str] = set()
        for citation in response.citations:
            ref = f"`{citation.doc_id}#{citation.section}`"
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
        lines.append("")
        lines.append("**Sources:** " + ", ".join(refs))
    return "\n".join(lines)


def format_citations_markdown(
    response: AskResponse,
    retrieved_chunks: list[RetrievedChunk] | None = None,
) -> str:
    """Render supporting citations and retrieved chunk context for the inspector panel."""
    sections: list[str] = []

    if response.answered and response.citations:
        sections.append("### Supporting Citations")
        for idx, citation in enumerate(response.citations, start=1):
            label = format_policy_label(citation.doc_id)
            sections.append(
                f"**{idx}. {label}** — Section `{citation.section}`\n"
                f"> {citation.quote}"
            )
    elif not response.answered:
        sections.append("### Supporting Citations")
        sections.append(
            "_No supporting citations — the assistant refused because the retrieved "
            "policy text did not sufficiently answer this question._"
        )
    else:
        sections.append("### Supporting Citations")
        sections.append("_No citations returned._")

    chunks = retrieved_chunks or []
    if chunks:
        sections.append("---")
        sections.append(f"### Retrieved Context ({len(chunks)} chunks)")
        for idx, chunk in enumerate(chunks, start=1):
            title_part = f" — {chunk.section_title}" if chunk.section_title else ""
            snippet = chunk.text.strip()
            if len(snippet) > 420:
                snippet = snippet[:417].rstrip() + "..."
            sections.append(
                f"**Chunk {idx}** (`{chunk.doc_id}` · Section `{chunk.section}`{title_part} · "
                f"`{chunk.chunk_id}` · score `{chunk.score:.3f}`)\n\n"
                f"```text\n{snippet}\n```"
            )

    return "\n\n".join(sections)


def _extract_message_text(content: Any) -> str:
    """Extract plain text from either a string or Gradio 6 structured content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    if hasattr(content, "text"):
        return str(content.text)
    return str(content)


def _normalize_history(
    history: list[Any] | None,
) -> list[dict[str, str]]:
    """Copy and normalize Gradio 6 chat history messages into role/content dicts."""
    if not history:
        return []
    normalized: list[dict[str, str]] = []
    for item in history:
        if isinstance(item, dict) and "role" in item and "content" in item:
            normalized.append(
                {
                    "role": str(item["role"]),
                    "content": _extract_message_text(item["content"]),
                }
            )
        elif hasattr(item, "role") and hasattr(item, "content"):
            normalized.append(
                {
                    "role": str(item.role),
                    "content": _extract_message_text(item.content),
                }
            )
    return normalized


class PolicyUIService:
    """Decoupled controller connecting the Gradio UI to PolicyQAPipeline."""

    def __init__(
        self,
        *,
        pipeline: Any | None = None,
        pipeline_factory: Callable[[Settings], Any] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._pipeline = pipeline
        self._pipeline_factory = pipeline_factory or self._default_pipeline_factory
        self._init_error: str | None = None

    @staticmethod
    def _default_pipeline_factory(settings: Settings) -> Any:
        from .pipeline import PolicyQAPipeline

        return PolicyQAPipeline(
            policies_dir=settings.policies_dir,
            min_relevance_score=settings.min_relevance_score,
            settings=settings,
        )

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            self._pipeline = self._pipeline_factory(self.settings)
            self._init_error = None
            return self._pipeline
        except Exception as exc:  # pragma: no cover - exercised via unit tests
            self._init_error = _friendly_error_message(exc)
            raise

    def list_available_policies(self) -> list[tuple[str, str]]:
        if self._pipeline is not None and hasattr(self._pipeline, "list_policy_ids"):
            policy_ids = self._pipeline.list_policy_ids()
            if policy_ids:
                return [(format_policy_label(doc_id), doc_id) for doc_id in policy_ids]
        return discover_policy_choices(self.settings.policies_dir)

    def get_system_status(self) -> dict[str, Any]:
        provider = self.settings.llm_provider
        if provider == "openai" and provider_configured(self.settings):
            model_label = f"OpenAI (`{self.settings.openai_model}`)"
        elif provider == "azure" and provider_configured(self.settings):
            model_label = f"Azure OpenAI (`{self.settings.azure_openai_deployment_name}`)"
        elif provider in {"openai", "azure"}:
            model_label = f"{provider.capitalize()} configured without full credentials (extractive fallback)"
        else:
            model_label = "Extractive fallback (`LLM_PROVIDER=none`)"

        policy_count = len(discover_policy_choices(self.settings.policies_dir))
        section_count: int | None = None
        chunk_count: int | None = None
        if self._pipeline is not None:
            raw_docs = getattr(self._pipeline, "raw_docs", None)
            chunked_docs = getattr(self._pipeline, "chunked_docs", None)
            if raw_docs is not None:
                section_count = len(raw_docs)
                unique_ids = {
                    str(doc.metadata.get("doc_id", ""))
                    for doc in raw_docs
                    if getattr(doc, "metadata", None) and doc.metadata.get("doc_id")
                }
                if unique_ids:
                    policy_count = len(unique_ids)
            if chunked_docs is not None:
                chunk_count = len(chunked_docs)

        return {
            "model": model_label,
            "policy_count": policy_count,
            "section_count": section_count,
            "chunk_count": chunk_count,
            "default_top_k": self.settings.top_k,
            "init_error": self._init_error,
        }

    def format_system_status_markdown(self) -> str:
        info = self.get_system_status()
        parts = [
            f"**Generator:** {info['model']}",
            f"**Policies:** {info['policy_count']} docs",
        ]
        if info["section_count"] is not None:
            parts.append(f"**Sections:** {info['section_count']}")
        if info["chunk_count"] is not None:
            parts.append(f"**Chunks:** {info['chunk_count']}")
        parts.append(f"**Default `top_k`:** {info['default_top_k']}")
        summary = " &nbsp;|&nbsp; ".join(parts)
        if info["init_error"]:
            return f"{summary}\n\n**Backend notice:** {info['init_error']}"
        return summary

    def answer_question(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        top_k: int | None = None,
        selected_doc_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, str]], str, str, str]:
        """Handle a chat submission and return (history, cleared_input, citations_md, status_md)."""
        messages = _normalize_history(history)
        raw_question = question if isinstance(question, str) else ""
        stripped = raw_question.strip()

        if not stripped:
            return (
                messages,
                "",
                DEFAULT_EMPTY_CITATIONS if not messages else "_Enter a non-empty question to update citations._",
                "**Validation:** Please enter a policy question before submitting.",
            )

        if len(stripped) > MAX_QUESTION_LENGTH:
            return (
                messages,
                raw_question,
                "_Question exceeds the 1,000 character limit._",
                f"**Validation:** Question is too long ({len(stripped)}/{MAX_QUESTION_LENGTH} characters).",
            )

        effective_top_k = max(1, int(top_k)) if top_k is not None else self.settings.top_k
        doc_filter = [d for d in (selected_doc_ids or []) if d]

        try:
            pipeline = self._ensure_pipeline()
            started = time.perf_counter()
            if hasattr(pipeline, "ask_with_details"):
                result = pipeline.ask_with_details(
                    raw_question,
                    top_k=effective_top_k,
                    doc_ids=doc_filter or None,
                )
            else:
                response = pipeline.ask(raw_question)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
                result = QueryResult(
                    response=response,
                    retrieved_chunks=[],
                    latency_ms=latency_ms,
                )
        except Exception as exc:
            friendly = _friendly_error_message(exc)
            messages.append({"role": "user", "content": stripped})
            messages.append({"role": "assistant", "content": f"**Error:** {friendly}"})
            return (
                messages,
                "",
                f"### Error Details\n\n{friendly}",
                f"**Error:** {friendly}",
            )

        response = result.response
        messages.append({"role": "user", "content": stripped})
        messages.append(
            {"role": "assistant", "content": format_assistant_message(response)}
        )

        citations_md = format_citations_markdown(response, result.retrieved_chunks)

        filter_note = (
            f" · Filter: {len(doc_filter)} policy doc(s)" if doc_filter else " · All policies"
        )
        if response.answered:
            status_md = (
                f"**Grounded answer** · {len(response.citations)} citation(s) · "
                f"`top_k={effective_top_k}`{filter_note} · {result.latency_ms:.0f} ms"
            )
        else:
            status_md = (
                f"**Refused (out of policy scope)** · 0 citations · "
                f"`top_k={effective_top_k}`{filter_note} · {result.latency_ms:.0f} ms"
            )

        return messages, "", citations_md, status_md

    def clear_conversation(self) -> tuple[list[dict[str, str]], str, str, str]:
        return [], "", DEFAULT_EMPTY_CITATIONS, DEFAULT_READY_STATUS


def build_demo(service: PolicyUIService | None = None) -> gr.Blocks:
    """Build the interactive Gradio Blocks application."""
    ui_service = service or PolicyUIService()

    # Attempt eager initialization for accurate system metrics without crashing startup.
    try:
        ui_service._ensure_pipeline()
    except Exception:
        pass

    policy_choices = ui_service.list_available_policies()
    default_top_k = max(1, min(10, ui_service.settings.top_k))

    with gr.Blocks(title="Company Policy Q&A Assistant") as demo:
        gr.Markdown(
            "# Company Policy Q&A Assistant\n"
            "Ask questions about Kestrel Nova Ltd policies, verify grounded answers, "
            "and inspect supporting source citations and retrieved chunks.",
            elem_classes=["policy-header"],
        )

        system_status = gr.Markdown(
            value=ui_service.format_system_status_markdown(),
            elem_classes=["status-banner"],
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Policy Conversation",
                    height=460,
                    placeholder=(
                        "**Welcome!** Ask a company policy question below or pick an example."
                    ),
                    buttons=["copy", "copy_all"],
                )

                with gr.Row():
                    question_input = gr.Textbox(
                        label="Ask a policy question",
                        placeholder="e.g., How many days of annual leave do I get after probation?",
                        lines=2,
                        max_lines=4,
                        scale=5,
                    )

                with gr.Row():
                    ask_btn = gr.Button("Ask", variant="primary", scale=3)
                    clear_btn = gr.Button("Clear chat", variant="secondary", scale=1)

                gr.Examples(
                    examples=EXAMPLE_QUESTIONS,
                    inputs=[question_input],
                    label="Example Policy Questions",
                )

            with gr.Column(scale=2):
                with gr.Accordion("Retrieval Controls", open=True):
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        step=1,
                        value=default_top_k,
                        label="Max retrieved sources (top_k)",
                    )
                    policy_filter = gr.Dropdown(
                        choices=policy_choices,
                        value=[],
                        multiselect=True,
                        label="Filter by policy document (optional)",
                        info="Leave empty to search across all policy documents.",
                    )

                status_output = gr.Markdown(
                    value=DEFAULT_READY_STATUS,
                    elem_classes=["status-banner"],
                )

                citations_output = gr.Markdown(
                    value=DEFAULT_EMPTY_CITATIONS,
                    elem_classes=["citations-panel"],
                )

        def _handle_submit(
            question: str,
            history: list[dict[str, Any]] | None,
            top_k: int,
            selected_docs: list[str] | None,
        ) -> tuple[list[dict[str, str]], str, str, str, str]:
            updated_history, cleared_input, citations_md, status_md = (
                ui_service.answer_question(
                    question=question,
                    history=history,
                    top_k=top_k,
                    selected_doc_ids=selected_docs,
                )
            )
            return (
                updated_history,
                cleared_input,
                citations_md,
                status_md,
                ui_service.format_system_status_markdown(),
            )

        submit_inputs = [question_input, chatbot, top_k_slider, policy_filter]
        submit_outputs = [
            chatbot,
            question_input,
            citations_output,
            status_output,
            system_status,
        ]

        ask_btn.click(
            fn=_handle_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
            show_progress="minimal",
        )
        question_input.submit(
            fn=_handle_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
            show_progress="minimal",
        )
        clear_btn.click(
            fn=ui_service.clear_conversation,
            inputs=[],
            outputs=[chatbot, question_input, citations_output, status_output],
            show_progress="hidden",
        )

    return demo


def launch_ui(
    demo: gr.Blocks | None = None,
    *,
    server_name: str | None = None,
    server_port: int | None = None,
) -> None:
    """Launch the Gradio web interface."""
    app = demo or build_demo()
    host = server_name or os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    port = server_port or int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    app.launch(
        server_name=host,
        server_port=port,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
