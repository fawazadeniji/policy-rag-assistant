from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are a company policy assistant.
Only answer using the provided policy context.
If the context does not contain the answer, reply exactly with:
The policy documents do not contain information about this.
Do not invent policy details.
Keep answers concise and plain language.
"""


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "user",
            "Question:\n{question}\n\nPolicy context:\n{context}\n\n"
            "Return only the answer text.",
        ),
    ]
)
