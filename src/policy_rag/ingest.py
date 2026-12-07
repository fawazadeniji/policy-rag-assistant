from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SECTION_HEADER_RE = re.compile(r"^##\s+(\d+)\.\s+(.+)$", re.MULTILINE)


def load_policy_documents(policies_dir: Path) -> list[Document]:
    """Load policy markdown files as section-level LangChain documents."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    docs: list[Document] = []
    for path in sorted(policies_dir.glob("*.md")):
        doc_id = path.stem
        content = path.read_text(encoding="utf-8")
        sections = _split_by_top_level_section(content)
        for section in sections:
            docs.append(
                Document(
                    page_content=section["text"],
                    metadata={
                        "doc_id": doc_id,
                        "section": section["section"],
                        "section_title": section["title"],
                        "source": str(path),
                    },
                )
            )
    return docs


def chunk_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Create retrieval-friendly chunks while preserving document metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n- ", "\n", ". ", " "],
    )

    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{idx:04d}"
    return chunks


def _split_by_top_level_section(text: str) -> list[dict[str, str]]:
    matches = list(SECTION_HEADER_RE.finditer(text))
    sections: list[dict[str, str]] = []

    for idx, match in enumerate(matches):
        section_num = match.group(1).strip()
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue

        sections.append(
            {
                "section": section_num,
                "title": title,
                "text": body,
            }
        )
    return sections
