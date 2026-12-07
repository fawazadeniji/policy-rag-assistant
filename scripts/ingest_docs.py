from __future__ import annotations

import json

from policy_rag.config import load_settings
from policy_rag.ingest import chunk_documents, load_policy_documents


def main() -> None:
    settings = load_settings()
    docs = load_policy_documents(settings.policies_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.reports_dir / "ingest_manifest.json"
    payload = {
        "documents": len(docs),
        "chunks": len(chunks),
        "policies_dir": str(settings.policies_dir),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "sample_chunks": [
            {
                "chunk_id": chunk.metadata.get("chunk_id", ""),
                "doc_id": chunk.metadata.get("doc_id", ""),
                "section": chunk.metadata.get("section", ""),
            }
            for chunk in chunks[:10]
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Loaded {len(docs)} section documents")
    print(f"Built {len(chunks)} retrieval chunks")
    print(f"Wrote manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
