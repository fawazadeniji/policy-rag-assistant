# Company Policy Q&A Assistant

This project implements a LangChain-based Retrieval-Augmented Generation (RAG) assistant that answers employee questions from company policy documents and returns supporting citations.

## 1) Setup (uv)

```bash
uv sync
cp .env.example .env
```

## 2) Start API

```bash
uv run uvicorn api:app --host 0.0.0.0 --port 8000
```

The service defaults to port `8000` and supports overriding with `PORT`.

## 3) API contract

Endpoints:

- `GET /health` -> `{ "status": "ok" }`
- `POST /ask` -> request shape and response shape defined in `API_CONTRACT.md`

Validation and errors:

- Invalid/missing/empty/too-long question returns `422` with `{ "error": "question missing, empty, or too long" }`
- Internal failures return `500` with `{ "error": "internal server error" }`

## 4) Models used

- Retrieval framework: LangChain
- Vector index: LangChain `InMemoryVectorStore`
- Embeddings:
  - Default: local deterministic hashed embeddings (`HashEmbeddings`) for offline usage
  - Optional provider embeddings:
    - OpenAI embeddings (`text-embedding-3-small`)
    - Azure OpenAI embeddings
- Generation:
  - Optional LLM via LangChain (`ChatOpenAI` or `AzureChatOpenAI`) when configured
  - Deterministic extractive fallback when no LLM credentials are provided

## 5) Design choices

- Document splitting:
  - Policies are first split by top-level markdown sections (`## N. Title`) to preserve section metadata required by citations.
  - Section documents are chunked with `RecursiveCharacterTextSplitter` for retrieval efficiency.
- Retrieval:
  - Vector similarity search over chunks (`top_k` configurable).
  - Lexical overlap re-ranking improves precision for policy-specific terms.
- Refusal behavior:
  - If no relevant retrieval support is found, the assistant returns:
    - `answered: false`
    - `answer: "The policy documents do not contain information about this."`
    - `citations: []`
- Citation grounding:
  - Quotes are extracted as exact lines from retrieved chunks.
  - `doc_id` is the markdown filename stem.
  - `section` is the top-level section number from markdown headings.

## 6) Ingest and evaluate

Build ingestion report:

```bash
uv run python scripts/ingest_docs.py
```

Run all 15 evaluation questions and generate outputs:

```bash
uv run python scripts/evaluate.py
```

Generated files:

- `results.csv`
- `reports/eval_results.json`
- `reports/eval_summary.md`

## 7) Tests

```bash
uv run pytest -q
```

## 8) Current evaluation summary

From the latest run:

- correct answers: `11`
- correct refusals: `1`
- failures: `3`

Outcome details are in `reports/eval_summary.md` and per-question records in `results.csv`.
