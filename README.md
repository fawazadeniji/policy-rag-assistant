# Company Policy Q&A Assistant

This project implements a LangChain-based Retrieval-Augmented Generation (RAG) assistant that answers employee questions from Kestrel Nova Ltd company policy documents and returns supporting verbatim citations.

## 1) Setup (uv)

```bash
uv sync
cp .env.example .env
```

Edit `.env` to configure paths, chunking/retrieval parameters (`TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`), and an optional LLM provider (`LLM_PROVIDER=none | openai | azure`).

> **Note:** On the first run, `sentence-transformers/all-MiniLM-L6-v2` is downloaded from Hugging Face and cached locally. Once cached, the assistant can run offline with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## 2) Start API

```bash
uv run uvicorn api:app --host 0.0.0.0 --port "${PORT:-8000}"
```

The FastAPI service defaults to port `8000` and supports overriding via the `PORT` environment variable.

## 3) Launch Gradio UI

After syncing dependencies (`uv sync`) and configuring `.env` (`cp .env.example .env`), start the interactive Gradio interface:

```bash
uv run python app.py
```

Alternatively, launch with Gradio hot-reload mode:

```bash
uv run gradio app.py
```

The UI is served at `http://127.0.0.1:7860` by default (configurable via `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT`).

UI features:

- **Conversational Q&A:** Multi-turn policy chat with grounded inline source tags (`doc_id#section`), explicit out-of-scope refusal handling, copy buttons, and a **Clear chat** reset button.
- **Source Citations & Context Inspector:** Displays verified citations (policy title, `doc_id`, section number, verbatim quote) alongside retrieved context chunks and similarity scores.
- **Retrieval Controls & Examples:** Includes quick-try example policy questions, a `top_k` retrieval slider (`1`–`10`), and an optional multi-select policy document filter.
- **System Status Bar:** Displays the active generator mode (OpenAI, Azure OpenAI, or extractive fallback), indexed policy/section/chunk counts, and default `top_k`.

## 4) API contract

Endpoints:

- `GET /health` -> `{ "status": "ok" }`
- `POST /ask` -> request and response shapes defined in `API_CONTRACT.md`

Validation and errors:

- Missing, empty, malformed, or >1,000-character `question` returns `422` with `{ "error": "question missing, empty, or too long" }`
- Internal failures return `500` with `{ "error": "internal server error" }`

## 5) Models & stack used

- **Framework:** LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-openai`)
- **Vector index:** LangChain `InMemoryVectorStore` (indexed in memory at startup from `POLICIES_DIR`)
- **Embeddings:**
  - Local Hugging Face sentence-transformers model via `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`), running on CPU with normalized embeddings (`normalize_embeddings=True`)
- **Generation (`src/policy_rag/generator.py`):**
  - **OpenAI (`LLM_PROVIDER=openai`):** LangChain `ChatOpenAI` at `temperature=0` (defaults to `OPENAI_MODEL=gpt-4o-mini`; requires `OPENAI_API_KEY`)
  - **Azure OpenAI (`LLM_PROVIDER=azure`):** LangChain `AzureChatOpenAI` at `temperature=0` (requires `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION`, and `AZURE_OPENAI_DEPLOYMENT_NAME`)
  - **Extractive fallback (`LLM_PROVIDER=none` or incomplete credentials):** Deterministically joins and cleans the deduplicated verbatim citation quotes extracted from the selected chunks, without making external LLM calls

## 6) Design choices

- **Document splitting (`src/policy_rag/ingest.py`):**
  - Policy markdown files are first split by top-level headings (`## N. Title`) to preserve `doc_id` (filename stem), `section` (section number), and `section_title` metadata required for citations.
  - Section documents are chunked with `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=700`, `CHUNK_OVERLAP=100`, separators `["\n- ", "\n", ". ", " "]`) and assigned sequential `chunk_id`s.
- **Embeddings (`src/policy_rag/embeddings.py`):**
  - Uses local `sentence-transformers/all-MiniLM-L6-v2` embeddings so semantic search runs locally with no external embedding API dependency or cost.
- **Retrieval & re-ranking (`src/policy_rag/pipeline.py`):**
  - Performs vector similarity search over an expanded candidate pool (`max(top_k * 4, 8)` chunks, or all chunks when filtering by `doc_ids`).
  - Re-ranks candidates by `(non-stopword lexical token overlap with question, vector similarity score)` and selects up to `top_k` (default `4`) chunks with positive overlap.
- **Citation grounding (`src/policy_rag/ingest.py`, `src/policy_rag/pipeline.py`):**
  - Extracts the highest-overlap exact line from each selected chunk (falling back to the first non-empty line) and deduplicates by `(doc_id, section, quote)`.
  - `doc_id` is the markdown filename stem and `section` is the top-level section number.
- **Refusal behavior (`src/policy_rag/pipeline.py`, `src/policy_rag/prompts.py`):**
  - Returns `answered: false`, `answer: "The policy documents do not contain information about this."`, and `citations: []` whenever:
    - the question is blank or no retrieved chunk has lexical token overlap;
    - extracted citations do not sufficiently overlap the question's non-stopword tokens (requires `>= 1` overlapping token for single-token questions, `>= 2` for multi-token questions); or
    - the generator returns empty text, the exact refusal string, or an answer with zero non-stopword overlap with the citations.

## 7) Ingest and evaluate

Build ingestion manifest (`reports/ingest_manifest.json`):

```bash
uv run python scripts/ingest_docs.py
```

Run all 15 evaluation questions from `EVAL_QUESTIONS_PATH` and generate outputs:

```bash
uv run python scripts/evaluate.py
```

Generated files:

- `results.csv` (or the path configured via `RESULTS_CSV_PATH`)
- `reports/eval_results.json`
- `reports/eval_summary.md`

## 8) Tests

Run the full test suite (18 tests covering the FastAPI contract, grounding/refusal, ingestion/vector store, and Gradio UI):

```bash
uv run pytest -q
```

If running offline with the embedding model already cached locally:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run pytest -q
```

## 9) Current evaluation summary

From the latest recorded run:

- correct answers: `11`
- correct refusals: `1`
- failures: `3`

Outcome details are in `reports/eval_summary.md` and per-question records in `reports/results.csv`.
