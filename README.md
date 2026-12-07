# Company Policy Q&A Assistant

This project implements a LangChain-based Retrieval-Augmented Generation (RAG) assistant that answers employee questions from Kestrel Nova Ltd company policy documents using semantic retrieval, structured LLM output, and deterministic citation validation.

## 1) Setup (uv)

```bash
uv sync
cp .env.example .env
```

Edit `.env` to configure your LLM provider (`LLM_PROVIDER=openai` or `LLM_PROVIDER=azure`) along with its credentials, plus optional path and chunking/retrieval settings (`TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`).

- **OpenAI:** set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, and `OPENAI_MODEL` (defaults to `gpt-4o-mini`).
- **Azure OpenAI:** set `LLM_PROVIDER=azure`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` (base resource URL, e.g. `https://<resource>.openai.azure.com/`), `AZURE_OPENAI_API_VERSION`, and `AZURE_OPENAI_DEPLOYMENT_NAME`.

> **Note:** On the first run, `sentence-transformers/all-MiniLM-L6-v2` is downloaded from Hugging Face and cached locally. Once cached, offline embedding lookup can be forced with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## 2) Start API

```bash
uv run uvicorn api:app --host 0.0.0.0 --port "${PORT:-8000}"
```

The FastAPI service defaults to port `8000` and supports overriding via the `PORT` environment variable.

## 3) Launch Gradio UI

After syncing dependencies (`uv sync`) and configuring `.env`, start the interactive Gradio interface:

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
- **System Status Bar:** Displays the active LLM provider/model, indexed policy/section/chunk counts, and default `top_k`.

## 4) API contract

Endpoints:

- `GET /health` -> `{ "status": "ok" }`
- `POST /ask` -> request and response shapes defined in `API_CONTRACT.md`

Validation and errors:

- Missing, empty, malformed, or >1,000-character `question` returns `422` with `{ "error": "question missing, empty, or too long" }`
- Internal failures (such as a missing/unavailable LLM provider) return `500` with `{ "error": "internal server error" }`

## 5) Models & stack used

- **Framework:** LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-openai`)
- **Vector index:** LangChain `InMemoryVectorStore` (indexed in memory at startup from `POLICIES_DIR`)
- **Embeddings (`src/policy_rag/embeddings.py`):**
  - Local Hugging Face sentence-transformers model via `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) running on CPU with normalized embeddings (`normalize_embeddings=True`)
- **Generation (`src/policy_rag/generator.py`):**
  - Structured output chain: `ANSWER_PROMPT | llm.with_structured_output(PolicyAnswer)` (`reasoning`, `refused`, `answer`, `citations`)
  - Supports **OpenAI** (`ChatOpenAI`, `temperature=0`) and **Azure OpenAI** (`AzureChatOpenAI`, `temperature=0`)
  - Raises a clear `RuntimeError` if called without a configured LLM provider (returning HTTP `500` on `/ask` rather than a false refusal)

## 6) Design choices

- **Document splitting (`src/policy_rag/ingest.py`):**
  - Policy markdown files are split by top-level headings (`## N. Title`) to preserve `doc_id` (filename stem), `section` (section number), and `section_title` metadata required for citations.
  - Section documents are chunked with `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=700`, `CHUNK_OVERLAP=100`, separators `["\n- ", "\n", ". ", " "]`) and assigned sequential `chunk_id`s.
- **Semantic retrieval & metadata filtering (`src/policy_rag/vector_store.py`, `src/policy_rag/pipeline.py`):**
  - Uses vector similarity search over `InMemoryVectorStore` returning the top `top_k` (default `4`) chunks.
  - Optional `doc_ids` filtering is applied directly via the vector store's metadata `filter` predicate before top-`k` selection rather than fetching and post-filtering the entire corpus.
- **Structured generation & grounding (`src/policy_rag/prompts.py`, `src/policy_rag/generator.py`):**
  - Retrieved chunks are formatted as `<doc doc_id="..." section="...">...</doc>` blocks inside `<policy_context>`.
  - The LLM evaluates semantic grounding directly and emits a structured `PolicyAnswer` (`reasoning`, `refused`, `answer`, `citations`) without brittle stopword or token-overlap gates.
- **Deterministic citation validation & refusal (`src/policy_rag/pipeline.py`):**
  - Every citation returned by the LLM is checked against the `doc_id` values present in `selected_docs`, and its `quote` is verified word-for-word against the retrieved chunk text (ignoring markdown markers `**`, `#`, `` ` ``, bullet prefixes, and extra whitespace).
  - Unverified or duplicate citations are dropped, and the pipeline forces a clean refusal (`answered: false`, `answer: "The policy documents do not contain information about this."`, `citations: []`) whenever `draft.refused` is `true`, the answer is empty, or no verified citations remain.

## 7) Ingest and evaluate

Build ingestion manifest (`reports/ingest_manifest.json`):

```bash
uv run python scripts/ingest_docs.py
```

Run all 15 evaluation questions from `EVAL_QUESTIONS_PATH` and generate outputs (requires a configured LLM provider in `.env`):

```bash
uv run python scripts/evaluate.py
```

Generated files:

- `results.csv` (or the path configured via `RESULTS_CSV_PATH`)
- `reports/eval_results.json`
- `reports/eval_summary.md`

## 8) Tests

Run the full test suite (23 tests covering the FastAPI contract, structured grounding/refusal and citation validation, ingestion and metadata-filtered vector search, and the Gradio UI):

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
