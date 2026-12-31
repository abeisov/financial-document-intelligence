# Financial Document Intelligence

Grounded financial document Q&A and verification pipeline built with FastAPI, RAGFlow, an external reranker, and Qwen with server-side citation, quote, and number checks.

> [Русская версия (краткое описание)](README.ru.md)

## Who uses this and why it matters

Financial Document Intelligence helps financial analysts, auditors, credit reviewers, and engineers query financial statements, contracts, and spreadsheets while verifying that model answers stay grounded in the source text. Rather than returning unchecked summaries, the tool separates observed facts from interpretation, attaches chunk IDs and page references, verifies verbatim quotes, checks every reported number against retrieved excerpts, and returns `insufficient_evidence` when data is missing.

The project is maintained by Anuar Beisov (`@abeisov`, Primary maintainer). Current work focuses on stabilizing the RAGFlow web workflow and the staged CLI verification harness; planned next steps include scanned-document OCR verification, cross-platform test fixtures, and multilingual UI and prompt support.

## Tech Stack

All dependencies come from [`requirements.txt`](requirements.txt):

- **Runtime**: Python 3.10+
- **Web API & Server**: FastAPI (`fastapi>=0.115,<1`), Uvicorn (`uvicorn>=0.34,<1`), Pydantic v2 (`pydantic>=2,<3`), `python-multipart`
- **Frontend**: Static HTML, CSS, and vanilla JavaScript (`web/static/`) — no frontend build step (UI copy and LLM prompts are currently in Russian; the web interface header uses the `FinScope` label)
- **Document Processing & Test Fixtures**: `pypdf>=5` (digital PDF page extraction in CLI), `reportlab>=4,<5` (synthetic test report generation)
- **External APIs (`requests>=2.32,<3`)**:
  - **RAGFlow HTTP API** (`/api/v1/datasets`, `/documents`, `/chunks`, `/retrieval`) for document storage, async parsing, indexing, and hybrid retrieval
  - **Qwen** (OpenAI-compatible Chat Completions endpoint) for structured JSON Q&A (`temperature=0.0`, `enable_thinking=False`)
  - **External Reranker** (`/rerank`-style JSON endpoint returning `results[{index, relevance_score|score}]`)
  - **External Embedder** (OpenAI-compatible Embeddings endpoint) — used by the CLI pipeline; in web mode, RAGFlow uses its own configured default embedding model
- **Configuration & Testing**: `python-dotenv`, `pytest`, `httpx`
- **Optional Hosting**: Vercel Python ASGI entry point (`api/index.py`, `vercel.json`, `.vercelignore`)

## Architecture

The repository provides two complementary workflows over the same grounding primitives:

### 1. Web MVP (`src/web.py`, `src/ragflow_client.py`, `src/web_analysis.py`, `src/security.py`, `web/static/`)

1. **Dataset selection**: Create or choose a RAGFlow dataset via `/api/datasets`.
2. **Upload & async parsing**: Upload one file per request (`.pdf`, `.doc`, `.docx`, `.txt`, `.md`, `.csv`, `.xls`, `.xlsx`, `.ppt`, `.pptx`, `.png`, `.jpg`, `.jpeg`; size limited by `MAX_UPLOAD_MB`, default `4` MB) via `POST /api/documents`. RAGFlow parses and indexes it asynchronously; the browser polls `GET /api/documents/{dataset_id}/{document_id}`.
3. **Retrieval & reranking**: `POST /api/ask` retrieves up to 12 candidate chunks from RAGFlow hybrid search (`similarity_threshold=0.15`, `vector_similarity_weight=0.35`, `keyword=True`), deduplicates them, and reranks them with the external reranker to select the top 5 excerpts.
4. **Grounded generation & verification**: Qwen receives only those 5 excerpts and returns structured JSON (`sufficient`, `answer`, `observed_facts`, `interpretation`, `citations`). The server then verifies:
   - every cited `source_id` belongs to the retrieved context;
   - every `quote` matches the source excerpt after HTML stripping and whitespace/punctuation normalization;
   - every numeric token in `answer`, `observed_facts`, and `interpretation` appears in the source excerpts (`src/answering.py:numbers_in`);
   - answers without valid citations are downgraded to `sufficient=false`.

#### HTTP Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Serves the single-page web UI (`web/static/index.html`) |
| `GET /api/docs` | FastAPI OpenAPI / Swagger UI |
| `GET /api/health` | Returns boolean service configuration flags, defaults, upload limit, and auth status (never exposes keys; stays public even when Basic Auth is enabled) |
| `GET /api/datasets` | Lists accessible RAGFlow datasets |
| `POST /api/datasets` | Gets or creates a RAGFlow dataset (appends a random 6-hex suffix on shared-instance name collisions) |
| `POST /api/documents` | Validates extension/size, uploads document to RAGFlow, and starts parsing |
| `GET /api/documents/{dataset_id}/{document_id}` | Polls parsing status, progress, and chunk/token counts (redacts tokens and long hex IDs from progress messages) |
| `POST /api/ask` | Runs retrieval -> rerank -> Qwen -> grounding validation |

### 2. CLI Verification & Fallback Pipeline (`src/cli.py`, `src/pipeline.py`)

A 9-stage terminal pipeline that validates the end-to-end chain locally using `pypdf` extraction, line-aware page chunking (`TARGET_CHARS=700`, `OVERLAP_CHARS=140`), in-memory cosine embedding search (`top_k=8`), external reranking (`top_n=3`), Qwen structured answers for four financial control questions plus one absent-fact negative control, and artifact safety checks (`artifacts/analysis.json`, `artifacts/test_report.json`):

`preflight` -> `extraction` -> `chunking` -> `embedding_search` -> `reranking` -> `qwen_answers` -> `citations` -> `no_outside_knowledge` -> `artifact_safety`

### Repository Layout

```text
.
├── api/index.py                 # Vercel ASGI entry point re-exporting src.web:app
├── scripts/make_test_pdf.py     # Generates fictional 5-page test PDF and data/ground_truth.json
├── src/
│   ├── answering.py             # CLI Qwen prompting, numeric tokenizer, and grounding checks
│   ├── chunking.py              # Line-aware page chunking with overlap and page IDs
│   ├── cli.py                   # CLI entry point (python -m src.cli)
│   ├── clients.py               # HTTP clients for Qwen, embedder, reranker, and RAGFlow ping
│   ├── config.py                # .env loader and secret collector for artifact leak checks
│   ├── extract.py               # Digital PDF text extraction via pypdf
│   ├── pipeline.py              # 9-stage PASS/FAIL verification runner
│   ├── ragflow_client.py        # RAGFlow v1 API client with credential/ID redaction
│   ├── retrieval.py             # In-memory cosine index and external reranking wrapper
│   ├── security.py              # Optional HTTP Basic Auth middleware (APP_PASSWORD)
│   ├── web.py                   # FastAPI application and HTTP routes
│   └── web_analysis.py          # Upload validation, chunk normalization, rerank, and grounding
├── tests/                       # Offline unit/API tests and opt-in live tests (RUN_LIVE=1)
├── web/static/                  # Static frontend (index.html, app.js, styles.css)
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
└── vercel.json                  # Vercel Python function config (maxDuration=60)
```

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/abeisov/financial-document-intelligence.git
cd financial-document-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Fill in `.env` (never commit `.env` or real financial documents):

- `QWEN_URL`, `QWEN_API_KEY`, `QWEN_MODEL` — full OpenAI-compatible Chat Completions endpoint URL (for example, `https://<provider>/v1/chat/completions`), API key, and model ID
- `EMBEDDER_URL`, `EMBEDDER_API_KEY`, `EMBEDDER_MODEL` — full OpenAI-compatible Embeddings endpoint URL (for example, `https://<provider>/v1/embeddings`), API key, and model ID (required for the CLI pipeline)
- `RERANKER_URL`, `RERANKER_API_KEY`, `RERANKER_MODEL` — full Reranker endpoint URL (for example, `https://<provider>/v1/rerank`), API key, and model ID
- `RAGFLOW_URL`, `RAGFLOW_API_KEY` — RAGFlow base URL (for example, `https://<your-ragflow-host>`; the client appends `/api/v1/...`) and API key
- `RAGFLOW_DATASET_NAME` (default: `financial-documents`), `RAGFLOW_CHUNK_METHOD` (default: `naive`)
- `APP_USER` (default: `admin`), `APP_PASSWORD` (optional; enables HTTP Basic Auth for all routes except `/api/health`)
- `MAX_UPLOAD_MB` (default: `4`; can be raised locally; kept at `4` for Vercel's 4.5 MB request body limit)

> **Note on RAGFlow**: Configure a default embedding model in your RAGFlow workspace before uploading documents.
> **Note on `OCR_*` variables**: `OCR_API_KEY`, `OCR_URL`, `OCR_MODEL`, and `OCR_TEST_IMAGE_URL` appear in `.env.example` as planned configuration and are not yet wired into `src/`.

### 3. Run the web application

```bash
uvicorn src.web:app --reload
```

Open `http://127.0.0.1:8000` (API docs: `http://127.0.0.1:8000/api/docs`).

### 4. Run the CLI verification pipeline

```bash
python scripts/make_test_pdf.py          # generates data/test_financial_report.pdf and data/ground_truth.json
python -m src.cli                        # runs all 9 stages and writes artifacts/*.json
python -m src.cli --pdf path/to/file.pdf # run against a custom PDF (currently expects data/ground_truth.json)
python -m src.cli --json                 # print full report as JSON
```

Exit codes: `0` (PASS), `1` (FAIL), `2` (PDF file not found).

> **Known limitation**: `scripts/make_test_pdf.py` currently loads macOS system fonts from `/System/Library/Fonts/Supplemental/Arial.ttf` and `Arial Bold.ttf`. On Linux or Windows, adjust `FONT_DIR` before running the fixture generator.

### 5. Run tests

```bash
pytest              # offline unit, grounding, security, and FastAPI smoke tests
RUN_LIVE=1 pytest   # also runs @pytest.mark.live integration tests against configured APIs
```

### Optional: Deploy on Vercel

`api/index.py` exports `app` for Vercel's Python/FastAPI preset, and `vercel.json` sets `maxDuration` to `60` seconds while excluding `tests/`, `data/`, `artifacts/`, and `scripts/`. Configure all required variables in Vercel Project Settings -> Environment Variables, and set `APP_PASSWORD` to protect public deployments. Because Vercel serverless functions have a 4.5 MB request body limit and a read-only filesystem outside `/tmp`, keep `MAX_UPLOAD_MB=4` and run the CLI artifact pipeline locally.

## Current Limitations

- UI labels, system prompts, and the synthetic test report are currently in Russian; responses are requested in Russian.
- Single-user access model (optional HTTP Basic Auth via `APP_PASSWORD`, no user accounts or database).
- OCR for scanned PDFs/images is planned (`MVP_SPEC.md`) and not yet implemented in `src/`.
- The tool does not provide investment or credit recommendations.

## How to Report Issues

Open an issue at [GitHub Issues](https://github.com/abeisov/financial-document-intelligence/issues) with:

- mode (`web` or `cli`), OS, and Python version;
- steps to reproduce and expected vs. actual behavior;
- sanitized logs or API responses (**never** include API keys, `Authorization` headers, passwords, or confidential financial documents).

For security vulnerabilities, please report privately via the repository's GitHub Security Advisories tab (`Security -> Advisories`) rather than opening a public issue.

## Contributing

Contributions are welcome, especially around cross-platform test fixtures, OCR verification, English/multilingual prompts, and grounding edge cases.

1. Fork the repository and create a feature branch from `main`.
2. Keep changes focused and run `pytest` locally before opening a pull request.
3. Follow the project's grounding and safety rules:
   - never commit `.env`, API keys, tokens, or real client documents;
   - preserve citation, quote, and number grounding checks;
   - keep observed document facts separated from model interpretation and avoid investment/credit recommendations.
4. Open a pull request describing what changed and how it was tested.

## License

MIT License — see [`LICENSE`](LICENSE) for details.
