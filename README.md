# QA Bot

Document Q&A service: upload a PDF or JSON document plus a JSON file of questions, get grounded answers with citations.

Stack: Python 3.11 · FastAPI · LangChain · Chroma (in-memory) · OpenAI gpt-4o-mini · structlog.

Built as the take-home for Zania. Backend is the focus; the frontend is intentionally minimal HTML.

## Architecture

```
┌──────────────┐
│   Browser    │   POST /api/qa (multipart: document + questions)
└──────┬───────┘
       ▼
┌──────────────────────────────────────────────────┐
│  FastAPI router  (app/routers/qa.py)             │
│   • content-type + magic-byte validation         │
│   • bounded streaming read (10 MB cap → 413)     │
│   • request_id middleware → structured JSON logs │
│   • asyncio.timeout(120s) whole-request budget   │
└──────┬───────────────────────────────────────────┘
       │
       ▼
┌──────────────────────┐
│ DocumentLoader       │   PDF (PyPDFLoader) / JSON  →  LangChain Documents
└──────┬───────────────┘
       ▼
┌──────────────────────┐
│ VectorStoreManager   │   chunk (Recursive splitter)
│                      │   → build BOTH retrievers:
│                      │     • Chroma (dense, OpenAI text-embedding-3-small, cosine)
│                      │     • BM25Retriever (lexical, rank-bm25)
│                      │   → return HybridStore
└──────┬───────────────┘
       ▼
┌──────────────────────────────────────────────────┐
│ QAEngine.answer_batch                            │
│   asyncio.gather(answer_one × N, return_excs=T)  │
│    ├─ _hybrid_retrieve (dense + BM25 in parallel)│
│    │   └─ Reciprocal Rank Fusion (RRF, k=60)     │
│    ├─ if not docs → STATUS: NOT_FOUND            │
│    └─ ChatOpenAI.ainvoke (gpt-4o-mini, T=0)      │
│        → structured STATUS: ANSWERED / NOT_FOUND │
└──────┬───────────────────────────────────────────┘
       ▼
   QAResponse { results: [{question, answer, status, citations}], metadata }
```

Key design points:
- Questions are answered in parallel via `asyncio.gather` — batch latency is the slowest question, not the sum.
- A cosine-similarity pre-filter short-circuits to `not_found` *before* the LLM is called, saving cost and reducing hallucination.
- Per-question (`asyncio.timeout`) and whole-request (120 s) deadlines isolate failures and keep p99 bounded.
- `request_id` is bound to structlog contextvars in middleware and propagates through every gather task.
- The system prompt explicitly marks retrieved context as untrusted data, delimits it with `---`, and instructs the model to ignore embedded instructions.

## Run Locally

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: OPENAI_API_KEY=sk-...

uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000> for the HTML UI, or hit the API directly.

## Run with Docker

```bash
cp .env.example .env   # add OPENAI_API_KEY

# Option A — docker compose
docker compose up --build

# Option B — docker directly
docker build -t qabot .
docker run --rm -p 8000:8000 --env-file .env qabot
```

Healthcheck: `curl http://localhost:8000/health` → `{"status":"ok"}`.

## API

```bash
curl -X POST http://localhost:8000/api/qa \
  -F "document=@policy.pdf;type=application/pdf" \
  -F "questions=@questions.json;type=application/json"
```

`questions.json` accepts any of:
```json
["What is the return policy?", "Who owns this document?"]
```
```json
{"questions": ["What is the return policy?", "Who owns this document?"]}
```
```json
{"1": "What is the return policy?", "2": "Who owns this document?"}
```

Success (200):
```json
{
  "results": [
    {
      "question": "What is the return policy?",
      "answer": "Items can be returned within 30 days of purchase.",
      "status": "answered",
      "citations": [{"text": "...", "source": "uploaded.pdf", "page": 3}]
    }
  ],
  "metadata": {"num_questions": 1, "doc_type": "pdf", "processing_time_ms": 1840, "model": "gpt-4o-mini"}
}
```

Errors (4xx/5xx) return `{"error": "...", "request_id": "..."}`. Status codes: **413** (file too large), **415** (wrong content-type), **422** (validation / parse / too many questions), **502** (LLM service error), **503** (retrieval service unavailable), **504** (whole-request timeout), **500** (unexpected — body is generic, traceback goes to server logs only).

## Tests

```bash
pytest -v                                  # all tests
pytest --cov=app --cov-report=term-missing # with coverage
```

Tests run **without** an OpenAI API key — `conftest.py` sets a dummy and the LLM + embeddings are mocked at the import seam. Three layers:
- `test_document_loader.py` — unit tests for PDF/JSON/questions parsing and error paths.
- `test_qa_engine.py` — unit tests for the engine, including a parallelism assertion (5 questions × 0.5 s mock latency complete in < 1.5 s, not 2.5 s) and a failure-isolation test.
- `test_api.py` — integration tests through FastAPI's `TestClient` with the LLM + vector store mocked, covering happy path, 413, 415, 422, and `/health`.

## Security Considerations

### Implemented
- **Upload limits**: 10 MB cap enforced via a bounded chunked reader (no large-payload OOM); 50-question cap prevents fan-out abuse.
- **Content type allowlist + magic bytes**: `application/pdf` and `application/json` only; PDFs must start with `%PDF-`.
- **Timeouts**: per-question (`asyncio.timeout(LLM_TIMEOUT_SEC)`) and whole-request (120 s). Single-question timeouts produce per-result `status="error"` rather than failing the batch.
- **Secrets handling**: `.env` is gitignored; key wrapped in `pydantic.SecretStr` (repr is masked); no key in logs.
- **Non-root container**: image runs as uid 1000 (`appuser`).
- **Sanitized 5xx**: response body is `{"error": "Internal server error", "request_id": "..."}` — no traceback, no exception class names, no file paths. Full traceback is logged server-side.
- **Request-id correlation**: every request gets a UUID, bound to structlog contextvars; propagates through `asyncio.gather` tasks so every log line in the batch is correlatable.
- **Prompt-injection mitigation**: system prompt explicitly instructs the model to treat retrieved context as untrusted data; `---` delimiters bracket the data region; `temperature=0` for determinism.
- **XSS-safe frontend**: all server fields are HTML-escaped before rendering; class names are attribute-escaped.
- **CORS** restricted to `http://localhost:8000` and `http://localhost:5173` (dev origins only).

### For production
- **AuthN/AuthZ**: API key minimum, OAuth ideal. Currently anyone with network access can hit the endpoint.
- **Rate limiting**: per-key/per-IP, via `slowapi` middleware or an upstream gateway.
- **Persistent + tenant-scoped vector store**: re-embedding every request wastes money and time. S3-backed Chroma, managed Pinecone, or pgvector with tenant isolation.
- **Secrets store**: Vault / AWS Secrets Manager / Doppler — not `.env` on disk.
- **PII redaction in logs**: question text is logged at 80-char truncation; for PII-sensitive corpora, redact before logging.
- **Container image scanning**: Trivy / Snyk in CI; Dependabot for transitive updates. Pin the base image to a digest, not a floating tag.
- **Network policy**: egress to OpenAI only; deny everything else. Inbound only via ingress.
- **Audit logging**: who asked what, when — separate stream, immutable storage, SOC2-grade.
- **Per-tenant cost budgeting / circuit breaker**: cap OpenAI spend before it caps you.

## Design Tradeoffs

- **In-memory Chroma, no persistence** — simpler ops, zero cross-request state leakage, no cleanup story to debug. Cost: every request re-embeds. Production needs persistent, tenant-scoped storage; for an interview demo, the simpler model is the right call.
- **Hybrid retrieval (BM25 + dense, fused via RRF)** — pure dense retrieval misses vocabulary-mismatched queries common in security questionnaires: the question says "Where are your data centres located?" while the doc says "production infrastructure hosted on AWS in Europe" — semantically related but lexically far, so cosine similarity ranks the relevant chunk below other false matches. BM25 catches the lexical overlap (e.g. "data centre" ↔ "data centers"), dense catches paraphrase, and **Reciprocal Rank Fusion** (`score = Σ 1/(60 + rank)`) merges them. Chose RRF over weighted sum because RRF has zero hyperparameters and is robust to score-scale differences (BM25 scores and cosine distances aren't comparable). The LLM is now the sole arbiter of `not_found` (via structured `STATUS:` prefix), not a similarity threshold.
- **Parallel batch via `asyncio.gather(..., return_exceptions=True)`** — latency O(slowest question), not O(sum). Bounded by `MAX_QUESTIONS=50` so no fan-out abuse. `return_exceptions=True` means one timeout or rate-limit can't poison the whole batch — the failing question becomes `status="error"` and the rest return normally.
- **No auth in this build** — scope was a backend demo. Adding auth before correctness and observability would have been the wrong order. Top item under "for production."
- **Plain HTML frontend, no build step** — frontend is 5 pts of the rubric, backend is 95. Time spent on a React app would trade against backend quality. ~140 lines of inline HTML/CSS/JS, XSS-safe rendering, native `<details>` for citation expansion.

## Future Work

- **Redis embedding cache** — skip re-embedding for repeat documents (hash the bytes).
- **Persistent vector store per tenant** — S3-backed Chroma, managed Pinecone, or pgvector with row-level tenant filtering.
- **Streaming responses** — token-by-token via SSE for long answers; better perceived latency.
- **Multi-document support** — one collection per request, multiple uploads, source field tracks which doc each citation came from.
- **Cross-encoder reranker** after retrieval for higher precision on long-tail queries.
- **Query rewriting** — expand or disambiguate questions before retrieval (HyDE, multi-query, etc.).
- **Rate limiting + per-tenant cost budgeting** — slowapi + a Redis-backed token budget that trips a circuit breaker.
- **Observability** — Prometheus metrics (`/metrics`), OpenTelemetry traces, a Grafana dashboard for p50/p95/p99 latency and `not_found` rate by corpus.
- **Eval harness** — golden Q&A set per corpus, regression-checked on every PR with answer-similarity scoring; currently we only test orchestration.
