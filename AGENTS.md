# AGENTS.md - TechQA RAG repository map

This file is the navigation and operating guide for coding agents working in this repository. It was verified against commit `ae9e0f6` on 2026-12-30.

The project is a local TechQA retrieval-augmented generation (RAG) service: FastAPI + Qdrant + `google/embeddinggemma-2` + a BGE cross-encoder on the backend, and a Next.js workspace with validated OpenUI presentation on the frontend. The system answers only from retrieved evidence, validates citations in code, verifies answers with a separate model call, and withholds or asks for clarification when support is incomplete.

Treat the implementation, tests, and saved artifacts as the source of truth over prose in README or this file. When architecture changes, update this file and the affected tests together.

## Contents

1. [Quick orientation](#1-quick-orientation)
2. [Repository map](#2-repository-map)
3. [End-to-end request architecture](#3-end-to-end-request-architecture)
4. [Retrieval subsystem](#4-retrieval-subsystem)
5. [Generation and verification subsystem](#5-generation-and-verification-subsystem)
6. [Storage, ingestion, and index lifecycle](#6-storage-ingestion-and-index-lifecycle)
7. [Frontend workspace and OpenUI contract](#7-frontend-workspace-and-openui-contract)
8. [Evaluation suite](#8-evaluation-suite)
9. [Tests and CI](#9-tests-and-ci)
10. [Configuration and common commands](#10-configuration-and-common-commands)
11. [Known limits and traps for agents](#11-known-limits-and-traps-for-agents)
12. [Verification record](#12-verification-record)

## 1. Quick orientation

### Find the right starting file

| If the task is about... | Start in... | Also inspect... |
|---|---|---|
| HTTP API, SSE events, sessions, answer cache, feedback endpoint | `rag_app/api.py` | `rag_app/state.py`, `tests/test_app_api.py`, `tests/test_v1_acceptance.py` |
| Dense retrieval, reranking, evidence packing, source shaping | `rag_app/retriever.py` | `scripts/context_selection.py`, `scripts/retrieval.py`, `tests/test_app_retriever.py` |
| Writer/verifier prompts, citation contract, provider transport | `rag_app/generation.py` | `tests/test_app_generation.py`, `rag_app/presentation.py` |
| OpenUI generation or answer rendering | `rag_app/presentation.py`, `frontend/src/lib/verified-ui-contract.ts`, `frontend/src/lib/verified-ui.tsx` | `frontend/src/components/workspace.tsx`, `frontend/tests/genui-contract.test.mjs` |
| Next.js routes, proxy behavior, browser state | `frontend/src/app/api/`, `frontend/src/components/workspace.tsx` | `frontend/src/lib/request-origin.ts`, `frontend/package.json` |
| Qdrant import, index updates, rollback, backup/restore | `rag_app/indexes.py`, `scripts/manage_index.py`, `scripts/import_qdrant.py` | `rag_app/storage.py`, `tests/test_index_lifecycle.py` |
| HTML parsing, chunking, dataset audit | `scripts/ingest_html.py`, `scripts/chunking.py`, `scripts/audit_techqa.py` | `tests/test_ingest_html.py`, `tests/test_chunking.py` |
| Deterministic regression reports and comparisons | `scripts/eval_suite.py` | `evaluations/fixtures/offline_demo.json`, `tests/test_eval_suite.py` |
| RAGAS collection, scoring, budgets, judge cache | `scripts/eval_ragas.py`, `scripts/eval_budget.py` | `tests/test_ragas_eval.py` |
| Component/workflow evaluation collectors | `scripts/eval_layers.py` | `scripts/eval_ragas.py`, `tests/test_ragas_eval.py` |
| LangSmith import, traces, user feedback, reviewed feedback cases | `rag_app/tracing.py`, `rag_app/feedback.py`, `scripts/publish_langsmith.py`, `scripts/feedback_cases.py` | `rag_app/observability.py`, `tests/test_tracing.py`, `tests/test_feedback.py`, `tests/test_langsmith_export.py` |
| Test or CI failures | `.github/workflows/ci.yml`, `tests/`, `frontend/tests/` | `requirements-test.txt`, `frontend/package.json` |

### Core invariants

- Only approved answers leave the API. Final statuses are `answered`, `needs_clarification`, and `insufficient_evidence`; provider errors are streamed as an `error` event, not a final answer.
- Writer drafts are private. The writer returns status, answer, and citations; Python validates the citation contract; a separate verifier call checks support and completeness.
- Non-answers are canonicalized and never expose draft text. Empty evidence returns `insufficient_evidence` without a provider call.
- State is session-scoped. Answer caching, feedback snapshots, and conversation memory are bounded in memory; history survives only in-process and is cleared on session end or expiry.
- The index fails closed. A managed index with missing `active.json` must not silently serve the legacy import; stale builds cannot be activated.
- Retrieval evidence and source coordinates come from the source store only after Qdrant payload identity checks. References are never inserted into model context.
- Offline tests must not make live model, Qdrant, or LangSmith calls. They use injected providers, in-memory Qdrant, temporary SQLite stores, and an autouse fixture disabling tracing.
- `.gitignore` is a publication allowlist, not a normal ignore list. Any new tracked root, `rag_app/`, `scripts/`, `tests/`, `frontend/`, or `evaluations/` file must also be added there or Git will ignore it.

## 2. Repository map

### Root and CI

| File | Contents |
|---|---|
| `README.md` | User-facing overview, benchmark summary, local setup, index operations, and operating scope. |
| `AGENTS.md` | This agent map; the allowlist entry in `.gitignore` is required to track it. |
| `.env.example` | Documented server-side environment template. See section 10 for additional variables read by code. |
| `compose.yaml` | Single local Qdrant service (`qdrant/qdrant:v1.16.3`) bound to `127.0.0.1:6333` with a named volume. |
| `requirements-app.txt` | Serving dependencies: FastAPI, Uvicorn, Qdrant client, sentence-transformers, PyTorch, Transformers, Tokenizers, HTTPX, dotenv, LangSmith. |
| `requirements-test.txt` | Offline test dependencies, including FastAPI, Qdrant client, Tokenizers, NumPy, RAGAS, OpenAI, Instructor, LangChain community, and LangSmith. |
| `requirements-ragas.txt` | Separate evaluation environment with RAGAS and the local embedding/runtime dependencies. |
| `requirements-ingestion.txt` | Docling and HTML parsing dependencies. |
| `requirements-chunking.txt` | Pinned `tokenizers==0.23.2`. |
| `models-embeddings.json` | Pinned model manifests for `gemma2`, `bge_m3`, and `qwen3`, including revisions, file sizes, and LFS hashes. Serving uses the `gemma2` entry. |
| `pytest.ini` | Pytest discovery root: `testpaths = tests`. |
| `.gitignore` | Publication allowlist plus runtime ignores. Critical when adding files. |
| `.github/workflows/ci.yml` | Python 3.13 and Node 22 CI jobs with offline environment flags. |

### Backend package: `rag_app/`

| File | Responsibility |
|---|---|
| `rag_app/api.py` | FastAPI app factory `create_app(...)`, lazy dependency construction, `/health/live`, `/health/ready`, `/ask` SSE worker, `/session/end`, `/feedback`, request limits, pipeline cache fingerprint, metrics emission. |
| `rag_app/state.py` | In-memory `SessionStore` with recent exchanges plus rolling summary, and session-scoped `AnswerCache` with TTL, byte, and entry caps. |
| `rag_app/generation.py` | Provider transport (`GroqREST`, `configured_provider`), strict JSON-schema conversion, retry/quota/deadline logic, `ConversationResolver`, `history_summarizer`, `AnswerGenerator` writer/verifier flow, citation checks, prompt version, schemas. |
| `rag_app/retriever.py` | `Retriever`: local Gemma query encoding, query and reranker SQLite caches, exact Qdrant search, BGE scoring, shared RRF, evidence packing, source shaping, index identity and asset checks. |
| `rag_app/presentation.py` | Generates and validates optional OpenUI from the approved answer using the same bounded provider transport; falls back to verified text on any failure. |
| `rag_app/indexes.py` | `IndexManager`: source/index validation, adoption, staged add/update/delete with vector reuse, atomic activation, stale-build rejection, source helpers. |
| `rag_app/storage.py` | `SourceStore`: SQLite `documents` and `chunks` tables, atomic prepared-artifact load, read-only mode, JSON record retrieval. |
| `rag_app/observability.py` | `persist_run`: content-free JSONL metrics under `data/app/metrics/`, bounded rotation/retention, opt-in private trace files under `RAG_TRACE_DIR`. |
| `rag_app/tracing.py` | Optional LangSmith spans (`trace_span`), token/cost normalization (`model_usage`), deterministic evaluation thread identity, cached client. |
| `rag_app/feedback.py` | Private local feedback snapshots (`0600`) and best-effort LangSmith feedback sync using one stable feedback ID per run. |

### Scripts: `scripts/`

| File | Responsibility |
|---|---|
| `scripts/audit_techqa.py` | Pinned TechQA archive verification, safe extraction, dataset/span/section/overlap audit; also exports `ROOT`, `RAW`, `sha256`, `stats`, `normalized_question` used by other scripts. |
| `scripts/ingest_html.py` | Docling HTML-to-Markdown conversion with resumable per-document cache, table-header repetition, structured prose/table/code chunking, exact raw-text coordinate mapping, prepared artifact output. |
| `scripts/chunking.py` | Source-preserving recursive/section chunking with tokenizer offsets, token budgets, overlap, and answer-coverage calculations. |
| `scripts/baseline.py` | Whole-body BM25 baseline, grouped question split generation (`seed=42`, whole groups), and retrieval metric helpers. |
| `scripts/retrieval.py` | Shared rank fusion `rrf`, older offline `pack_context` helper, and offline retrieval summary aggregation. |
| `scripts/context_selection.py` | Serving evidence logic: metadata classification, `rerank_candidates` (dense + cross-encoder RRF), and `pack_evidence` with budget, per-document cap, document count cap, document leads, notes, and diagnostics. |
| `scripts/eval_embeddings.py` | Pinned embedding/BM25/RRF retrieval benchmark, GPU-only dense evaluation, resumable vector cache, model asset verification, dense/hybrid predictions and metrics. |
| `scripts/import_qdrant.py` | Validates prepared artifacts and vector cache, builds `data/source.sqlite3`, and upserts 99,697 chunk vectors into Qdrant while excluding 120 trailing query vectors. |
| `scripts/manage_index.py` | CLI for `adopt`, `status`, `validate`, `stage`, `activate`, `backup`, and `restore`; prepares changed documents with the same HTML parser; builds encoder identity from model/parser/chunker/tokenizer hashes. |
| `scripts/eval_ragas.py` | `collect` saved answers for a fixed training tuning cohort and `run` RAGAS metrics with request budgets, judge cache, deterministic thread metadata, and explicit metric states. |
| `scripts/eval_budget.py` | Cross-process token-value ledger with file lock and standard-route pricing, used when `EVAL_BUDGET_FILE` is set. |
| `scripts/eval_layers.py` | Collects supplied-evidence component cases and real API workflow cases (follow-up, same-session cache, session clear) for RAGAS. |
| `scripts/eval_suite.py` | Deterministic `report` and `compare` CLI over saved case files/directories; citation contract, gold-document hit, outcome counts, judge flags, reference-claim coverage, paired regressions. |
| `scripts/eval_review.py` | Human-review scorecard workflow: `template` creates blank case rows; `summarize` validates scores against the case manifest and emits a text-free aggregate with explicit denominators and unreviewed counts. |
| `scripts/check_benchmarks.py` | Offline validator for `evaluations/results/techqa_benchmarks.json`: section presence, outcome sums, citation denominators, evidence-coverage arithmetic, latency fields, and review counts. |
| `scripts/publish_langsmith.py` | Imports saved measurements and RAGAS verdicts into a LangSmith dataset/experiment with no new model calls; supports recorded retrieval/generation/token usage child spans and feedback metrics. |
| `scripts/feedback_cases.py` | Human review workflow: `approve`, `export` approved feedback as a private RAGAS cohort, and `sync` pending LangSmith feedback. |

### Frontend: `frontend/`

| File | Responsibility |
|---|---|
| `frontend/src/app/page.tsx` | Renders the `Workspace` client component. |
| `frontend/src/app/layout.tsx` | App metadata, local Geist fonts, global CSS imports. |
| `frontend/src/app/globals.css` | Workspace layout and answer/source/feedback styling, responsive and reduced-motion rules. |
| `frontend/src/app/genui.css` | OpenUI component styling for cards, procedures, configuration rows, tables, tabs, notices, code blocks, and citations. |
| `frontend/src/components/workspace.tsx` | Browser state machine: submit question, parse SSE, show live stages/evidence, validate/fallback OpenUI, cancel, regenerate, new session, feedback, run details, source list. |
| `frontend/src/lib/verified-ui-contract.ts` | Zod schemas for allowed components and limits, system prompt generator, `inspectUi` parser/validator that extracts visible text and cited source IDs (including hidden tabs). |
| `frontend/src/lib/verified-ui.tsx` | OpenUI component renderer bound to approved sources, Markdown citation links, copy buttons, step review checkboxes, tabs, and error boundary fallback. |
| `frontend/src/lib/withholding-copy.ts` | Maps safe non-answer reason codes to specific clarification/withholding messages; falls back to generic status copy when a reason is absent or unknown. |
| `frontend/src/lib/provider-copy.ts` | Provider-aware display names, privacy notice, and presentation-status label helpers for Groq, TokenHarbor, and unknown/other providers. |
| `frontend/src/lib/request-origin.ts` | Same-origin check; falls back to the request host when `APP_ORIGIN` is unset so Next's localhost normalization does not break browser requests. |
| `frontend/src/app/api/ask/route.ts` | Validates request, proxies `/ask` to FastAPI as SSE, forwards cookies and selected headers. |
| `frontend/src/app/api/status/route.ts` | Proxies upstream `/health/ready` into frontend status, including `provider` (falls back to a `direct_<provider>` prefix when needed). |
| `frontend/src/app/api/feedback/route.ts` | Validates origin/size and proxies feedback including cookies. |
| `frontend/src/app/api/session/end/route.ts` | Proxies session clearing and Set-Cookie headers. |
| `frontend/src/app/api/ui-spec/route.ts` | Returns the OpenUI system prompt and component schema library. |
| `frontend/src/app/api/ui-validate/route.ts` | Validates origin, payload size, sources, and OpenUI syntax/content using `inspectUi`; returns 422 for invalid content. |
| `frontend/tests/genui-contract.test.mjs` | Node contract tests for UI validation, hidden-tab verification, rejected actions/state, prompt content, origin behavior, withholding copy, and provider-aware labels. |
| `frontend/tests/genui-fixtures.json` | Sample OpenUI procedure/tabs fixtures for manual/browser checks; not imported by the Node contract test. |
| `frontend/package.json` | Next/React/OpenUI/Zod dependencies and scripts `dev`, `build`, `start`, `lint`, `typecheck`, `test:genui`. |
| `frontend/next.config.ts` | Next standalone output outside Vercel, allowed local dev origin, Turbopack root/minify settings. |
| `frontend/eslint.config.mjs`, `frontend/tsconfig.json` | Next core-web-vitals/TypeScript ESLint config and strict TypeScript config with `@/*` alias. |

### Tests and evaluation artifacts

| Path | Contents |
|---|---|
| `tests/test_app_api.py` | API SSE, session/cache isolation, origin/input validation, private fields, error safe messages, index reload, evidence-before-answer ordering. |
| `tests/test_app_generation.py` | Writer/verifier outcomes, citation checks, schema strictness, provider retry/quota/error behavior, role separation, TokenHarbor transport, resolver/summarizer. |
| `tests/test_app_retriever.py` | Exact search, offline metadata/evidence behavior, reranker batching/cache policy, caches, index identity, fail-closed activation, trace handoffs. |
| `tests/test_app_presentation.py` | Presentation approval/fallback, cited-source-only verification, role separation. |
| `tests/test_app_state.py` | Session expiry/compaction/summarization and answer-cache scope/eviction/byte bounds. |
| `tests/test_app_storage.py` | Source store round trip and rollback on invalid prepared input. |
| `tests/test_baseline.py`, `tests/test_retrieval.py`, `tests/test_chunking.py`, `tests/test_context_selection.py` | Grouping/BM25/retrieval metrics, RRF/packing, tokenizer offsets/coverage, metadata/evidence/rerank edge cases. |
| `tests/test_ingest_html.py`, `tests/test_embeddings.py`, `tests/test_embeddings_structured.py` | HTML conversion/chunking, model input formatting, resumable encoder cache, rank ties, structured coverage status. |
| `tests/test_eval_suite.py` | Deterministic report redaction, citation/outcome checks, cohort/judge guards, claim coverage, path traversal rejection. |
| `tests/test_eval_review.py` | Human scorecard template/overwrite protection, status/value validation, clear/unreviewed denominator handling, membership/duplicate rejection, and private-text redaction. |
| `tests/test_check_benchmarks.py` | Published benchmark summary passes; inconsistent outcome sums, denominators, coverage, latency, and review counts are rejected. |
| `tests/test_ragas_eval.py` | Training-only selection, metric input boundaries, request budget/retries, skipped/error/undefined states, judge cache draws, controlled RAGAS aggregation, collectors, budget ledger, metric trace verbosity. |
| `tests/test_index_lifecycle.py`, `tests/test_import_qdrant.py`, `tests/test_observability.py` | Index adoption/staging/reuse/rollback/failure validation, restore cleanup, and orphan cleanup; cache path validation; retention and opt-in private traces. |
| `tests/test_feedback.py`, `tests/test_tracing.py`, `tests/test_langsmith_export.py` | Session-bound private feedback, stable cloud sync, reviewer approval/export, trace nesting/failure isolation/token usage, replay import behavior. |
| `tests/test_v1_acceptance.py` | End-to-end controlled search/verify/cache/follow-up/regenerate/clear flow and bounded admission with private drafts. |
| `evaluations/fixtures/offline_demo.json` | Synthetic two-case fixture for the zero-call deterministic CLI; explicitly not TechQA quality evidence. |
| `evaluations/overview.svg` | Conceptual evaluation-layer diagram (shipped/opt-in/partial); prose can lag newer results. |
| `evaluations/results/techqa_benchmarks.json` | Current benchmark summary: owner-reported quality table, V8 held-out retrieval, V8 24-case answer sample, latency comparison, exact-repeat smoke test. |
| `evaluations/results/retrieval_baseline_v1.json` | Historical 97-query offline retrieval replay (article Recall@5/@10 and reference word-run proxy). |
| `evaluations/results/techqa_pilot_v1.json` | Three-case RAGAS pilot with explicit judge settings, cache replay count, flagged metrics, and limits. |
| `evaluations/results/techqa_wide_v5.json` | 30-case wide training run with raw RAGAS results, partial scoring, generation errors, and review flags. |
| `evaluations/results/generation_v6.json` | 30-case prompt comparison; 28 controlled Groq cases plus two separately labeled TokenHarbor fallback cases; historical outcomes and paired semantic rows. |
| `evaluations/results/layered_audit_10.json` | Ten-case component/pipeline/workflow audit, judge sanity checks, historical v5/v6 rescore, workflow contracts, budget, limitations, structured reasoning recheck. |
| `evaluations/results/observability_v1.json` | 12-case observability batch with outcomes, operations, and quota-failure limitations. |
| `evaluations/results/v1_acceptance.json` | Local V1 acceptance: context replay, lifecycle, verifier canaries, targeted live cases, browser checks, operating bounds, verification counts. |

## 3. End-to-end request architecture

```text
Browser workspace
  -> POST /api/ask (Next route: origin/body checks, cookie and SSE proxy)
  -> POST /ask (FastAPI)
     -> origin/input validation, session lookup/create, rate limit, admission slot
     -> serial worker thread
     -> exact standalone answer-cache fast path (skip resolver on hit)
     -> optional follow-up resolution (dependent questions)
     -> contextual exact answer-cache lookup
     -> Retriever.retrieve: Gemma query vector -> exact Qdrant search -> BGE rerank -> RRF -> evidence packing
     -> AnswerGenerator.generate: writer -> Python citation check -> verifier
     -> optional OpenUI presentation generation and validation
     -> session history update, answer-cache put (answered only), feedback snapshot
     -> SSE stages/evidence/final/error/done
  -> browser revalidates OpenUI and renders it, or falls back to canonical Markdown
```

### API surface (`rag_app/api.py`)

| Endpoint | Behavior |
|---|---|
| `GET /health/live` | Process liveness: `{"status": "ok"}`. |
| `GET /health/ready` | Validates provider configuration, local retriever assets, and active index identity; returns 503 with a safe reason on failure. Ready responses include `presentation`, `provider`, and (for full checks) index/tracing details. With an injected retriever in tests, returns ready directly. |
| `POST /ask` | Pydantic request `{question: 1..8000 chars, regenerate: bool=false}`. Returns `text/event-stream`; blank/whitespace question is rejected 422; bad origin 403. |
| `POST /session/end` | Origin-checked session clear; clears session, answer cache, and feedback snapshot entries, deletes the `techqa_session` cookie. |
| `POST /feedback` | Strict body `{request_id: UUID, helpful: bool, comment: <=2000 chars}`. Only the owning current session can rate a retained run; returns 404 otherwise. |

SSE event sequence on `/ask`:

| Event | Payload |
|---|---|
| `stage` | `{stage, message?}` for queued, searching, selected evidence, writing/verifying, follow-up resolution, presentation, and model progress stages. |
| `evidence` | `{sources}` arrives before generation/final; never includes an answer or draft. |
| `final` | Approved result: `status`, `answer`, `citations`, `sources`, `metrics`, `request_id`, presentation status/optional `openui`, optional `langsmith_url`. |
| `error` | Safe `{message, request_id, metrics, langsmith_url}`; includes error category but never raw draft/provider text. |
| `done` | `{}` terminal sentinel. |

`create_app(retriever=None, generator=None, resolver=None, provider=None)` supports dependency injection for tests. When `generator` is injected with the default resolver/provider, provider-backed summarizer/token counter/presentation are not initialized; the injected components are used directly. With default arguments, dependencies are created lazily, the session summarizer and BGE token counter are attached, and the default retriever reloads if `data/indexes/active.json` changes.

### Limits, sessions, and caches

- Per-client ask limit: 10 requests per rolling 60 seconds for both session key and client IP key (each ask counts against both).
- Admission: up to 5 concurrent admitted requests (`BoundedSemaphore(5)`), but actual retrieval/generation is serialized behind one lock. Queue wait is 30 seconds; total request deadline is 180 seconds (passed to provider as a shared deadline).
- Session store: opaque URL-safe cookie from `secrets.token_urlsafe(32)`, 30-minute idle expiry, 256-session cap, last 6 exchanges kept verbatim, 4,000-token recent-history budget, 1,000-token summary budget. Compaction calls the injected summarizer; cancelled/failed updates do not commit history.
- Answer cache: in-memory, session-scoped, TTL 86,400 seconds, 512 entries, 1 GiB bytes cap. Only `answered` results are stored. Identity includes resolved question, dependent conversation context, pipeline fingerprint, index identity, provider/model, prompt version, max output tokens, and thinking mode. For sessions with history and a resolver, `/ask` first looks up the raw question as a standalone identity; a hit returns the cached standalone answer without calling the resolver. On a miss it resolves the follow-up, then uses the contextual identity. `regenerate=true` or explicit regeneration text bypasses the cache.
- Feedback snapshots: in-memory bounded store (TTL 1,800 seconds, 256 entries, 32 MiB) keyed by session and request ID; persistent records under `data/app/feedback/` include question, resolved question, answer, sources, private trace, versions, and feedback.
- Pipeline fingerprint (`pipeline_version`) hashes runtime code (`rag_app/*.py`, `scripts/context_selection.py`, `frontend/src/lib/*`), `models-embeddings.json`, `data/indexes/active.json`, and selected data manifests when present. Prompt version is tracked separately in generation.
- Retriever caches live in SQLite at `data/app/retrieval_cache.sqlite`: query vectors capped at 2,048 rows; pair scores capped at 50,000 rows.

## 4. Retrieval subsystem

### Runtime path (`rag_app/retriever.py`)

1. Validate that the question is a non-empty string; initialize metrics and start retrieval tracing.
2. Format the query with the Gemma query prefix from `models-embeddings.json` (`task: question answering | query: `), check/reuse the query-vector cache, otherwise encode on CPU with local `google/embeddinggemma-2` (revision `f9972ac22e696a105c482202646979e33e4b5a1e`), normalize, and verify dimension 768, finite values, and unit norm.
3. Search Qdrant with exact search (`SearchParams(exact=True)`) for the active collection, limit 100, payload included. The default collection is `techqa_html_v1_gemma2`; QDRANT_URL defaults to `http://127.0.0.1:6333`.
4. For each point, require matching `corpus_version` (`html_v1`), non-empty `chunk_id`, and when a manifest is active, matching `index_build_id`. Load the chunk and document from `SourceStore` and reject payload/source document mismatches.
5. Rerank substantive candidates only: metadata-looking chunks are excluded from the cross-encoder, and at most the first 20 substantive candidates are scored. The BGE reranker is pinned to revision `2cfc18c9415c912f9d8155881c133215df768a70`, CPU float32, max length 512, sorted into length-ordered batches (default batch size 8; `RAG_RERANKER_BATCH_SIZE`, `RAG_RERANKER_SORT_BY_LENGTH`). Scores are mapped back to original candidate order and individually cached by reranker policy (including batching settings), question, and passage.
6. Fuse dense order and cross-encoder order with reciprocal rank fusion (`k=60`, one-based ranks, deduplicated branches). Metadata chunks are appended after fused substantive chunks. Diagnostic counts include dense, primary, metadata, and reranked candidate counts.
7. Pack evidence with the serving packer: 4,096 BGE-token budget, at most 5 primary passages per document, at most 8 documents, metadata skipped, document leads included when eligible (opening prose <= 768 tokens), and qualifying following notes attached when they fit. Overlaps are merged transitively; see `scripts/context_selection.py` for exact behavior.
8. Return `sources` numbered `S1`, `S2`, ... with `id`, `document_id`, `chunk_id`, `title`, `url` (from `metadata.canonicalUrl`), and excerpt `text`, plus `selected_passages`, candidate/ranked IDs, candidate-document map, packed context, tokens, and metrics (`embed_ms`, `search_ms`, `rerank_ms`, `pack_ms`, cache counts, selector hash).

Important constants and behaviors:

- Required assets live under `data/models/hub/`; Gemma files are checked against pinned sizes/hashes from `models-embeddings.json`, and the reranker uses the pinned default snapshot path/revision with file hashes included in its cache policy. The reranker directory can be overridden with `RAG_RERANKER_DIR` (absolute or relative to project root).
- The packaged serving path is CPU reranking. Apple GPU/MPS reranking is only a benchmark candidate in the saved artifacts, not wired into `rag_app/retriever.py`.
- There are two different packers. `scripts/retrieval.py::pack_context` is the older offline 2,048-token helper used by `eval_embeddings.py`; `scripts/context_selection.py::pack_evidence` is the current serving/offline-audited packer with metadata and document-lead handling.
- `Retriever.index_identity()` reads one Qdrant payload and requires its `index_build_id` to match the manifest/build key; with a managed manifest it also compares collection point count to manifest chunk count.
- If `data/indexes/` contains build manifests but `active.json` is absent, `Retriever()` raises instead of serving `data/source.sqlite3`. Legacy serving is allowed only when no managed build manifests exist.

### Offline retrieval benchmark (`scripts/eval_embeddings.py`)

- Supports `--model bm25|gemma2|bge_m3|qwen3` and chunk variants `recursive_256`, `recursive_512`, `section_256`, `section_512`, `structured_512`; `structured_512` requires `representation=structured_html_v1`.
- Dense/hybrid evaluation requires CUDA in the benchmark and verifies pinned model assets; it never silently falls back to CPU. Gemma2 FP16 is rejected.
- The embedding cache at `data/embedding_cache/<cache_key>/` stores `state.json` and a memmap `vectors.npy`; keys cover formatted texts, verified assets, software, device, dtype, TF32 setting, encoder implementation hash, attention, batch size, token budget, and length-sorting flag. Resumption validates finished rows and row identity.
- Outputs go to `data/retrieval_runs/<model>_<variant>_<tag>/` and include config, metrics, candidate/predictions artifacts. Dense/hybrid results also require a compatible `bm25_<variant>_<tag>` run for the same chunks and query set.

## 5. Generation and verification subsystem

### Providers and transport (`rag_app/generation.py`)

- Default provider is Groq (`RAG_LLM_PROVIDER=groq`), model `openai/gpt-oss-120b`, API key from `GROQ_API_KEY` or alias `GROK_API_KEY`. Requests use OpenAI-compatible `/chat/completions`, strict JSON schema response format, `reasoning_effort=low`, `max_completion_tokens=1500`, timeout capped at 75 seconds.
- TokenHarbor (`RAG_LLM_PROVIDER=tokenharbor`) uses `TOKENHARBOR_API_KEY`, `TOKENHARBOR_BASE_URL` (default `https://tokenharbor.ai/v1`), `TOKENHARBOR_MODEL` (default `deepseek-v4.1-flash:free`), `max_tokens=6000`, timeout 90 seconds capped at 120, and `thinking` selected by `RAG_THINKING` (`disabled` by default).
- Prompts are split into a system message (`SYSTEM_RULES` plus task instructions) and a JSON user message containing dynamic data. The model sees the question, evidence, draft, or history as untrusted data, not system instructions.
- The local schema dialect is converted to strict provider JSON Schema: lowercase types, `additionalProperties=false`, and every property required. Writer citation enum is restricted to supplied source IDs.
- Transport retries at most 3 attempts for HTTP 429 or 5xx, with `Retry-After` buffering and minimum delays; 402 and other client failures are not retried. Quota headers are remembered to pace a subsequent call. `GenerationError.category` records categories such as `http_402`, `http_429`, `quota_deadline`, `request_deadline`, `transport_*`, `output_truncated`, `invalid_response`, `invalid_answer_shape`, `invalid_verification_shape`, and `invalid_citations`.
- Every HTTP attempt is recorded in `provider.attempts`; each successful response also appends usage (`prompt_tokens`, `output_tokens`, reasoning/cached tokens, latency, provider/model, thinking) to `provider.usage`. API final/error metrics include these records.

### Conversation handling

- `ConversationResolver` runs only when the session has prior exchanges and a resolver is configured. It receives original question plus summary and recent exchanges, and returns `{dependent, question, needs_clarification}`. If not dependent, the original question is preserved exactly. If clarification is needed, `/ask` emits a canonical clarification response and does not retrieve or generate.
- `history_summarizer` compresses older exchanges while preserving product names, versions, errors, constraints, corrections, and conflicts. SessionStore keeps a copy during compaction so failed/cancelled updates do not corrupt history.
- Exact standalone repeats are served from the pre-resolver cache fast path, so they make zero model calls. A raw question that was previously answered as a contextual/dependent follow-up is not present under the standalone identity and still runs through the resolver and contextual cache lookup. Contextual cache identity changes when the session context changes, so a repeated dependent follow-up can resolve and generate again.

### Writer, citation contract, and verifier

`AnswerGenerator` clears its private trace for each generation and runs at most one writer and one verifier call (no repair loop):

1. No evidence or no source IDs returns canonical `insufficient_evidence` with no provider call.
2. Writer receives JSON `{question, evidence}` with instructions to answer only from labeled evidence, cover all requested parts, preserve applicability/version conditions, cite factual claims with `[S#]`, and withhold without solution steps when support or detail is missing.
3. Writer output must have status in `answered|needs_clarification|insufficient_evidence`, a string answer (must be non-empty when `status=answered`), and a list of string citations. Non-answer statuses are replaced with canonical safe messages and empty citations.
4. If the writer supplied valid citation IDs but no inline `[S#]` markers, code appends those writer-selected IDs in brackets without adding claims. Then `_citation_error` requires at least one inline marker, non-empty citations, every inline ID in supplied IDs, and every inline ID listed in the citations array. Failure raises `GenerationError(category='invalid_citations')`.
5. Verifier receives the question, full evidence, and draft. Schema fields: `verdict`, `supported`, `complete`, `missing_steps`, `version_conflicts`, `findings`, `unsupported_claims`. Any non-empty `unsupported_claims` forces verdict `evidence_gap` with `supported=false`, `complete=false`.
6. Release only if `verdict=complete`, `supported=true`, `complete=true`, and `missing_steps`, `version_conflicts`, and `unsupported_claims` are all empty. `findings` is informational and may be non-empty. `verdict=clarify` or any `version_conflicts` returns canonical `needs_clarification`; every other failure returns canonical `insufficient_evidence`.
7. Non-answer results include a safe `withholding_reason` code: `no_evidence`, `writer_insufficient_evidence`, `writer_needs_clarification`, `clarification_required`, `version_conflict`, `unsupported_claims`, `unsupported_answer`, `missing_steps`, `incomplete_answer`, or `evidence_gap`. Injected follow-up clarification uses `followup_clarification_required`. `/ask` copies the code to the final result and safe metrics; the workspace maps it to specific non-answer copy in `frontend/src/lib/withholding-copy.ts` without exposing drafts.
8. `AnswerGenerator.trace` stores private stage records (`stage`, milliseconds, result/error type) for diagnostics and optional private traces; it is never included in the released answer. `PROMPT_VERSION` is `strict_v8_concise_task_scope`; change it when prompts change so answer-cache identity changes.

### OpenUI presentation (`rag_app/presentation.py`)

- Runs only for `answered` results when `ENABLE_GENUI` is `1` (default) and a runtime provider is configured. Injected test generators skip presentation.
- Fetches the system prompt from `frontend` at `UI_INTERNAL_URL` (default `http://127.0.0.1:3000`) via `/api/ui-spec`; asks the same provider for `{openui}`; posts `{openui, sources}` to `/api/ui-validate`; requires non-empty cited IDs that are a subset of approved answer citations; then verifies only cited sources and the visible text against the approved answer via the generator verifier.
- Any invalid layout, invalid citation set, unverified meaning, provider error, or dependency error returns `None` and records a safe `metrics.presentation_error`; the canonical verified answer remains the fallback. Presentation time is recorded in `metrics.presentation_ms`.

## 6. Storage, ingestion, and index lifecycle

### Required local artifacts (ignored by Git)

| Path | Purpose |
|---|---|
| `data/raw/techqa/` | Pinned TechQA archive/extracted inputs and `source.json` manifest. |
| `data/runs/html_v1/documents.json` | Prepared document text and metadata. |
| `data/runs/html_v1/structured_512/chunks.jsonl` | Ordered structured chunks with offsets and search text. |
| `data/retrieval_runs/gemma2_structured_512_html_v1/config.json` | Prepared embedding-run manifest: source/chunk hashes, cache key, query membership. |
| `data/embedding_cache/<cache_key>/state.json` and `vectors.npy` | Complete verified vector cache: 99,697 chunks followed by 120 tuning-query vectors. |
| `data/tokenizers/bge_wordpiece/` | Pinned reference tokenizer and `source.json` hash record. |
| `data/models/hub/models--google--embeddinggemma-2/snapshots/<revision>/` | Local Gemma snapshot matching `models-embeddings.json`. |
| `data/models/hub/models--BAAI--bge-reranker-base/snapshots/2cfc18c9415c912f9d8155881c133215df768a70/` | Local BGE reranker snapshot. |
| `data/source.sqlite3` | Source store created by `scripts.import_qdrant` (legacy path if no managed builds). |
| `data/indexes/` | Managed build directories with `source.sqlite3` and `manifest.json`, plus atomic `active.json`. |
| `data/app/` | Retrieval cache, metrics, optional private traces, feedback records. |

The indexed snapshot is documented as **28,482 articles and 99,697 chunks**. This checkout has no `data/`, `.env`, model weights, or Qdrant volume; live serving/import requires restoring these artifacts first.

### Ingestion flow

1. `scripts/audit_techqa.py` verifies/extracts the pinned TechQA archive, validates source hashes and answer spans, and audits sections/overlap. `--self-check` runs without data.
2. `scripts/ingest_html.py` uses Docling only for HTML conversion, with per-document cache keyed by source hash, tokenizer hash, script hash, Docling version, and budget. It falls back to raw text when converted Markdown is empty (`html_empty_fallback`).
3. Structured chunking keeps compact tables and code blocks atomic; oversized structures are split and flagged `_split`. Tables are grouped/repeated with headers, qualifying following notes are attached or referenced, and `search_text` includes title, productName, section heading, and body.
4. Outputs are written atomically to `data/runs/html_v1/`; chunk IDs follow `html_v1:<docid>:<start>`. Exact `source_start`/`source_end` coordinates are recorded only for unique raw-text substring matches.
5. `scripts/import_qdrant.py` checks chunk/document hashes, cache key/total/dimension, vector finiteness/unit norm, and exactly 120 trailing query vectors; it loads `data/source.sqlite3` and upserts only the 99,697 chunk vectors with payload `chunk_id`, `doc_id`, `corpus_version`, `index_build_id`. Point IDs are deterministic UUID5 values from `html_v1:<chunk_id>`.

### Managed index lifecycle (`rag_app/indexes.py`, `scripts/manage_index.py`)

- `IndexManager` uses an exclusive file lock on `data/indexes/.lock`. Build IDs are restricted to safe characters.
- `adopt` copies the existing source DB into a build directory, validates source/index parity, and writes manifest plus `active.json` if no active pointer exists. If validation or recording fails, the partial build directory is removed.
- `stage` is always based on the active build. It rejects changed encoder identity, invalid IDs, update/delete conflicts, and deleting missing documents. Unchanged documents reuse existing source rows/vectors; all chunks of changed or new documents are embedded. It creates a separate `techqa_<build>` collection, copies unchanged points with the new `index_build_id`, adds new points, validates, and records an isolated build. Any failure during copy, preparation, collection creation, embedding, or validation removes the temporary collection and build directory, leaving the original untouched.
- `activate` validates the target manifest, then allows only a build with no parent, the active build's child (`parent == active.build_id`), or the active build's parent (rollback); other stale builds are rejected. It atomically replaces `active.json`, and explicit activation recovers a lost pointer.
- `restore` verifies both backup files against `backup.json` hashes, uploads the Qdrant snapshot into a new `techqa_restore_<id>` collection, copies the matching source DB, validates membership, and returns a `restore_id`; activation is a separate explicit step. If upload, validation, or manifest recording fails, the partial restored collection and directory are removed. `backup` creates destination-exclusive snapshot/source/checksum files and deletes the remote temporary snapshot.
- Validation checks source SHA-256, SQLite integrity, document/chunk counts, Qdrant 768-dimensional cosine schema, point membership/payload build and corpus versions, and all vectors finite/unit-norm.

## 7. Frontend workspace and OpenUI contract

### Browser behavior (`frontend/src/components/workspace.tsx`)

- Loads `/api/status` to show API/OpenUI availability. Submits questions to `/api/ask` with `accept: text/event-stream`, a JSON body, and abort support. It parses SSE blocks incrementally (`readEvents`), updates live stages, captures evidence before final, and treats `error`/missing `final` as failure states.
- On answered results, validates OpenUI through `/api/ui-validate`; only marks it valid when validation succeeds. If invalid or rendering throws, it shows `openUiMessage` and renders the canonical verified Markdown answer instead.
- Supports regenerate (posts `regenerate: true` for the prior question), stop (aborts request; must not resubmit), new session (`/api/session/end` clears UI state), feedback, pagehide `sendBeacon` session clearing, pageshow restore reset, and source/run-detail panels.
- Provider-aware copy comes from `/api/status` through `provider-copy.ts`: known providers (Groq/TokenHarbor) are named, and unknown providers fall back to "configured model provider". The obsolete `repair` activity label was removed from the workspace.

### UI validation and rendering

- Allowed OpenUI components are declared in `frontend/src/lib/verified-ui-contract.ts`: `Stack`, `AnswerText`, `CodeBlock`, `DataTable`, `Citation`, `EvidenceExcerpt`, `AnswerCard`, `Procedure`, `Configuration`, `Notice`, `Tabs`.
- Contract limits include source-reference arrays containing 1-32 `S1`-style IDs per component, max 32 sources at the validation route, depth 24, node count 256, statement count 128, visible text length 60,000 characters, and component-specific array/step/entry limits. Queries, mutations, state declarations, and actions are rejected.
- `inspectUi` collects every factual field including hidden tab panels, validates citations against the supplied sources, rejects malformed field shapes, and returns `{valid, visible_text, citation_source_ids}`. Hidden-tab content cannot bypass model verification or citation checks.
- Approved answer text uses Markdown; raw images are suppressed. Citation links are rewritten only for supplied source IDs. OpenUI components are display-only; copy/review controls do not execute commands or modify a system.
- `getUiSystemPrompt()` tells the model to compose from the approved answer, use task-shaped components, preserve qualifications, keep required warnings out of hidden tabs, and never invent facts/scores/status.

### Next API routes

| Route | Contract |
|---|---|
| `/api/ask` | Origin check, content-length <= 64 KB, JSON validation, question <= 8,000 chars, boolean regenerate, proxies to `RAG_API_URL` or `http://127.0.0.1:8000/ask`, forwards upstream cookies/SSE headers. |
| `/api/ui-validate` | Origin check, body <= 128 KB, OpenUI <= 64,000 chars, max 32 sources, validates source shapes, calls `inspectUi`; 422 when invalid. |
| `/api/ui-spec` | Returns `{system_prompt, library_spec}` with no-store caching. |
| `/api/status` | Calls upstream `/health/ready`; returns `{api: ready|unavailable, presentation_status}`. |
| `/api/feedback` | Origin/size validation, forwards JSON and cookies to upstream `/feedback`, 10-second timeout. |
| `/api/session/end` | Origin check, forwards cookies to upstream `/session/end`, preserves Set-Cookie. |

## 8. Evaluation suite

### Evaluation layers and current records

| Layer | In this repo | What it measures / caveat |
|---|---|---|
| Component | `scripts/eval_embeddings.py`, `scripts/eval_layers.py::collect_components`, retrieval tests | Article Recall@K, MRR, nDCG, retrieval/context proxies, and supplied-article generation cases. Component generation deliberately supplies the annotated original article, not live retrieval. |
| Pipeline | `scripts/eval_ragas.py`, `scripts/eval_suite.py`, saved `evaluations/results/` | Real retrieved context plus writer/verifier output: outcomes, selected gold article, citation contract, RAGAS scores. Released-answer metrics are conditional on an answer being released. |
| Workflow | `scripts/eval_layers.py::collect_workflow` | Real API follow-up turns, same-session follow-up/cache behavior, and session clearing; workflow cases reuse the root case/reference metadata, so the follow-up reference requires review before semantic use. |
| Regression | `scripts/eval_suite.py compare`, paired saved cases | Same cohort/reference/judge identity, per-case outcome/score deltas and regressions. Observed differences are not statistical significance or automatic release approval. |
| Observability | `rag_app/tracing.py`, `observability.py`, `feedback.py`, `publish_langsmith.py`, `feedback_cases.py` | LangSmith traces/threads, token/cache/cost usage, user feedback, reviewed feedback cohorts. Live sampled judging and drift monitoring are not implemented. |

- The README's **133-question** quality table is **owner-reported** (`evaluations/results/techqa_benchmarks.json` records this). Per-case artifacts and the correctness judging method were not supplied. Do not present it as reproduced by the scripts here.
- Reproducible in-repo historical results use smaller cohorts and explicit judge flags. Check each artifact's `scope`, `metrics`, `denominators`, `limitations`, `judge`, and `provenance` before comparing numbers.
- `evaluations/overview.svg` is a conceptual layer diagram and may retain older wording such as planned/pending work; the latest saved benchmark summary lives in `evaluations/results/techqa_benchmarks.json` and the latest local research notes are outside this published checkout.

### Benchmark summary integrity (`scripts/check_benchmarks.py`)

- Validates `evaluations/results/techqa_benchmarks.json` without model or network calls and is run in CI after the synthetic report step.
- Checks required sections; owner-reported metric percentages and provenance fields; held-out annotation bounds; deterministic versus assistant-confirmed coverage arithmetic; V8 outcome totals (answered + withheld + clarified + errors == questions); citation checked/pass denominators; latency ordering/finiteness; released and withholding review denominators; retrieval-latency cohort bounds; and nonnegative exact-repeat wall times/model calls.
- It validates internal consistency, not the truth of owner-reported metrics or human judgments. The README's 133-question figures still need their missing per-case artifacts and judging method to become independently reproducible.

### Deterministic evaluation CLI (`scripts/eval_suite.py`)

```bash
python -m scripts.eval_suite report --cases evaluations/fixtures/offline_demo.json --output /tmp/eval-demo.json
python -m scripts.eval_suite compare --baseline /tmp/eval-demo.json --candidate /tmp/eval-demo.json --output /tmp/eval-diff.json
```

- `load_cases` accepts a single JSON file with `cases`, or a directory with `manifest.json` plus one `<question_id>.json` per case; IDs are restricted to safe filename characters and manifest membership must match. It uses no model calls.
- Report schema is `saved_case_checks_v1`. It computes `answer_coverage`, `selected_gold_document_hit_rate`, and `citation_contract_pass_rate` (the latter only over `answered` cases), records `outcomes`, per-case citation checks, RAGAS states/scores, heuristic judge version flags, reference-claim coverage derived from cached NLI verdicts, and operations usage. It intentionally redacts question/answer/reference text from the report.
- Comparison requires identical schema, cohort fingerprint (question ID, input, reference, reference provenance), and case membership. Semantic score comparison is enabled only when both judge comparison IDs match; otherwise paired semantic deltas are omitted and `semantic_scores_comparable` is false. Flagged version-mismatch scores are excluded from comparable semantic pairs, raw scores remain unchanged.
- `judge_version_flags` is a heuristic review aid based on version-like tokens in judge claims; it is not a correctness verdict.

### Human review closeout (`scripts/eval_review.py`)

- `template` loads a case file/directory via `eval_suite.load_cases` and writes a new CSV with columns `question_id,pipeline_status,correctness,completeness,citation_support,withholding,notes` (blank score cells). It refuses to overwrite an existing scorecard so reviewer work is preserved.
- `summarize` accepts either `pipeline_status` or `status` as the status header, validates every score value (case-insensitive `Pass`/`Fail`/`Unclear`, `Justified`/`Unjustified`/`Unclear`, or `Not applicable`/`n/a` only where the case status makes it applicable), checks exact manifest membership, rejects duplicates/status drift, and requires no case to be silently omitted. Blank rows are reported as unreviewed rather than failing.
- Aggregate schema is `human_review_summary_v1`: released-answer field counts with `pass_rate = pass/(pass+fail)`, all-three counts, withholding counts with `justified_rate = justified/(justified+unjustified)`, per-status withholding breakdown, operational error IDs, unreviewed case IDs, cohort fingerprint, and scorecard SHA-256. `Unclear` and unreviewed values are excluded from rate denominators and reported separately; rates are `null` when no denominator exists.
- The summary contains case IDs, statuses, score fields, counts, and provenance only; it never copies question, answer, reference, evidence, or reviewer-note text. Keep the original CSV local and use a new output path for each review round.

### RAGAS collection and scoring (`scripts/eval_ragas.py`)

- `collect` selects a fixed training tuning cohort from `data/splits/techqa_v1.json` and `training_Q_A.json`: only `TRAIN_*` answerable rows; default first sorted IDs, or a seeded random sample via `--sample-seed`. It verifies source/split hashes, validates that each reference equals the original annotated article span, stores retrieved source JSON (never the reference) in `retrieved_contexts`, and writes each case plus manifest/completed/budget snapshots.
- Collection is resumable: saved cases are reused, except HTTP 429 cases are archived and retried; a hard `RequestBudget` counts all HTTP attempts including retries. Local quota-deadline failures are saved and collection continues; provider HTTP 429 stops the batch.
- `run` requires an explicit metric list. `FIELDS` maps metrics to required inputs: context precision/recall need `user_input`, `reference`, `retrieved_contexts`; faithfulness needs `user_input`, `response`, `retrieved_contexts`; answer relevancy needs `user_input`, `response`; factual correctness and answer completeness need `response`, `reference`. Reference is never sent to generation.
- Metric factories use RAGAS 0.4.3 collection classes. `factual_correctness` is `FactualCorrectness(mode=f1)`; `answer_completeness` is `FactualCorrectness(mode=recall)` and means reference-fact recall, not task-completeness review. Answer relevancy uses three independent judge draws and local Gemma embeddings; other metrics share cached judge behavior.
- Judge cache keys include settings, prompt, response-model schema, and draw. Cached judgments make zero HTTP calls. Result states explicitly distinguish `success`, `error`, `undefined`, `skipped`, and `budget_exhausted`; skipped/error/undefined are never converted to zero scores. Context metrics can score withheld cases; answer metrics require a released answer.
- Cohort guards: `TRAIN_` for pipeline cohorts, `FEEDBACK_` requires approved review status, non-empty reference, `human_reviewed_feedback_v1` provenance, and review notes; `CANARY_` is allowed for synthetic calibration cohorts. Run settings include judge/provider/model/temperature/output limit/timeout, package versions, RAGAS source hash, local implementation hash, and Gemma embedding policy.
- `--max-requests 0` means cache-only; request limits include retries and stop before sending. `--limit` applies to saved question order. Reports are written after each case for resumability and include HTTP calls, cache hits/misses, request budget use, and limitations.
- `scripts/eval_budget.py` is an additional dollar/token-value reservation ledger enabled by `EVAL_BUDGET_FILE` for TokenHarbor generation and judging. It locks a JSON file, reserves before requests, settles actual usage, treats usage-missing as `usage_missing`, and uses standard-route prices (`$0.30/M` input, `$1.20/M` output, `$0.0015/M` cached input) as a budget proxy, not actual billing. The `:free` route reports zero billing separately when provider calls are recorded.

### Component and workflow collection (`scripts/eval_layers.py`)

- `collect_components(pipeline, output, question_ids)` reads a pipeline manifest/cases, validates IDs, loads the original annotated article from TechQA documents, supplies exactly that article as `S1`, generates an answer with the live provider, records private trace/provider usage, and saves cases under `output/component/` with `evaluation_layer=component`.
- `collect_workflow(pipeline, output, root_id, followup)` uses FastAPI's `TestClient` with live `Retriever`, `AnswerGenerator`, `ConversationResolver`, and provider; disables GenUI; sends root and follow-up turns in one session; saves each under `output/workflow/` plus `contracts.json` for same-session follow-up, repeat answer-cache hit, and session clearing. The follow-up case appends its root question as context text for later review.

### LangSmith and feedback loop

- `trace_span` emits only when `LANGSMITH_API_KEY` is set and `LANGSMITH_TRACING` equals `true` case-insensitively (default is `true` when unset). It preserves thread/question/layer metadata, nests spans under the current parent, and logs/ignores export failures so answers are never interrupted. Project precedence: explicit project, parent session name, `LANGSMITH_PROJECT`, then `techqa-rag`.
- `/ask` opens `Pipeline / Question` with a stable request UUID, attaches retrieval, generation, citation, verifier, and presentation spans, and puts the LangSmith URL in final/error results when available. `model_usage` normalizes prompt/output/cache/reasoning counts and marks the TokenHarbor free route with explicit zero cost when applicable.
- Local metrics `data/app/metrics/YYYY-MM-DD.jsonl` are content-free; each run persists status and safe metrics. Metrics rotate at 20 MB and prune to 14 files / 100 MB / 7 days. Private traces are opt-in via `RAG_TRACE_DIR` and pruned to 50 files / 128 MB / 7 days with mode `0600`.
- Feedback POST saves a private local JSON record under `data/app/feedback/` (mode `0600`) and attempts stable-ID LangSmith sync; cloud failure leaves the local record and `langsmith_feedback_synced` absent for `scripts.feedback_cases sync`. Only completed runs retained in the session snapshot can receive feedback; after session end or expiry the API returns 404 while the local record persists.
- `scripts.feedback_cases approve` requires a non-empty checked reference and review notes, then marks `review_status=approved`. `export` only exports approved records to a new, private directory (`0700`/`0600`) with `kind=reviewed_user_feedback`, `FEEDBACK_<uuidhex>` IDs, and provenance view `human_reviewed_feedback_v1`; it refuses to overwrite an existing export directory.
- `scripts.publish_langsmith` imports cases/reports into a dataset and experiment without generation or judging calls. It creates missing dataset examples, rejects changed question/reference in an existing dataset, preserves recorded durations/usage/errors, emits zero-duration replay children with explicit recorded duration fields, publishes status/citation/coverage metrics, and attaches all six RAGAS metric states plus `needs_review`/scored/eligible feedback. `--ragas` attaches existing saved scores only.

### Current recorded benchmark snapshot

These are the headline records in `evaluations/results/techqa_benchmarks.json` at verification time; consult the JSON and artifact-specific limitations before citing them:

- Owner-reported 133-question RAGAS comparison: context precision 72.0% -> 84.0%, answer relevancy 66.0% -> 88.5%, context recall 100% -> 100%, answer correctness 89% (per-case data/judging method absent).
- V8 held-out retrieval: 259 overlap-filtered questions, 113 annotated; dense article Recall@10 95/113 (84.1%), reranked/RRF 97/113 (85.8%), annotated article in final context 92/113 (81.4%), audited evidence coverage 93/113 (82.3%; 85 deterministic + 8 assistant-confirmed). Separate 24-case V8 answer sample: 12 answered, 11 withheld, 1 clarified, 0 errors, 12/12 released answers passed citation format/ID checks; local assistant review had 8/12 pass all three quality checks and 8/12 withholdings justified, with human review pending.
- Retrieval latency benchmark (259 questions, warm models, empty per-query caches): CPU p95 2.739 s -> Apple GPU p95 1.661 s (39.4% lower), same article Recall@10, 258/259 identical evidence payloads. GPU reranking is not currently wired into serving.
- Exact-repeat smoke (historical artifact recorded before the pre-resolver cache fast path): fresh 42.5 s / 4 model calls -> cached 3.0 s / 1 model call; that cached call was the follow-up resolver. Current tests cover zero-model-call standalone repeats; refresh the live artifact after a new measured run.

## 9. Tests and CI

### Offline Python and frontend checks

```bash
# Python (use Python 3.13; requirements-test.txt includes RAGAS for conditional tests)
uv venv --python 3.13 .venv-test
uv pip install --python .venv-test/bin/python -r requirements-test.txt
.venv-test/bin/python -m pytest -q

# Frontend
cd frontend
npm ci
npm run test:genui
npm run typecheck
npm run lint
npm audit --audit-level=high
npm run build
```

CI (`.github/workflows/ci.yml`) runs two jobs with `RAGAS_DO_NOT_TRACK=true`, `LANGSMITH_TRACING=false`, `HF_HUB_OFFLINE=1`, and empty Groq keys in the Python job: Python 3.13 install/test + free evaluation fixture report + benchmark-summary consistency check; Node 22 `npm ci`, high-severity audit gate, frontend contract test, typecheck, lint, and build. The suite is designed for clean checkouts with no data, weights, keys, or Qdrant server.

Test conventions: fake search/writer/generator objects, in-memory Qdrant (`QdrantClient(':memory:')`), temporary paths and SQLite, monkeypatched provider seams, and `tests/conftest.py` autouse tracing disable. RAGAS tests use `pytest.importorskip('ragas')` and controlled judges/embeddings when checking real aggregation. Do not add network-dependent tests to the offline suite.

### Current clean-checkout verification

- At the time of writing, the clean worktree (`.venv-test`, Python 3.13.7) passed `162 passed, 3 subtests passed`, and the frontend passed 8 contract tests, typecheck, lint, high-severity audit gate, and production build. These counts can lag changes; rerun the commands rather than trusting old counts.
- The offline synthetic evaluation fixture report and self-comparison also complete with zero model calls (`answer_coverage=0.5`, one answered/one withheld in the synthetic fixture).

## 10. Configuration and common commands

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `GROQ_API_KEY`, `GROK_API_KEY` | `rag_app/generation.py`, `scripts/eval_ragas.py` | Groq key; either alias is accepted. |
| `RAG_LLM_PROVIDER` | generation, API, eval CLI | `groq` (default) or `tokenharbor`. |
| `TOKENHARBOR_API_KEY`, `TOKENHARBOR_BASE_URL`, `TOKENHARBOR_MODEL`, `RAG_THINKING` | generation/eval | TokenHarbor credentials, base URL, model, and thinking mode. |
| `QDRANT_URL`, `QDRANT_API_KEY` | retriever, import/manage scripts | Qdrant connection. |
| `APP_ORIGIN` | API origin checks, frontend origin helper | Allowed browser origin; default API `http://localhost:3000`. If frontend `APP_ORIGIN` is unset it uses the request host. |
| `RAG_API_URL` | frontend proxy routes | Upstream API base/ask URL; default `http://127.0.0.1:8000/ask`. |
| `UI_INTERNAL_URL` | presentation | Internal frontend URL for `/api/ui-spec` and `/api/ui-validate`; default `http://127.0.0.1:3000`. |
| `ENABLE_GENUI` | API | `1` (default) attempts optional OpenUI; `0` skips it. |
| `RAG_RERANKER_DIR` | retriever | Absolute or project-relative reranker path override. |
| `RAG_RERANKER_BATCH_SIZE`, `RAG_RERANKER_SORT_BY_LENGTH` | retriever | Positive batch size (default 8) and length-sorting switch (default 1/true); batching settings enter the reranker cache key. |
| `RAG_TRACE_DIR`, `RAG_METRICS_DIR` | observability | Opt-in private trace directory and metrics directory override. |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`, `LANGSMITH_EVAL_PROJECT` | tracing, feedback, eval/publish | LangSmith credentials, enablement, and project names. |
| `EVAL_BUDGET_FILE` | generation, eval_ragas | Shared token-value ledger path for budgeted evaluation runs. |
| `TECHQA_RESUME_CACHE_KEY` | eval_embeddings | Optional guard requiring the resumed embedding cache key to match. |

### Live run outline (requires restored artifacts)

```bash
docker compose up -d
python -m scripts.import_qdrant --dry-run
python -m scripts.import_qdrant
python -m uvicorn rag_app.api:app --host 127.0.0.1 --port 8000
cd frontend && npm run dev -- --hostname 127.0.0.1
```

Then open `http://127.0.0.1:3000`; readiness is `GET http://127.0.0.1:8000/health/ready`. Serving environments are split in README: `.venv-ingest` for app/ingestion, `.venv-test` for offline checks, `.venv-ragas` for separate RAGAS judging. Models load lazily on first request; first-request latency differs from warm latency. The serving scope is one API worker and local Qdrant; public auth/load capacity is not implemented.

### Index and evaluation command reminders

```bash
python -m scripts.audit_techqa --self-check
python -m scripts.import_qdrant --dry-run
python -m scripts.manage_index status
python -m scripts.manage_index adopt
python -m scripts.manage_index stage --updates /path/to/updates.json
python -m scripts.manage_index activate BUILD_ID
python -m scripts.manage_index backup /path/to/new-backup-directory
python -m scripts.manage_index restore /path/to/backup-directory
python -m scripts.check_benchmarks
python -m scripts.eval_ragas run --cases data/ragas/review/completed.json --metrics context_precision context_recall --limit 5 --max-requests 20
python -m scripts.eval_layers --pipeline PIPELINE_DIR --output OUTPUT_DIR --component-ids ID1 ID2 --workflow-root ROOT_ID --followup FOLLOWUP_TEXT
python -m scripts.publish_langsmith --cases CASES_DIR_OR_FILE [--ragas RAGAS_REPORT]
python -m scripts.feedback_cases approve --run-id RUN_UUID --reference-file FILE --notes NOTES
python -m scripts.feedback_cases export --output NEW_DIRECTORY
```

## 11. Known limits and traps for agents

- **Clean checkout is not live-ready.** Data, model weights, `.env`, Qdrant state, and private reports are intentionally absent. `import_qdrant --dry-run`, live readiness, and generation require restored artifacts and keys; do not fake a live run in tests or claim one from unit checks.
- **Benchmark claims have different provenance.** README's 133-question RAGAS table is owner-reported; in-repo audits are smaller, have flagged/skipped cases, and use changing judge/model configurations. Never compare raw scores across different cohorts, judge settings, or denominators without checking `cohort_id` and `judge_comparison_id`.
- **Released-answer metrics are conditional.** RAGAS answer metrics skip withheld/clarified cases; citation-contract rate has only released answers in its denominator. Global refusal accuracy lacks independently reviewed negative cases.
- **No repair loop now.** `rag_app/generation.py` (used by the API and evaluation collectors) implements one writer and one verifier. Historical v5 artifacts and the browser `activityLabels` map still mention `repair`; treat that as stale/historical unless code is changed deliberately.
- **GPU reranker is a candidate, not serving.** All runtime retrieval/reranker policies in `rag_app/retriever.py` are CPU; only benchmark artifacts describe Apple GPU/MPS speedups. Adding MPS requires a serving-path fallback and parity checks.
- **Exact standalone repeats bypass resolution; dependent follow-ups do not.** `test_exact_repeat_skips_followup_resolver_for_cached_standalone_answer` and `test_dependent_followup_still_resolves_each_turn` pin this behavior. The published exact-repeat artifact predates the fast path and should be refreshed only from a new measured run.
- **Evaluation safety.** Do not silently alter references, cohort membership, judge settings, metric definitions, or flagged scores. Preserve `scope`, `limitations`, states, denominators, and failure counts. Judge cache is keyed on settings/prompt/schema/draw; changing any of those invalidates reuse or changes comparability. `EvaluationBudget` is a standard-route token-value proxy, not billing.
- **Privacy.** Prompts, evidence, private traces, feedback snapshots, and evaluation cases can contain private support content. Keep them local; LangSmith should use a private project; feedback/exports use restrictive permissions. Do not log raw drafts or provider responses in public metrics.
- **Adding files.** Because `.gitignore` starts with `/*`, remember to add allowlist exceptions for new tracked files (for example `!/rag_app/new_module.py`) and update its matching folder exceptions if needed.
- **Tests are offline contracts.** Use dependency injection, in-memory/temporary stores, and controlled model replies. Do not rely on `data/`, network providers, or Qdrant server in unit tests; keep the existing security/correctness checks green.

## 12. Verification record

Verification performed for this file on commit `ae9e0f6` (2026-12-30):

- Read all tracked root configs, CI, README, model manifests, requirements, and compose file.
- Read every module in `rag_app/`, every executable script in `scripts/`, every source/config/test file in `frontend/`, and all 22 Python test modules plus `conftest.py`; parsed and inspected every tracked evaluation fixture/result artifact, including its structure, scope, settings, metrics, denominators, limitations, and provenance where present.
- Ran `.venv-test/bin/python -m pytest -q` with offline environment flags: **162 passed, 3 subtests passed**.
- Ran frontend `npm run test:genui`, `npm run typecheck`, `npm run lint`, `npm audit --audit-level=high`, and `npm run build`: all passed (npm reported moderate advisories only).
- Ran the documented synthetic `eval_suite report` and `compare`: both completed with zero model calls.
- At verification time, `git status` showed only this new guide and the one-line `.gitignore` allowlist entry; no source or test files were changed.
