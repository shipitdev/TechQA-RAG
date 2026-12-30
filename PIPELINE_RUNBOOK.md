# Pipeline runbook: evaluate, version, promote, and roll back

This repository is treated as a retrieval and generation **pipeline**, not as a product surface. Every behavior change, prompt change, config change, or document refresh should be treated as an experiment:

1. freeze the inputs,
2. measure on the same frozen cohort,
3. gate regressions,
4. keep an explicit path back.

The runbook below defines that loop using the checked-in tools. Commands assume the repository root and restored local data/models described in [README.md](README.md). They do not call a model provider unless explicitly noted.

## 1. What is versioned

| Layer | Identity | Frozen where | Rollback |
|---|---|---|---|
| Code, prompts, retrieval/eval logic | Git commit plus code hashes | `manifest.json` in each evaluation run; Git | Restore the commit or revert the change; rerun the evaluation |
| Managed corpus/index | `build_id`, Qdrant collection, source SHA-256, encoder identity, parent build | Immutable `data/indexes/<build>/` directory and collection; one mutable `active.json` pointer | `manage_index rollback` or `activate PREVIOUS_BUILD` |
| Incoming document batch | Original update JSON plus parser/chunker code | The previous build is never modified; changed documents keep their raw input and input hash in the new source store | Activate the previous build; no in-place edits |
| Evaluation cohort | Split SHA-256, source-file SHA-256, question-ID fingerprint | `pipeline_retrieval_summary_v1` plus the run manifest | Never edit a cohort in place; create a new cohort |
| Retrieval run | Dataset, code, software versions, index, reranker settings, retrieval protocol | Evaluation output directory and manifest | Compare only matching cohorts; rerun the frozen commit if needed |
| Generation/RAGAS judgment | Provider/model/prompt version, judge settings, cache, request budget | Saved generation cases and RAGAS reports | Revert prompt/provider config; do not mix judge settings |

`active.json` is the only mutable serving pointer. Promotion and rollback are atomic pointer swaps after validation; the build directories and their Qdrant collections remain immutable.

## 2. Evaluate first: the retrieval gate

The fast, no-provider-cost gate runs the live retrieval pipeline on the frozen 259-question TechQA development holdout. Of those, 113 have original annotated-answer spans and 146 do not; only the 113 annotated cases contribute to recall/MRR/nDCG denominators.

```bash
# Baseline the currently active index/build.
.venv-ingest/bin/python -m scripts.eval_pipeline run \
  --output reports/pipeline_eval/baseline-YYYYMMDD

# Evaluate a candidate staged build before activating it.
.venv-ingest/bin/python -m scripts.eval_pipeline run \
  --build STAGED_BUILD_ID --output reports/pipeline_eval/candidate-YYYYMMDD

# Gate the candidate against the baseline on the same cohort.
.venv-ingest/bin/python -m scripts.eval_pipeline gate \
  --baseline reports/pipeline_eval/baseline-YYYYMMDD/retrieval_summary.json \
  --candidate reports/pipeline_eval/candidate-YYYYMMDD/retrieval_summary.json \
  --output reports/pipeline_eval/candidate-YYYYMMDD/gate.json \
  --fail-on-regression
```

`run` records `retrieval_summary.json`, per-question rank/overlap rows, a run `manifest.json`, and optional `gate.json` when `--baseline` is supplied. It uses a dedicated cache, a one-query warm-up by default, and the local pinned models/Qdrant; it makes no provider calls.

Reported metrics:

- article Recall@10 for dense candidates and fused/reranked results;
- MRR and nDCG@10 for fused results;
- annotated gold document included in the final packed context;
- selected excerpt contains at least 90% of the reference as one contiguous word run (a deterministic text-overlap proxy, not semantic correctness);
- p50/p95 retrieval latency, cache hits, and reranker devices.

The gate is strict by default on fused Recall@10, MRR, nDCG@10, selected gold-document rate, and reference-coverage rate (zero absolute drop). It rejects different cohorts, protocols, memberships, or denominators. Use the `--max-...-drop` flags only for an explicitly accepted quality budget. p95 latency is warning-only unless `--max-p95-latency-regression-pct` is set. These are deterministic regression checks on one frozen development cohort, not statistical significance or answer-quality proof.

For generated answers, judging, and human review, use the existing `scripts.eval_ragas`, `scripts.eval_suite`, and `scripts.eval_review` workflow. Keep the cohort, references, judge settings, and `EVAL_BUDGET_FILE` ledger unchanged across compared runs.

### Experiment loop

1. Work from a clean branch and commit the candidate code/config before treating a run as an experiment. The manifest records dirty state when present; do not publish an experiment whose relevant code is uncommitted.
2. Run the baseline on the active build.
3. Change one dimension: retrieval code/settings, prompt, or documents.
4. Run the candidate on the same cohort; for index changes use `--build` before activation.
5. Gate retrieval. For retrieval-only changes this is the release gate; for generation/prompt changes also run the fixed generation/RAGAS/human-review path.
6. Promote only after the manifest and gate pass. Code moves through a PR/merge; an index moves through `manage_index activate` only when the candidate manifest reports `index_lifecycle.promotion.eligible: true`.
7. Preserve the experiment output directory. Publish only reviewed aggregate summaries; the per-question rows and full manifests may include private paths or document identifiers.

## 3. Future document refresh

### 3.1 Freeze a new batch

- Give every document a stable ID. Never reuse an ID for different content.
- Keep the original incoming payload; batch updates into a new JSON file rather than editing a previous batch.
- An update file maps IDs to records with `title`, `text`, and `metadata`. Optional `content` supplies original HTML for Docling. When providing HTML, keep the original body in `text` as well so source coordinates can be mapped.

```json
{
  "support-article-1234": {
    "title": "Updated support article",
    "text": "The updated article body.",
    "metadata": {"productName": "Your product", "canonicalUrl": "https://example.invalid/article-1234"}
  }
}
```

When `content` is HTML, keep `text` as a string too (it may be empty if the HTML is the source of truth, but preserving the visible body is safer for coordinate mapping). Document IDs, titles, metadata, and the prepared text must all validate before embedding.

### 3.2 Plan before staging

```bash
.venv-ingest/bin/python -m scripts.manage_index plan \
  --updates /path/to/updates.json [--delete OLD_DOCUMENT_ID ...]
```

`plan` takes the index lock, validates the active build, checks encoder compatibility, validates every changed/added document through the same parser/chunker as `stage`, and reports:

- added, updated, unchanged, and deleted document IDs;
- document/chunk counts before and after;
- new, removed, and reused chunk counts;
- whether a stage is required.

It does not write source rows, build directories, or collections. It requires Qdrant because it validates the active build. A no-op batch requires no stage. Invalid input, changed encoder identity, update/delete conflicts, missing deletions, or chunk-ID collisions fail before any mutation.

### 3.3 Stage and evaluate before promotion

```bash
.venv-ingest/bin/python -m scripts.manage_index stage \
  --updates /path/to/updates.json [--delete OLD_DOCUMENT_ID ...]

# Treat the returned build_id as an experiment candidate.
.venv-ingest/bin/python -m scripts.eval_pipeline run \
  --build NEW_BUILD_ID --output reports/pipeline_eval/docs-YYYYMMDD

.venv-ingest/bin/python -m scripts.eval_pipeline gate \
  --baseline reports/pipeline_eval/baseline-YYYYMMDD/retrieval_summary.json \
  --candidate reports/pipeline_eval/docs-YYYYMMDD/retrieval_summary.json \
  --output reports/pipeline_eval/docs-YYYYMMDD/gate.json \
  --fail-on-regression

# Only after the gate passes and promotion.eligible is true in the run manifest.
.venv-ingest/bin/python -m scripts.manage_index activate NEW_BUILD_ID
.venv-ingest/bin/python -m scripts.manage_index validate
```

`stage` copies unchanged vectors into a separate collection, reuses them, and embeds only chunks from changed or new documents. It validates the full source/index pair before recording the new immutable build. Any failure removes the temporary collection and build directory and leaves the active build untouched.

A staged build is promotable only if its parent matches the active build (or it is an allowed root/rollback case). If the active pointer moved after staging, `promotion.eligible` is false and activation fails as stale: plan, stage, and evaluate again from the current active build.

### 3.4 Roll back

```bash
# Return the active pointer to the active build's recorded parent.
.venv-ingest/bin/python -m scripts.manage_index rollback

# Equivalent explicit activation (also used for older/restored builds).
.venv-ingest/bin/python -m scripts.manage_index activate PREVIOUS_BUILD_ID
```

`rollback` validates the parent build fully and atomically replaces `active.json`; if validation fails, the pointer is unchanged. It refuses when the active build has no parent. `stage/activate/rollback` use an exclusive lock, so concurrent mutations serialize or fail closed rather than silently overwriting each other. Restored builds keep their original vector identity; `restore` records the `restore_*` directory alias in the manifest so verification does not confuse it with a normal build.

### 3.5 Backups and retention

```bash
.venv-ingest/bin/python -m scripts.manage_index backup /path/to/new-backup-directory
.venv-ingest/bin/python -m scripts.manage_index restore /path/to/backup-directory
```

Backups contain a native Qdrant snapshot, the matching source SQLite database, and checksums. `restore` creates a new collection and a separate build directory; activation is explicit. Keep every build directory paired with its Qdrant collection.

Staged builds and collections accumulate by design so rollback stays possible. There is no automatic pruning command yet. Prune only with an explicit retention decision: back up first, and delete both the build directory and its collection together. Never delete the active build or its parent without a tested backup.

## 4. Rollback matrix

| Experiment | Immediate rollback | Verify |
|---|---|---|
| Retrieval code / reranker settings | Restore the previous commit and environment settings | Rerun the retrieval gate against the saved baseline |
| Prompt / writer / verifier | Restore the code (includes `PROMPT_VERSION`); or redeploy the previous build | Regenerate the fixed cases; exact-answer cache identity includes prompt version |
| Document batch | `manage_index rollback` (or activate the previous build ID) | `manage_index validate`; retrieval gate; readiness |
| Provider or model setting | Restore environment configuration | Regenerate a small fixed sample; record provider/model in the evaluation settings |
| Evaluation cohort/judge | Use the archived cohort and judge settings; do not rewrite the old summary | Comparisons must report the same cohort and judge ids |

The run manifest records the evaluated build, active build at start/completion, promotion eligibility, rollback target, code hashes, dataset hashes, and retrieval settings. Use those fields to reconstruct the experiment rather than relying on notes.

## 5. Failure and recovery rules

- **Stage failure:** the temporary collection and directory are removed; the active build is unchanged. Fix the input and rerun `plan` then `stage`.
- **Stale activation:** re-stage from the currently active build; never force the pointer.
- **Evaluation interruption:** the output directory keeps the manifest and completed per-question rows. Re-run with `--resume` from the same code/index/dataset identity; changed identity is rejected, and a lock prevents two writers using one output directory. Use a new output directory for a new experiment.
- **Missing local artifacts:** restore real data/models and start Qdrant; do not fabricate results. `eval_pipeline` requires a managed index (active or `--build`).
- **Provider failures / budget:** `eval_pipeline` is provider-free. Generation and RAGAS paths already track retries, quota deadlines, judge cache, and the shared token-value ledger. Do not run live generation without an explicit request cap and ledger.
- **Privacy:** data, model files, raw evaluation rows, manifests, and provider keys are local. Publish aggregate summaries only after review; never include case text or secrets.

## 6. Current gaps to plan for

- The retrieval gate is implemented; a single budgeted generation-plus-RAGAS gate is not yet unified into one command, so those runs remain separate.
- Human review is still a manual scorecard workflow. Complete the fixed-cohort reviews before making answer-quality claims.
- There is no scheduled drift evaluation, retention/pruning command, or multi-tenant corpus isolation yet. Treat each future corpus as a separately staged, evaluated, and versioned build rather than editing the active data in place.
- Deployment is still one local API worker and local Qdrant. Measure load/concurrency separately before exposing it.

## 7. Change checklist

- [ ] Tests pass offline; new files are allowlisted in `.gitignore` and mapped in `AGENTS.md`.
- [ ] A baseline and candidate retrieval summary use the same cohort and protocol.
- [ ] The gate passes, or every accepted regression is explicit in the threshold and reviewed.
- [ ] For document changes: `plan` output reviewed; stage succeeded; candidate evaluated before activation; `promotion.eligible` true.
- [ ] For index promotion/rollback changes: a real or isolated drill has been run and an explicit rollback target is recorded.
- [ ] Generation/RAGAS/human-review results are refreshed when the change touches those layers, with the same judge/budget settings.
