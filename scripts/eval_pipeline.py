"""Evaluate the retrieval pipeline on the frozen TechQA held-out cohort and gate changes.

This runner makes no model-provider calls. It uses the local pinned models, the
managed source/index build, and Qdrant. Every run records the dataset, code,
index, and retrieval-setting identities needed to reproduce or roll it back.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from difflib import SequenceMatcher
import fcntl
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import subprocess

from scripts.audit_techqa import ROOT, RAW, sha256
from scripts.eval_ragas import fingerprint, save


SCHEMA = 'pipeline_retrieval_summary_v1'
MANIFEST_SCHEMA = 'pipeline_retrieval_manifest_v1'
GATE_SCHEMA = 'pipeline_retrieval_gate_v1'
PROTOCOL = 'techqa_dev_holdout_retrieval_v1'
DEFAULT_SPLIT = ROOT / 'data/splits/techqa_v1.json'
DEFAULT_RAW_DIR = RAW / 'TechQA/training_and_dev'
DEFAULT_INDEX_ROOT = ROOT / 'data/indexes'
QUALITY_GATE_METRICS = (
    'fused_article_recall_at_10',
    'fused_mrr',
    'fused_ndcg_at_10',
    'selected_gold_document_rate',
    'reference_word_run_at_least_90_pct_rate',
)
DEFAULT_THRESHOLDS = {
    'fused_article_recall_at_10_drop': 0.0,
    'fused_mrr_drop': 0.0,
    'fused_ndcg_at_10_drop': 0.0,
    'selected_gold_document_rate_drop': 0.0,
    'reference_word_run_at_least_90_pct_rate_drop': 0.0,
    'max_p95_latency_regression_pct': None,
}
CODE_FILES = (
    'rag_app/retriever.py',
    'rag_app/indexes.py',
    'rag_app/storage.py',
    'scripts/context_selection.py',
    'scripts/eval_embeddings.py',
    'scripts/eval_ragas.py',
    'scripts/eval_pipeline.py',
    'scripts/audit_techqa.py',
    'models-embeddings.json',
    'data/retrieval_runs/gemma2_structured_512_html_v1/config.json',
    'data/tokenizers/bge_wordpiece/source.json',
)
_WORD = re.compile(r'\w+', re.UNICODE)
_URL_BOUNDARY = re.compile(r'(?<=\w)(?=https?://)', re.I)
_SAFE_ID = re.compile(r'[a-z0-9_-]+')


def normalize_words(text):
    return _WORD.findall(_URL_BOUNDARY.sub(' ', text).lower())


def longest_contiguous_match(reference, context):
    """Return the longest shared contiguous word-run divided by reference words."""
    left, right = normalize_words(reference), normalize_words(context)
    if not left:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).find_longest_match().size / len(left)


def document_rank(chunk_ids, documents, gold):
    if not gold:
        return None
    ranked = list(dict.fromkeys(documents[cid] for cid in chunk_ids))
    return ranked.index(gold) + 1 if gold in ranked else None


def reference_for(question, documents):
    if question['ANSWERABLE'] != 'Y':
        return '', {'view': 'unannotated_in_supplied_candidates'}
    document_id = question['DOCUMENT']
    body = documents[document_id]['text']
    start, end = int(question['START_OFFSET']), int(question['END_OFFSET'])
    if not 0 <= start < end <= len(body):
        raise ValueError('Invalid original reference coordinates')
    return body[start:end], {'view': 'original_body_span_v1', 'document_id': document_id,
                             'start': start, 'end': end}


def load_dataset(split_path=DEFAULT_SPLIT, raw_dir=DEFAULT_RAW_DIR):
    """Load, hash-check, and validate the frozen overlap-filtered development cohort."""
    split_path, raw_dir = Path(split_path), Path(raw_dir)
    split = json.loads(split_path.read_text())
    names = ('dev_Q_A.json', 'training_dev_technotes.json')
    for name in names:
        if name not in split.get('source_hashes', {}):
            raise ValueError('Split is missing a source hash for ' + name)
        if sha256(raw_dir / name) != split['source_hashes'][name]:
            raise ValueError('Pinned held-out input changed: ' + name)
    ids = split.get('supplementary_dev_ids')
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError('Invalid held-out membership')
    if any(not isinstance(qid, str) or not re.fullmatch(r'DEV_[A-Za-z0-9]+', qid) for qid in ids):
        raise ValueError('Invalid held-out question ID')
    if not set(ids) <= set(split.get('final_dev_ids', [])):
        raise ValueError('Held-out IDs are not a subset of final_dev_ids')
    rows = json.loads((raw_dir / 'dev_Q_A.json').read_text())
    lookup = {row['QUESTION_ID']: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('Duplicate development question IDs')
    if any(qid not in lookup for qid in ids):
        raise ValueError('Held-out ID is absent from dev_Q_A.json')
    selected = [lookup[qid] for qid in ids]
    documents = json.loads((raw_dir / 'training_dev_technotes.json').read_text())
    if not isinstance(documents, dict):
        raise ValueError('Invalid development documents')
    for question in selected:
        reference_for(question, documents)
    return {'split_path': split_path, 'raw_dir': raw_dir, 'split': split, 'ids': ids,
            'rows': selected, 'documents': documents, 'source_names': names}


def dataset_identity(dataset):
    return {
        'split': _relative(dataset['split_path']),
        'split_sha256': sha256(dataset['split_path']),
        'input_sha256': {name: sha256(dataset['raw_dir'] / name) for name in dataset['source_names']},
        'question_ids_sha256': fingerprint(dataset['ids']),
        'question_count': len(dataset['ids']),
        'annotated_answer_cases': sum(row['ANSWERABLE'] == 'Y' for row in dataset['rows']),
        'without_annotated_answer': sum(row['ANSWERABLE'] != 'Y' for row in dataset['rows']),
    }


def cohort_id(dataset):
    return fingerprint({'protocol': PROTOCOL, 'dataset': dataset_identity(dataset)})


def retrieval_row(question_id, answerability, result, reference, gold, provenance):
    metrics = result['metrics']
    selected = [s for s in result['sources'] if gold and s['document_id'] == gold]
    ratio = longest_contiguous_match(reference, '\n\n'.join(s['text'] for s in selected)) if gold else None
    return {
        'question_id': question_id,
        'answerability': answerability,
        'dense_rank': document_rank(result['candidate_chunk_ids'], result['candidate_documents'], gold),
        'fused_rank': document_rank(result['ranked_chunk_ids'], result['candidate_documents'], gold),
        'selected_gold_document': bool(selected) if gold else None,
        'reference_word_run_ratio': ratio,
        'milliseconds': metrics['total_ms'],
        'embed_ms': metrics.get('embed_ms'),
        'search_ms': metrics.get('search_ms'),
        'rerank_ms': metrics.get('rerank_ms'),
        'pack_ms': metrics.get('pack_ms'),
        'query_cache_hits': metrics.get('query_cache_hits', 0),
        'pair_cache_hits': metrics.get('pair_cache_hits', 0),
        'reranker_device': metrics.get('reranker_device'),
        'reference_view': provenance.get('view'),
        'gold_document': gold,
    }


def _aggregate(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'value': numerator / denominator if denominator else None}


def _percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize_retrieval(rows, dataset, latency_protocol, index=None):
    ids = dataset['ids']
    if len(rows) != len(ids) or [r['question_id'] for r in rows] != ids:
        raise ValueError('Retrieval rows do not match the held-out cohort')
    annotated = [r for r in rows if r['answerability'] == 'Y']
    if len(annotated) != sum(q['ANSWERABLE'] == 'Y' for q in dataset['rows']):
        raise ValueError('Annotated case count differs from the loaded cohort')
    if any(r['answerability'] not in ('Y', 'N') for r in rows):
        raise ValueError('Unknown answerability label')
    expected_annotated = len(annotated)
    latency = [r['milliseconds'] for r in rows]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in latency):
        raise ValueError('Invalid retrieval latency')
    return {
        'schema': SCHEMA,
        'protocol': PROTOCOL,
        'cohort_id': cohort_id(dataset),
        'dataset': dataset_identity(dataset),
        'index': index,
        'evaluated': len(rows),
        'expected': len(ids),
        'annotated_answer_cases': expected_annotated,
        'without_annotated_answer': len(rows) - expected_annotated,
        'metrics': {
            'dense_article_recall_at_10': _aggregate(
                sum(0 < (r['dense_rank'] or 0) <= 10 for r in annotated), expected_annotated),
            'dense_mrr': _aggregate(
                sum(1 / r['dense_rank'] for r in annotated if r['dense_rank']), expected_annotated),
            'fused_article_recall_at_10': _aggregate(
                sum(0 < (r['fused_rank'] or 0) <= 10 for r in annotated), expected_annotated),
            'fused_mrr': _aggregate(
                sum(1 / r['fused_rank'] for r in annotated if r['fused_rank']), expected_annotated),
            'fused_ndcg_at_10': _aggregate(
                sum(1 / math.log2(r['fused_rank'] + 1) for r in annotated
                    if r['fused_rank'] and r['fused_rank'] <= 10), expected_annotated),
            'selected_gold_document_rate': _aggregate(
                sum(bool(r['selected_gold_document']) for r in annotated), expected_annotated),
            'reference_word_run_at_least_90_pct_rate': _aggregate(
                sum((r['reference_word_run_ratio'] or 0) >= 0.9 for r in annotated), expected_annotated),
        },
        'latency_ms': {'p50': _percentile(latency, 50), 'p95': _percentile(latency, 95),
                       'count': len(latency), 'percentile_method': 'nearest_rank'},
        'latency_protocol': latency_protocol,
        'cache': {'query_hits': sum(r['query_cache_hits'] for r in rows),
                  'pair_hits': sum(r['pair_cache_hits'] for r in rows)},
        'reranker_devices': dict(Counter(r['reranker_device'] or 'unknown' for r in rows)),
        'limitations': [
            'The annotated-answer denominator is 113 development cases with original-body spans; the 146 unannotated cases cannot contribute to recall.',
            'Dense and fused ranks are article ranks after deduplicating chunk hits; selected_gold_document is inclusion in the final packed context.',
            'The reference word-run rate is a deterministic text-overlap proxy, not semantic answer correctness.',
            'This runner evaluates retrieval only. Generation, citation support, RAGAS, and human review need separate runs.',
            'A single balanced sample is not an estimate of population performance or statistical significance.',
        ],
    }


def _relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _code_hashes():
    return {name: (sha256(ROOT / name) if (ROOT / name).is_file() else None) for name in CODE_FILES}


def _software_versions():
    names = ('torch', 'transformers', 'tokenizers', 'sentence-transformers', 'qdrant-client', 'numpy')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_state():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).splitlines()
    except (OSError, subprocess.SubprocessError):
        return {'commit': None, 'branch': None, 'dirty': None, 'dirty_paths': []}
    return {'commit': commit, 'branch': branch, 'dirty': bool(status),
            'dirty_paths': [line[3:] for line in status if line.strip()][:200]}


def read_index_manifest(index_root, build_id):
    if not isinstance(build_id, str) or not _SAFE_ID.fullmatch(build_id):
        raise ValueError('Invalid index build identity')
    path = Path(index_root) / build_id / 'manifest.json'
    value = json.loads(path.read_text())
    if (value.get('build_id') != build_id and value.get('restored_as') != build_id
            and not build_id.startswith('restore_')):
        raise ValueError('Index manifest identity does not match its directory')
    return value


def _read_active(index_root):
    path = Path(index_root) / 'active.json'
    return json.loads(path.read_text()) if path.is_file() else None


def _index_ref(manifest):
    if not manifest:
        return None
    keys = ('build_id', 'collection', 'source_sha256', 'counts', 'parent', 'corpus_version')
    return {key: manifest.get(key) for key in keys}


def promotion_state(active, evaluated):
    if (active and active.get('build_id') == evaluated.get('build_id')
            and active.get('collection') == evaluated.get('collection')):
        return {'state': 'active', 'eligible': True, 'requires_activation': False,
                'reason': 'Evaluated build is already active.'}
    if not active:
        return {'state': 'staged', 'eligible': True, 'requires_activation': True,
                'reason': 'No active build exists; activation is explicit after review.'}
    if evaluated.get('parent') in (None, active.get('build_id')):
        return {'state': 'staged', 'eligible': True, 'requires_activation': True,
                'reason': 'Build is staged from the current active build (or is a root build).'}
    if evaluated.get('build_id') == active.get('parent'):
        return {'state': 'rollback_candidate', 'eligible': True, 'requires_activation': True,
                'reason': 'Build is the current active build parent; activation would roll back.'}
    return {'state': 'stale', 'eligible': False, 'requires_activation': False,
            'reason': 'Current active build changed since staging; stage again before activation.'}


def _lifecycle(index_root, evaluated):
    active = _read_active(index_root)
    evaluated = _index_ref(evaluated)
    state = promotion_state(active, evaluated)
    rollback_to = (active.get('parent') if state['state'] == 'active' else
                   (active.get('build_id') if active else None))
    return {'active': _index_ref(active), 'evaluated': evaluated,
            'promotion': state, 'rollback_to': rollback_to}


def build_manifest(dataset, retriever, index_root, warmup_queries, requested_build=None):
    identity = retriever.index_identity()
    if requested_build is None:
        index_manifest = _read_active(index_root)
        if not index_manifest:
            raise ValueError('Evaluation requires an active managed index or --build')
    else:
        index_manifest = read_index_manifest(index_root, requested_build)
    if (index_manifest.get('build_id') != identity.get('build')
            or index_manifest.get('collection') != identity.get('collection')):
        raise ValueError('Retriever index identity differs from the managed build manifest')
    policy = None
    if getattr(retriever, 'score_pairs', None) is None and hasattr(retriever, '_reranker_policy'):
        policy = retriever._reranker_policy()
    identity_sections = {
        'protocol': PROTOCOL,
        'warmup_queries': warmup_queries,
        'code_sha256': _code_hashes(),
        'software_versions': _software_versions(),
        'python': platform.python_version(),
        'dataset': dataset_identity(dataset),
        'index': {**_index_ref(index_manifest),
                  'encoder': index_manifest.get('encoder')},
        'retrieval_settings': {
            'reranker_device': getattr(retriever, 'reranker_device', None),
            'reranker_batch_size': getattr(retriever, 'reranker_batch_size', None),
            'reranker_sort_by_length': getattr(retriever, 'reranker_sort_by_length', None),
        },
        'reranker_policy': policy,
    }
    return {
        'schema': MANIFEST_SCHEMA,
        'protocol': PROTOCOL,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'run_identity': fingerprint(identity_sections),
        'identity': identity_sections,
        'git': _git_state(),
        'index_root': _relative(index_root),
        'warmup_queries': warmup_queries,
        'latency_protocol': {
            'warmup_queries': warmup_queries,
            'percentile_method': 'nearest_rank',
            'cache_scope': 'run-dedicated SQLite cache; fresh runs start empty',
        },
        'index_lifecycle': _lifecycle(index_root, index_manifest),
        'rollback_plan': {
            'index': 'Use scripts.manage_index rollback after promotion, or activate the recorded rollback_to build.',
            'code': 'The relevant code and dataset hashes are recorded above; restore the evaluated commit in a separate worktree to roll back code.',
            'note': 'Index builds are immutable. Activation changes one atomic pointer; re-check promotion eligibility before activating.',
        },
        'limitations': [
            'Hashes and versions identify the evaluation inputs; they do not prove the inputs are trustworthy.',
            'The manifest excludes API keys and case text. Keep output directories local unless reviewed.',
        ],
    }


def _latency_protocol(warmup_queries):
    return {'warmup_queries': warmup_queries, 'percentile_method': 'nearest_rank',
            'cache_scope': 'run-dedicated SQLite cache; fresh runs start empty'}


def open_retriever(index_root, build_id, cache_path):
    from rag_app.retriever import Retriever

    index_root = Path(index_root)
    if build_id is None:
        active = _read_active(index_root)
        if not active:
            raise ValueError('Evaluation requires a managed index: pass --build or adopt/activate one first')
        build_id = active['build_id']
    manifest = read_index_manifest(index_root, build_id)
    return Retriever(index_root=index_root, index_manifest=manifest, cache_path=cache_path)


@contextmanager
def output_lock(output):
    with (output / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another evaluation is already writing to this output directory') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _check_summary(summary):
    if not isinstance(summary, dict) or summary.get('schema') != SCHEMA:
        raise ValueError('Expected a pipeline_retrieval_summary_v1 report')
    return summary


def _thresholds(thresholds):
    value = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    for key in ('fused_article_recall_at_10_drop', 'fused_mrr_drop', 'fused_ndcg_at_10_drop',
                'selected_gold_document_rate_drop', 'reference_word_run_at_least_90_pct_rate_drop'):
        if not isinstance(value[key], (int, float)) or not math.isfinite(value[key]) or value[key] < 0:
            raise ValueError('Quality drop thresholds must be finite and nonnegative')
    latency = value['max_p95_latency_regression_pct']
    if latency is not None and (not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0):
        raise ValueError('Latency regression threshold must be finite and nonnegative')
    return value


def compare_summaries(baseline, candidate, thresholds=None):
    """Gate a candidate retrieval summary against a baseline on the same cohort."""
    baseline, candidate = _check_summary(baseline), _check_summary(candidate)
    limits = _thresholds(thresholds)
    failures, warnings, notices = [], [], []
    comparable = True
    if baseline.get('protocol') != candidate.get('protocol'):
        failures.append({'kind': 'protocol_mismatch', 'baseline': baseline.get('protocol'),
                         'candidate': candidate.get('protocol')})
        comparable = False
    if baseline.get('cohort_id') != candidate.get('cohort_id'):
        failures.append({'kind': 'cohort_mismatch', 'baseline': baseline.get('cohort_id'),
                         'candidate': candidate.get('cohort_id')})
        comparable = False
    for key in ('evaluated', 'expected', 'annotated_answer_cases', 'without_annotated_answer'):
        if baseline.get(key) != candidate.get(key):
            failures.append({'kind': 'membership_mismatch', 'field': key,
                             'baseline': baseline.get(key), 'candidate': candidate.get(key)})
            comparable = False
    for name in QUALITY_GATE_METRICS:
        before, after = baseline.get('metrics', {}).get(name), candidate.get('metrics', {}).get(name)
        if not before or not after:
            failures.append({'kind': 'missing_metric', 'metric': name})
            comparable = False
        elif before.get('denominator') != after.get('denominator'):
            failures.append({'kind': 'denominator_mismatch', 'metric': name,
                             'baseline': before.get('denominator'), 'candidate': after.get('denominator')})
            comparable = False
    comparisons = {}
    if comparable:
        for name in QUALITY_GATE_METRICS:
            before, after = baseline['metrics'][name], candidate['metrics'][name]
            if before.get('value') is None or after.get('value') is None:
                failures.append({'kind': 'undefined_metric', 'metric': name})
                continue
            drop = before['value'] - after['value']
            threshold = limits[name + '_drop']
            comparisons[name] = {'baseline': before['value'], 'candidate': after['value'],
                                 'delta': after['value'] - before['value'], 'drop': drop,
                                 'threshold': threshold}
            if drop > threshold + 1e-12:
                failures.append({'kind': 'quality_regression', 'metric': name,
                                 'baseline': before['value'], 'candidate': after['value'],
                                 'drop': drop, 'threshold': threshold})
        if baseline.get('latency_protocol') == candidate.get('latency_protocol'):
            before = baseline.get('latency_ms', {})
            after = candidate.get('latency_ms', {})
            if isinstance(before.get('p95'), (int, float)) and isinstance(after.get('p95'), (int, float)):
                if before['p95'] > 0:
                    change = after['p95'] / before['p95'] - 1
                    comparisons['p95_latency'] = {'baseline_ms': before['p95'],
                                                    'candidate_ms': after['p95'], 'relative_change': change}
                    threshold = limits['max_p95_latency_regression_pct']
                    if threshold is not None and change * 100 > threshold + 1e-9:
                        failures.append({'kind': 'latency_regression', 'metric': 'p95_latency',
                                         'relative_change_pct': change * 100, 'threshold_pct': threshold})
                    elif change > 0.10:
                        warnings.append({'kind': 'latency_regression', 'metric': 'p95_latency',
                                         'relative_change_pct': change * 100})
        else:
            warnings.append({'kind': 'latency_protocol_mismatch',
                             'reason': 'Latency arms used different warm-up or percentile protocols; latency is not gated.'})
        if candidate.get('cache', {}).get('query_hits', 0) > baseline.get('cache', {}).get('query_hits', 0):
            warnings.append({'kind': 'cache_hits_changed',
                             'baseline': baseline.get('cache'), 'candidate': candidate.get('cache')})
        if baseline.get('reranker_devices') != candidate.get('reranker_devices'):
            warnings.append({'kind': 'reranker_devices_changed',
                             'baseline': baseline.get('reranker_devices'),
                             'candidate': candidate.get('reranker_devices')})
        if baseline.get('index') != candidate.get('index'):
            warnings.append({'kind': 'index_changed', 'baseline': baseline.get('index'),
                             'candidate': candidate.get('index')})
        notices.append({'kind': 'indexes', 'baseline': baseline.get('index'),
                        'candidate': candidate.get('index')})
    return {
        'schema': GATE_SCHEMA,
        'protocol': PROTOCOL,
        'comparable': comparable,
        'passed': not failures,
        'baseline_cohort_id': baseline.get('cohort_id'),
        'candidate_cohort_id': candidate.get('cohort_id'),
        'thresholds': limits,
        'comparisons': comparisons,
        'failures': failures,
        'warnings': warnings,
        'notices': notices,
        'interpretation': ('Deterministic retrieval regression gate on one frozen held-out cohort. It does not '
                           'establish answer correctness, statistical significance, or replace generation, '
                           'RAGAS, and human review.'),
    }


def _finish_manifest(manifest, index_root):
    active = _read_active(index_root)
    evaluated = manifest['identity']['index']
    value = dict(manifest)
    value['index_lifecycle'] = {**manifest.get('index_lifecycle', {}),
                                'completion': {'active': _index_ref(active),
                                               'promotion': promotion_state(active, evaluated)}}
    return value


def run(output, split_path=DEFAULT_SPLIT, raw_dir=DEFAULT_RAW_DIR,
        index_root=DEFAULT_INDEX_ROOT, build_id=None, *, resume=False, warmup_queries=1,
        retriever_factory=None, baseline=None, thresholds=None):
    """Run or resume the retrieval evaluation and optionally gate a baseline."""
    output = Path(output)
    dataset = load_dataset(split_path, raw_dir)
    if output.exists() and not resume:
        raise FileExistsError('Output already exists; choose a new directory or pass --resume')
    if resume and not (output / 'manifest.json').is_file():
        raise FileNotFoundError('No saved manifest to resume')
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        factory = retriever_factory or open_retriever
        retriever = factory(index_root, build_id, output / 'retrieval_cache.sqlite')
        try:
            manifest = build_manifest(dataset, retriever, index_root, warmup_queries, build_id)
            if resume:
                saved = json.loads((output / 'manifest.json').read_text())
                if saved.get('schema') != MANIFEST_SCHEMA:
                    raise ValueError('Unknown saved evaluation manifest')
                if saved.get('run_identity') != manifest['run_identity']:
                    raise ValueError('Saved evaluation identity changed; use a new output directory')
                manifest = saved
            else:
                save(output / 'manifest.json', manifest)
            if warmup_queries:
                for _ in range(warmup_queries):
                    retriever.retrieve('Warm up the local retrieval models before held-out evaluation.')
            rows = []
            for index, question in enumerate(dataset['rows'], start=1):
                qid = question['QUESTION_ID']
                path = output / 'retrieval' / (qid + '.json')
                if path.is_file():
                    if not resume:
                        raise FileExistsError('Retrieval row already exists; pass --resume')
                    row = json.loads(path.read_text())
                    if row.get('question_id') != qid:
                        raise ValueError('Saved retrieval row has the wrong identity')
                else:
                    reference, provenance = reference_for(question, dataset['documents'])
                    result = retriever.retrieve(question['QUESTION_TITLE'] + '\n' + question['QUESTION_TEXT'])
                    row = retrieval_row(qid, question['ANSWERABLE'], result, reference,
                                        provenance.get('document_id'), provenance)
                    save(path, row)
                rows.append(row)
                if index % 10 == 0 or index == len(dataset['rows']):
                    print(f'Retrieval {index}/{len(dataset["rows"])} {qid}', flush=True)
            index = {"build": manifest['identity']['index']['build_id'],
                     "collection": manifest['identity']['index']['collection'],
                     "source_sha256": manifest['identity']['index'].get('source_sha256'),
                     "counts": manifest['identity']['index'].get('counts')}
            summary = summarize_retrieval(rows, dataset, _latency_protocol(warmup_queries), index=index)
            save(output / 'retrieval_summary.json', summary)
            manifest = _finish_manifest(manifest, index_root)
            save(output / 'manifest.json', manifest)
            gate = None
            if baseline is not None:
                gate = compare_summaries(json.loads(Path(baseline).read_text()), summary, thresholds)
                save(output / 'gate.json', gate)
            return summary, gate
        finally:
            close = getattr(retriever, 'close', None)
            if close:
                close()


def _nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('must be finite and nonnegative')
    return value


def _add_gate_arguments(parser):
    parser.add_argument('--max-fused-recall-drop', type=_nonnegative, default=0.0,
                        help='Maximum allowed absolute fused article Recall@10 drop (default 0).')
    parser.add_argument('--max-fused-mrr-drop', type=_nonnegative, default=0.0,
                        help='Maximum allowed absolute fused MRR drop (default 0).')
    parser.add_argument('--max-fused-ndcg-drop', type=_nonnegative, default=0.0,
                        help='Maximum allowed absolute fused nDCG@10 drop (default 0).')
    parser.add_argument('--max-context-hit-drop', type=_nonnegative, default=0.0,
                        help='Maximum allowed absolute selected-gold-document rate drop (default 0).')
    parser.add_argument('--max-reference-coverage-drop', type=_nonnegative, default=0.0,
                        help='Maximum allowed absolute reference-word-run rate drop (default 0).')
    parser.add_argument('--max-p95-latency-regression-pct', type=_nonnegative, default=None,
                        help='Optional maximum allowed p95 latency regression percent; default is warning-only.')


def _thresholds_from_args(args):
    return {
        'fused_article_recall_at_10_drop': args.max_fused_recall_drop,
        'fused_mrr_drop': args.max_fused_mrr_drop,
        'fused_ndcg_at_10_drop': args.max_fused_ndcg_drop,
        'selected_gold_document_rate_drop': args.max_context_hit_drop,
        'reference_word_run_at_least_90_pct_rate_drop': args.max_reference_coverage_drop,
        'max_p95_latency_regression_pct': args.max_p95_latency_regression_pct,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    runner = subs.add_parser('run', help='Evaluate the managed retrieval build on the frozen dev holdout.')
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--split', type=Path, default=DEFAULT_SPLIT)
    runner.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR)
    runner.add_argument('--index-root', type=Path, default=DEFAULT_INDEX_ROOT)
    runner.add_argument('--build', help='Evaluate a staged build without activating it (default: active build).')
    runner.add_argument('--resume', action='store_true')
    runner.add_argument('--no-warmup', action='store_true')
    runner.add_argument('--baseline', type=Path)
    runner.add_argument('--fail-on-regression', action='store_true')
    _add_gate_arguments(runner)
    gate = subs.add_parser('gate', help='Gate a saved candidate summary against a saved baseline.')
    gate.add_argument('--baseline', type=Path, required=True)
    gate.add_argument('--candidate', type=Path, required=True)
    gate.add_argument('--output', type=Path)
    gate.add_argument('--fail-on-regression', action='store_true')
    _add_gate_arguments(gate)
    args = parser.parse_args(argv)
    if args.command == 'gate':
        result = compare_summaries(json.loads(args.baseline.read_text()),
                                   json.loads(args.candidate.read_text()),
                                   _thresholds_from_args(args))
        if args.output:
            save(args.output, result)
        print(json.dumps({k: result[k] for k in ('comparable', 'passed', 'comparisons',
                                                 'failures', 'warnings')}, indent=2))
        if args.fail_on_regression and not result['passed']:
            raise SystemExit(1)
        return
    summary, result = run(
        args.output, args.split, args.raw_dir, args.index_root, args.build,
        resume=args.resume, warmup_queries=0 if args.no_warmup else 1,
        baseline=args.baseline, thresholds=_thresholds_from_args(args))
    print(json.dumps({k: summary[k] for k in ('evaluated', 'metrics', 'latency_ms',
                                               'cache', 'reranker_devices')}, indent=2))
    if result is not None:
        print('Gate passed:', result['passed'])
        print(json.dumps({'failures': result['failures'], 'warnings': result['warnings']}, indent=2))
        if args.fail_on_regression and not result['passed']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
