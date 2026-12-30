import copy
import json
from pathlib import Path

import pytest

from scripts import eval_pipeline as ep
from scripts.audit_techqa import sha256


def dataset_files(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    documents = {'docA': {'text': 'Apply the update and restart the server.'},
                 'docB': {'text': 'Collect the logs before opening a case.'}}
    rows = [
        {'QUESTION_ID': 'DEV_Q001', 'ANSWERABLE': 'Y', 'DOCUMENT': 'docA',
         'START_OFFSET': 0, 'END_OFFSET': len(documents['docA']['text']),
         'QUESTION_TITLE': 'Q1 Which fix applies?', 'QUESTION_TEXT': 'Q1 Explain.'},
        {'QUESTION_ID': 'DEV_Q002', 'ANSWERABLE': 'N', 'DOCUMENT': 'docB',
         'START_OFFSET': 0, 'END_OFFSET': 0,
         'QUESTION_TITLE': 'Q2 Is there a documented answer?', 'QUESTION_TEXT': 'Q2 Explain.'},
    ]
    (raw / 'dev_Q_A.json').write_text(json.dumps(rows))
    (raw / 'training_dev_technotes.json').write_text(json.dumps(documents))
    split = {
        'source_hashes': {name: sha256(raw / name)
                          for name in ('dev_Q_A.json', 'training_dev_technotes.json')},
        'supplementary_dev_ids': ['DEV_Q001', 'DEV_Q002'],
        'final_dev_ids': ['DEV_Q001', 'DEV_Q002'],
    }
    split_path = tmp_path / 'split.json'
    split_path.write_text(json.dumps(split))
    return split_path, raw, documents


def index_root(tmp_path):
    root = tmp_path / 'indexes'
    base = {
        'build_id': 'base', 'collection': 'techqa_base', 'parent': None,
        'source_sha256': 'b' * 64, 'counts': {'documents': 2, 'chunks': 2},
        'corpus_version': 'html_v1', 'encoder': {'models_sha256': 'encoder'},
    }
    candidate = {
        'build_id': 'candidate', 'collection': 'techqa_candidate', 'parent': 'base',
        'source_sha256': 'a' * 64, 'counts': {'documents': 2, 'chunks': 2},
        'corpus_version': 'html_v1', 'encoder': {'models_sha256': 'encoder'},
    }
    for manifest in (base, candidate):
        directory = root / manifest['build_id']
        directory.mkdir(parents=True)
        (directory / 'manifest.json').write_text(json.dumps(manifest))
    (root / 'active.json').write_text(json.dumps(base))
    return root


class FakeRetriever:
    def __init__(self, documents, calls, identity=None):
        self.documents, self.calls = documents, calls
        self.identity = identity or {'collection': 'techqa_candidate', 'build': 'candidate'}
        self.reranker_device = 'auto'
        self.reranker_batch_size = 8
        self.reranker_sort_by_length = True
        self.closed = False

    def retrieve(self, question):
        self.calls.append(question)
        if 'Q1' in question:
            return {
                'candidate_chunk_ids': ['k1', 'k2'],
                'ranked_chunk_ids': ['k2', 'k1'],
                'candidate_documents': {'k1': 'docA', 'k2': 'docB'},
                'sources': [{'document_id': 'docA', 'text': self.documents['docA']['text']}],
                'metrics': {'total_ms': 12.0, 'embed_ms': 5.0, 'search_ms': 2.0,
                            'rerank_ms': 4.0, 'pack_ms': 1.0, 'query_cache_hits': 0,
                            'pair_cache_hits': 0, 'reranker_device': 'cpu'},
            }
        return {
            'candidate_chunk_ids': ['k2'], 'ranked_chunk_ids': ['k2'],
            'candidate_documents': {'k2': 'docB'}, 'sources': [],
            'metrics': {'total_ms': 8.0, 'query_cache_hits': 0, 'pair_cache_hits': 0,
                        'reranker_device': 'cpu'},
        }

    def index_identity(self):
        return self.identity

    def close(self):
        self.closed = True


def run_args(tmp_path):
    split, raw, documents = dataset_files(tmp_path)
    root = index_root(tmp_path)
    calls = []
    return {
        'output': tmp_path / 'run',
        'split_path': split,
        'raw_dir': raw,
        'index_root': root,
        'documents': documents,
        'calls': calls,
    }


def test_load_dataset_validates_pinned_inputs_and_references(tmp_path):
    args = run_args(tmp_path)
    dataset = ep.load_dataset(args['split_path'], args['raw_dir'])
    assert dataset['ids'] == ['DEV_Q001', 'DEV_Q002']
    assert dataset['rows'][0]['ANSWERABLE'] == 'Y'
    with pytest.raises(ValueError, match='Invalid original reference coordinates'):
        ep.reference_for({**dataset['rows'][0], 'END_OFFSET': 9999}, dataset['documents'])
    (args['raw_dir'] / 'dev_Q_A.json').write_text('[]')
    with pytest.raises(ValueError, match='Pinned held-out input changed'):
        ep.load_dataset(args['split_path'], args['raw_dir'])


def test_rank_word_match_and_retrieval_row_are_deterministic():
    documents = {'docA': {'text': 'Apply the update and restart the server.'}}
    question = {'ANSWERABLE': 'Y', 'DOCUMENT': 'docA', 'START_OFFSET': 0,
                'END_OFFSET': len(documents['docA']['text'])}
    reference, provenance = ep.reference_for(question, documents)
    result = {
        'candidate_chunk_ids': ['k1', 'k2', 'k3'],
        'ranked_chunk_ids': ['k2', 'k1', 'k3'],
        'candidate_documents': {'k1': 'docB', 'k2': 'docA', 'k3': 'docA'},
        'sources': [{'document_id': 'docA', 'text': documents['docA']['text']}],
        'metrics': {'total_ms': 12.0, 'query_cache_hits': 0, 'pair_cache_hits': 0,
                    'reranker_device': 'mps'},
    }
    row = ep.retrieval_row('DEV_Q001', 'Y', result, reference, provenance['document_id'], provenance)
    assert row['dense_rank'] == 2
    assert row['fused_rank'] == 1
    assert row['selected_gold_document'] is True
    assert row['reference_word_run_ratio'] == 1.0
    assert ep.document_rank(['a', 'a', 'b'], {'a': 'docA', 'b': 'docB'}, 'docB') == 2
    assert ep.longest_contiguous_match('Alpha beta gamma', 'beta gamma delta') == pytest.approx(2 / 3)
    assert ep.longest_contiguous_match('', 'anything') == 0.0


def test_run_records_manifest_metrics_and_resumes(tmp_path):
    args = run_args(tmp_path)
    summary, gate = ep.run(
        args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
        warmup_queries=0, retriever_factory=lambda *_: FakeRetriever(args['documents'], args['calls']))
    assert gate is None
    assert summary['evaluated'] == summary['expected'] == 2
    assert summary['annotated_answer_cases'] == 1
    assert summary['without_annotated_answer'] == 1
    assert summary['metrics']['dense_article_recall_at_10'] == {'numerator': 1, 'denominator': 1, 'value': 1.0}
    assert summary['metrics']['fused_mrr']['value'] == 0.5
    assert summary['index']['build'] == 'candidate'
    assert summary['latency_ms']['p50'] == 8.0
    assert summary['latency_ms']['p95'] == 12.0
    manifest = json.loads((args['output'] / 'manifest.json').read_text())
    assert manifest['run_identity']
    assert manifest['index_lifecycle']['evaluated']['build_id'] == 'candidate'
    assert manifest['index_lifecycle']['active']['build_id'] == 'base'
    assert manifest['index_lifecycle']['promotion']['state'] == 'staged'
    assert manifest['index_lifecycle']['promotion']['eligible'] is True
    assert manifest['index_lifecycle']['rollback_to'] == 'base'
    assert manifest['index_lifecycle']['completion']['active']['build_id'] == 'base'
    assert (args['output'] / 'retrieval' / 'DEV_Q001.json').is_file()
    assert len(args['calls']) == 2

    resumed_calls = []
    again, _ = ep.run(
        args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
        resume=True, warmup_queries=0,
        retriever_factory=lambda *_: FakeRetriever(args['documents'], resumed_calls))
    assert resumed_calls == []
    assert again == summary
    with pytest.raises(FileExistsError):
        ep.run(args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
               warmup_queries=0,
               retriever_factory=lambda *_: FakeRetriever(args['documents'], []))


def test_resume_rejects_changed_index_identity(tmp_path):
    args = run_args(tmp_path)
    ep.run(args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
           warmup_queries=0,
           retriever_factory=lambda *_: FakeRetriever(args['documents'], args['calls']))
    path = args['index_root'] / 'candidate' / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['counts'] = {'documents': 3, 'chunks': 3}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='identity changed'):
        ep.run(args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
               resume=True, warmup_queries=0,
               retriever_factory=lambda *_: FakeRetriever(args['documents'], []))


def test_active_build_evaluation_resolves_active_identity(tmp_path):
    args = run_args(tmp_path)
    identity = {'collection': 'techqa_base', 'build': 'base'}
    summary, _ = ep.run(
        args['output'], args['split_path'], args['raw_dir'], args['index_root'],
        warmup_queries=0,
        retriever_factory=lambda *_: FakeRetriever(args['documents'], args['calls'], identity))
    assert summary['index']['build'] == 'base'
    manifest = json.loads((args['output'] / 'manifest.json').read_text())
    assert manifest['index_lifecycle']['promotion']['state'] == 'active'
    assert manifest['index_lifecycle']['rollback_to'] is None
    assert manifest['index_lifecycle']['active']['build_id'] == 'base'


def test_summary_gate_detects_quality_latency_and_cohort_regressions(tmp_path):
    args = run_args(tmp_path)
    summary, _ = ep.run(
        args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
        warmup_queries=0,
        retriever_factory=lambda *_: FakeRetriever(args['documents'], args['calls']))
    passing = ep.compare_summaries(summary, summary)
    assert passing['passed'] and passing['comparable'] and passing['failures'] == []

    dropped = copy.deepcopy(summary)
    dropped['metrics']['fused_article_recall_at_10'] = {'numerator': 0, 'denominator': 1, 'value': 0.0}
    failed = ep.compare_summaries(summary, dropped)
    assert not failed['passed'] and failed['comparable']
    assert any(item['kind'] == 'quality_regression' and item['metric'] == 'fused_article_recall_at_10'
               for item in failed['failures'])
    tolerated = ep.compare_summaries(summary, dropped, {'fused_article_recall_at_10_drop': 1.0})
    assert tolerated['passed']

    mismatched = copy.deepcopy(summary)
    mismatched['cohort_id'] = 'other-cohort'
    bad_cohort = ep.compare_summaries(summary, mismatched)
    assert not bad_cohort['passed'] and not bad_cohort['comparable']
    assert any(item['kind'] == 'cohort_mismatch' for item in bad_cohort['failures'])

    slower = copy.deepcopy(summary)
    slower['latency_ms']['p95'] = 30.0
    warning_only = ep.compare_summaries(summary, slower)
    assert warning_only['passed']
    assert any(item['kind'] == 'latency_regression' for item in warning_only['warnings'])
    gated = ep.compare_summaries(summary, slower, {'max_p95_latency_regression_pct': 50.0})
    assert not gated['passed']
    assert any(item['kind'] == 'latency_regression' for item in gated['failures'])

    wrong_denominator = copy.deepcopy(summary)
    wrong_denominator['metrics']['fused_mrr']['denominator'] = 2
    bad_denominator = ep.compare_summaries(summary, wrong_denominator)
    assert not bad_denominator['comparable']
    assert any(item['kind'] == 'denominator_mismatch' for item in bad_denominator['failures'])


def test_cli_gate_writes_result_and_fails_when_requested(tmp_path):
    args = run_args(tmp_path)
    summary, _ = ep.run(
        args['output'], args['split_path'], args['raw_dir'], args['index_root'], 'candidate',
        warmup_queries=0,
        retriever_factory=lambda *_: FakeRetriever(args['documents'], args['calls']))
    baseline = tmp_path / 'baseline.json'
    candidate = tmp_path / 'candidate.json'
    gate = tmp_path / 'gate.json'
    baseline.write_text(json.dumps(summary))
    changed = copy.deepcopy(summary)
    changed['metrics']['fused_article_recall_at_10'] = {'numerator': 0, 'denominator': 1, 'value': 0.0}
    candidate.write_text(json.dumps(changed))
    ep.main(['gate', '--baseline', str(baseline), '--candidate', str(candidate),
             '--output', str(gate)])
    value = json.loads(gate.read_text())
    assert not value['passed']
    with pytest.raises(SystemExit) as exc:
        ep.main(['gate', '--baseline', str(baseline), '--candidate', str(candidate),
                 '--fail-on-regression'])
    assert exc.value.code == 1


def test_promotion_state_marks_stale_builds():
    active = {'build_id': 'candidate', 'parent': 'base'}
    evaluated = {'build_id': 'other', 'parent': 'old-build'}
    state = ep.promotion_state(active, evaluated)
    assert state['eligible'] is False
    assert state['state'] == 'stale'
    assert ep.promotion_state(active, {'build_id': 'candidate'})['state'] == 'active'
    assert ep.promotion_state(None, {'build_id': 'candidate'})['eligible'] is True
