import copy
import json
from pathlib import Path

import pytest

from scripts.check_benchmarks import validate_benchmark_summary

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / 'evaluations/results/techqa_benchmarks.json'


def published():
    return json.loads(BENCHMARK_PATH.read_text())


def test_published_benchmark_summary_passes():
    summary = validate_benchmark_summary(published())
    assert summary['held_out_questions'] == 259
    assert summary['annotated_questions'] == 113
    assert summary['answer_sample_outcomes'] == {
        'answered': 12, 'withheld': 11, 'clarified': 1, 'errors': 0,
    }
    assert summary['citation_contract'] == {'passes': 12, 'checked': 12}
    assert summary['audited_evidence_coverage'] == {'count': 93, 'contiguous': 85, 'additional': 8}


def mutate(case):
    data = published()
    case(data)
    return data


@pytest.mark.parametrize('case, message', [
    (lambda d: d['owner_reported_quality_comparison'].update(source=''), 'source'),
    (lambda d: d['v8_answer_sample'].update(answered=13), 'outcomes must sum'),
    (lambda d: d['v8_answer_sample'].update(citation_contract_checked=13), 'exceeds its denominator'),
    (lambda d: d['v8_answer_sample'].update(citation_contract_passes=13), 'exceeds its denominator'),
    (lambda d: d['v8_held_out_retrieval'].update(audited_evidence_coverage_count=94), 'Audited evidence coverage'),
    (lambda d: d['v8_held_out_retrieval'].update(
        additional_cases_with_usable_evidence_confirmed_by_assistant=29), 'Confirmed exceptions'),
    (lambda d: d['v8_answer_sample']['assistant_rubric_review_of_released_answers'].update(
        passed_all_three=10), 'passed_all_three'),
    (lambda d: d['v8_answer_sample']['assistant_rubric_review_of_withholding_and_clarification'].update(
        justified=7), 'must sum'),
    (lambda d: d['v8_answer_sample']['generation_latency_seconds'].update(p50=13.0), 'p50'),
    (lambda d: d['retrieval_latency_comparison']['p95_seconds'].update(cpu=float('nan')), 'finite'),
    (lambda d: d['retrieval_latency_comparison'].update(identical_evidence_payloads=260), 'exceeds its denominator'),
    (lambda d: d['exact_repeat_smoke_test']['model_calls'].update(cached=-1), 'integer >= 0'),
    (lambda d: d['v8_held_out_retrieval'].update(annotated_questions=260), 'exceeds its denominator'),
])
def test_inconsistent_benchmark_summaries_are_rejected(case, message):
    with pytest.raises(ValueError, match=message):
        validate_benchmark_summary(mutate(case))


def test_missing_section_and_bad_metric_values_are_rejected():
    data = published()
    del data['v8_answer_sample']
    with pytest.raises(ValueError, match='missing sections'):
        validate_benchmark_summary(data)
    data = published()
    data['owner_reported_quality_comparison']['metrics_percent']['answer_correctness']['updated'] = 101
    with pytest.raises(ValueError, match='between 0 and 100'):
        validate_benchmark_summary(data)
    data = copy.deepcopy(published())
    data['owner_reported_quality_comparison']['metrics_percent'] = {}
    with pytest.raises(ValueError, match='must be nonempty'):
        validate_benchmark_summary(data)
