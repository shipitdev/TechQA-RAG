"""Validate denominators and internal consistency of the published benchmark summary."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / 'evaluations/results/techqa_benchmarks.json'
REQUIRED_SECTIONS = (
    'owner_reported_quality_comparison',
    'v8_held_out_retrieval',
    'v8_answer_sample',
    'retrieval_latency_comparison',
    'exact_repeat_smoke_test',
)


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')
    return float(value)


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be an object')
    return value


def _percentage(value, name, *, allow_none=False):
    if value is None and allow_none:
        return None
    number = _number(value, name)
    if number > 100:
        raise ValueError(f'{name} must be between 0 and 100')
    return number


def _count_between(value, maximum, name):
    value = _integer(value, name)
    if value > maximum:
        raise ValueError(f'{name} exceeds its denominator {maximum}')
    return value


def validate_benchmark_summary(data):
    data = _mapping(data, 'benchmark summary')
    missing = [key for key in REQUIRED_SECTIONS if key not in data]
    if missing:
        raise ValueError('Benchmark summary is missing sections: ' + ', '.join(missing))

    owner = _mapping(data['owner_reported_quality_comparison'], 'owner_reported_quality_comparison')
    _integer(owner.get('cohort_questions'), 'owner_reported_quality_comparison.cohort_questions', minimum=1)
    if not isinstance(owner.get('source'), str) or not owner['source'].strip():
        raise ValueError('Owner-reported source must be a nonempty string')
    if not isinstance(owner.get('per_case_artifacts_included'), bool):
        raise ValueError('per_case_artifacts_included must be boolean')
    metrics = _mapping(owner.get('metrics_percent'), 'owner_reported_quality_comparison.metrics_percent')
    if not metrics:
        raise ValueError('Owner-reported metrics_percent must be nonempty')
    observed = 0
    for name, pair in metrics.items():
        pair = _mapping(pair, f'owner_reported_quality_comparison.metrics_percent.{name}')
        baseline = _percentage(pair.get('baseline'), f'{name}.baseline', allow_none=True)
        updated = _percentage(pair.get('updated'), f'{name}.updated', allow_none=True)
        if baseline is None and updated is None:
            raise ValueError(f'{name} must contain at least one reported percentage')
        observed += int(updated is not None)
    if not observed:
        raise ValueError('Owner-reported comparison must contain at least one updated metric')

    held = _mapping(data['v8_held_out_retrieval'], 'v8_held_out_retrieval')
    questions = _integer(held.get('questions'), 'questions', minimum=1)
    _integer(held.get('indexed_articles'), 'indexed_articles', minimum=1)
    _integer(held.get('indexed_chunks'), 'indexed_chunks', minimum=1)
    annotated = _count_between(held.get('annotated_questions'), questions, 'annotated_questions')
    dense = _count_between(held.get('dense_article_hits_at_10'), annotated, 'dense_article_hits_at_10')
    reranked = _count_between(held.get('reranked_and_fused_article_hits_at_10'), annotated, 'reranked_and_fused_article_hits_at_10')
    in_context = _count_between(held.get('annotated_article_in_final_context'), annotated, 'annotated_article_in_final_context')
    contiguous = _count_between(
        held.get('contiguous_reference_coverage_at_least_90_percent_count'), annotated,
        'contiguous_reference_coverage_at_least_90_percent_count'
    )
    additional = _count_between(
        held.get('additional_cases_with_usable_evidence_confirmed_by_assistant'), annotated,
        'additional_cases_with_usable_evidence_confirmed_by_assistant'
    )
    audited = _count_between(held.get('audited_evidence_coverage_count'), annotated, 'audited_evidence_coverage_count')
    if not contiguous <= audited <= contiguous + additional:
        raise ValueError('Audited evidence coverage must equal deterministic coverage plus confirmed exceptions')
    if additional > annotated - contiguous:
        raise ValueError('Confirmed exceptions exceed the cases below the deterministic threshold')

    sample = _mapping(data['v8_answer_sample'], 'v8_answer_sample')
    sample_questions = _integer(sample.get('questions'), 'v8_answer_sample.questions', minimum=1)
    answered = _count_between(sample.get('answered'), sample_questions, 'v8_answer_sample.answered')
    withheld = _count_between(sample.get('withheld'), sample_questions, 'v8_answer_sample.withheld')
    clarified = _count_between(sample.get('clarified'), sample_questions, 'v8_answer_sample.clarified')
    errors = _count_between(sample.get('generation_errors'), sample_questions, 'v8_answer_sample.generation_errors')
    if answered + withheld + clarified + errors != sample_questions:
        raise ValueError('V8 answer outcomes must sum to the sample question count')
    checked = _count_between(sample.get('citation_contract_checked'), answered, 'citation_contract_checked')
    passes = _count_between(sample.get('citation_contract_passes'), checked, 'citation_contract_passes')
    latency = _mapping(sample.get('generation_latency_seconds'), 'generation_latency_seconds')
    p50 = _number(latency.get('p50'), 'generation_latency_seconds.p50')
    p95 = _number(latency.get('p95'), 'generation_latency_seconds.p95')
    if p50 > p95:
        raise ValueError('generation_latency_seconds.p50 cannot exceed p95')
    released = _mapping(sample.get('assistant_rubric_review_of_released_answers'),
                        'assistant_rubric_review_of_released_answers')
    denominator = _integer(released.get('denominator'), 'released review denominator', minimum=1)
    if denominator != answered:
        raise ValueError('Released review denominator must equal the answered count')
    counts = {}
    for key in ('main_answer_correct', 'complete', 'fully_supported_by_citations', 'passed_all_three'):
        counts[key] = _count_between(released.get(key), denominator, f'released review {key}')
    if counts['passed_all_three'] > min(counts['main_answer_correct'], counts['complete'], counts['fully_supported_by_citations']):
        raise ValueError('passed_all_three cannot exceed its component passes')
    withheld_review = _mapping(
        sample.get('assistant_rubric_review_of_withholding_and_clarification'),
        'assistant_rubric_review_of_withholding_and_clarification'
    )
    review_total = withheld + clarified
    review_counts = {}
    for key in ('justified', 'unjustified', 'unclear'):
        review_counts[key] = _count_between(withheld_review.get(key), review_total, f'withholding review {key}')
    if sum(review_counts.values()) != review_total:
        raise ValueError('Withholding/clarification review counts must sum to withheld + clarified')

    latency_comparison = _mapping(data['retrieval_latency_comparison'], 'retrieval_latency_comparison')
    latency_questions = _integer(latency_comparison.get('questions'), 'retrieval_latency_comparison.questions', minimum=1)
    latency_annotated = _count_between(latency_comparison.get('annotated_questions'), latency_questions,
                                       'retrieval_latency_comparison.annotated_questions')
    _count_between(latency_comparison.get('article_hits_at_10_both_arms'), latency_annotated,
                   'retrieval_latency_comparison.article_hits_at_10_both_arms')
    _count_between(latency_comparison.get('identical_evidence_payloads'), latency_questions,
                   'retrieval_latency_comparison.identical_evidence_payloads')
    p95s = _mapping(latency_comparison.get('p95_seconds'), 'retrieval_latency_comparison.p95_seconds')
    _number(p95s.get('cpu'), 'p95_seconds.cpu')
    _number(p95s.get('apple_gpu'), 'p95_seconds.apple_gpu')

    smoke = _mapping(data['exact_repeat_smoke_test'], 'exact_repeat_smoke_test')
    _integer(smoke.get('unique_questions'), 'exact_repeat_smoke_test.unique_questions', minimum=1)
    wall = _mapping(smoke.get('end_to_end_wall_seconds'), 'exact_repeat_smoke_test.end_to_end_wall_seconds')
    _number(wall.get('fresh'), 'end_to_end_wall_seconds.fresh')
    _number(wall.get('cached'), 'end_to_end_wall_seconds.cached')
    calls = _mapping(smoke.get('model_calls'), 'exact_repeat_smoke_test.model_calls')
    _integer(calls.get('fresh'), 'model_calls.fresh')
    _integer(calls.get('cached'), 'model_calls.cached')
    return {
        'held_out_questions': questions,
        'annotated_questions': annotated,
        'answer_sample_outcomes': {'answered': answered, 'withheld': withheld, 'clarified': clarified, 'errors': errors},
        'citation_contract': {'passes': passes, 'checked': checked},
        'audited_evidence_coverage': {'count': audited, 'contiguous': contiguous, 'additional': additional},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    summary = validate_benchmark_summary(json.loads(args.path.read_text()))
    print(json.dumps(summary, indent=2))
    print('Benchmark summary is internally consistent:', args.path)


if __name__ == '__main__':
    main()
