import csv
import json

import pytest

from scripts.eval_review import (
    ANSWER_FIELDS,
    load_scorecard,
    summarize_review,
    template_rows,
    write_template,
)


def make_case(qid, status='answered', **overrides):
    return {
        'question_id': qid,
        'user_input': 'Which setting?',
        'reference': 'Use the documented setting.',
        'reference_provenance': {'document_id': 'doc', 'view': 'test', 'start': 0, 'end': 10},
        'response': 'Use the documented setting. [S1]',
        'citations': ['S1'],
        'sources': [{'id': 'S1', 'document_id': 'doc', 'text': 'Use the documented setting.'}],
        'status': status,
        **overrides,
    }


def make_rows():
    return [
        {'question_id': 'Q1', 'pipeline_status': 'answered', 'correctness': 'Pass',
         'completeness': 'Pass', 'citation_support': 'Pass', 'withholding': '', 'notes': 'private' },
        {'question_id': 'Q2', 'pipeline_status': 'answered', 'correctness': 'Pass',
         'completeness': 'Fail', 'citation_support': 'Unclear', 'withholding': 'Not applicable', 'notes': ''},
        {'question_id': 'Q3', 'pipeline_status': 'insufficient_evidence', 'correctness': '',
         'completeness': '', 'citation_support': '', 'withholding': 'Justified', 'notes': ''},
        {'question_id': 'Q4', 'pipeline_status': 'needs_clarification', 'correctness': '',
         'completeness': '', 'citation_support': '', 'withholding': 'Unclear', 'notes': ''},
        {'question_id': 'Q5', 'pipeline_status': 'generation_error', 'correctness': '',
         'completeness': '', 'citation_support': '', 'withholding': '', 'notes': ''},
    ]


def make_cases():
    return [
        make_case('Q1'), make_case('Q2'),
        make_case('Q3', 'insufficient_evidence'),
        make_case('Q4', 'needs_clarification'),
        make_case('Q5', 'generation_error'),
    ]


def test_template_has_blank_review_fields_and_refuses_overwrite(tmp_path):
    cases = make_cases()
    rows = template_rows(cases)
    assert len(rows) == len(cases)
    assert [row['question_id'] for row in rows] == [case['question_id'] for case in cases]
    assert [row['pipeline_status'] for row in rows] == [case['status'] for case in cases]
    assert all(row[field] == '' for row in rows for field in (*ANSWER_FIELDS, 'withholding', 'notes'))
    output = tmp_path / 'review.csv'
    assert write_template(cases, output) == len(cases)
    with output.open(newline='', encoding='utf-8') as stream:
        saved = list(csv.DictReader(stream))
    assert saved == [{key: str(value) for key, value in row.items()} for row in rows]
    with pytest.raises(FileExistsError, match='new scorecard'):
        write_template(cases, output)


def test_load_scorecard_accepts_status_alias_and_extra_columns(tmp_path):
    path = tmp_path / 'scores.csv'
    path.write_text('question_id,status,correctness,completeness,citation_support,withholding,reviewer,notes\n'
                    'Q1,answered,Pass,Pass,Pass,Not applicable,reviewer-a,ok\n')
    rows = load_scorecard(path)
    assert rows[0]['pipeline_status'] == 'answered'
    assert rows[0]['question_id'] == 'Q1'
    assert rows[0]['reviewer'] == 'reviewer-a'


def test_scorecard_requires_columns(tmp_path):
    path = tmp_path / 'scores.csv'
    path.write_text('question_id,pipeline_status,correctness\nQ1,answered,Pass\n')
    with pytest.raises(ValueError, match='missing required columns'):
        load_scorecard(path)


def test_summary_reports_denominators_and_excludes_unclear_and_unreviewed():
    report = summarize_review(make_cases(), make_rows(), scorecard_sha256='abc')
    assert report['schema'] == 'human_review_summary_v1'
    assert report['case_count'] == 5
    assert report['scorecard_sha256'] == 'abc'
    assert report['outcomes'] == {
        'answered': 2, 'insufficient_evidence': 1, 'needs_clarification': 1, 'generation_error': 1,
    }
    assert report['answer_quality']['denominator_released'] == 2
    assert report['answer_quality']['reviewed_released'] == 2
    assert report['answer_quality']['correctness'] == {
        'pass': 2, 'fail': 0, 'unclear': 0, 'unreviewed': 0, 'pass_rate': 1.0,
    }
    assert report['answer_quality']['completeness'] == {
        'pass': 1, 'fail': 1, 'unclear': 0, 'unreviewed': 0, 'pass_rate': 0.5,
    }
    assert report['answer_quality']['citation_support'] == {
        'pass': 1, 'fail': 0, 'unclear': 1, 'unreviewed': 0, 'pass_rate': 1.0,
    }
    assert report['answer_quality']['all_three'] == {
        'pass': 1, 'fail': 0, 'unclear': 1, 'unreviewed': 0, 'pass_rate': 1.0,
    }
    assert report['withholding_quality']['denominator_withheld_or_clarified'] == 2
    assert report['withholding_quality']['justified'] == 1
    assert report['withholding_quality']['unjustified'] == 0
    assert report['withholding_quality']['unclear'] == 1
    assert report['withholding_quality']['unreviewed'] == 0
    assert report['withholding_quality']['justified_rate'] == 1.0
    assert report['withholding_quality']['by_status']['insufficient_evidence']['justified'] == 1
    assert report['withholding_quality']['by_status']['needs_clarification']['unclear'] == 1
    assert report['unreviewed_case_ids'] == []
    assert report['operational_errors'] == 1
    assert report['operational_error_ids'] == ['Q5']
    assert [row['question_id'] for row in report['cases']] == ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']


def test_blank_and_partial_reviews_are_reported_not_zeroes():
    cases = [make_case('A'), make_case('B'), make_case('C', 'insufficient_evidence')]
    rows = [
        {'question_id': 'A', 'pipeline_status': 'answered', 'correctness': '', 'completeness': '',
         'citation_support': '', 'withholding': '', 'notes': ''},
        {'question_id': 'B', 'pipeline_status': 'answered', 'correctness': 'Pass', 'completeness': '',
         'citation_support': '', 'withholding': '', 'notes': ''},
        {'question_id': 'C', 'pipeline_status': 'insufficient_evidence', 'correctness': '',
         'completeness': '', 'citation_support': '', 'withholding': '', 'notes': ''},
    ]
    report = summarize_review(cases, rows)
    assert report['answer_quality']['reviewed_released'] == 0
    assert report['answer_quality']['correctness']['pass'] == 1
    assert report['answer_quality']['correctness']['unreviewed'] == 1
    assert report['answer_quality']['completeness']['pass_rate'] is None
    assert report['answer_quality']['completeness']['unreviewed'] == 2
    assert report['answer_quality']['all_three']['unreviewed'] == 2
    assert report['answer_quality']['all_three']['pass_rate'] is None
    assert report['withholding_quality']['unreviewed'] == 1
    assert report['withholding_quality']['justified_rate'] is None
    assert report['withholding_quality']['by_status']['insufficient_evidence']['unreviewed'] == 1
    assert report['unreviewed_case_ids'] == ['A', 'C']


def test_summary_is_case_insensitive_and_accepts_not_applicable_placeholders():
    cases = [make_case('A'), make_case('B', 'insufficient_evidence')]
    rows = [
        {'question_id': 'A', 'pipeline_status': 'answered', 'correctness': 'pass', 'completeness': 'PASS',
         'citation_support': 'Pass', 'withholding': 'not applicable', 'notes': ''},
        {'question_id': 'B', 'pipeline_status': 'insufficient_evidence', 'correctness': 'n/a',
         'completeness': 'Not Applicable', 'citation_support': '', 'withholding': 'JUSTIFIED', 'notes': ''},
    ]
    report = summarize_review(cases, rows)
    assert report['answer_quality']['all_three']['pass'] == 1
    assert report['withholding_quality']['justified'] == 1


def test_invalid_review_fields_and_membership_are_rejected():
    cases = make_cases()
    base = make_rows()
    bad_value = [dict(row) for row in base]; bad_value[0]['correctness'] = 'Maybe'
    with pytest.raises(ValueError, match='Unsupported correctness'):
        summarize_review(cases, bad_value)
    wrong_field = [dict(row) for row in base]; wrong_field[2]['correctness'] = 'Pass'
    with pytest.raises(ValueError, match='not applicable'):
        summarize_review(cases, wrong_field)
    wrong_na = [dict(row) for row in base]; wrong_na[0]['withholding'] = 'Justified'
    with pytest.raises(ValueError, match='not applicable'):
        summarize_review(cases, wrong_na)
    error_value = [dict(row) for row in base]; error_value[4]['withholding'] = 'Justified'
    with pytest.raises(ValueError, match='not applicable'):
        summarize_review(cases, error_value)
    duplicate = [dict(row) for row in base]; duplicate[-1] = dict(duplicate[0]); duplicate[-1]['question_id'] = 'Q1'
    with pytest.raises(ValueError, match='Duplicate'):
        summarize_review(cases, duplicate)
    missing = base[:-1]
    with pytest.raises(ValueError, match='missing'):
        summarize_review(cases, missing)
    extra = base + [dict(base[0], question_id='Q99')]
    with pytest.raises(ValueError, match='not in the case manifest'):
        summarize_review(cases, extra)
    stale = [dict(row) for row in base]; stale[0]['pipeline_status'] = 'insufficient_evidence'
    with pytest.raises(ValueError, match='status differs'):
        summarize_review(cases, stale)


def test_summary_does_not_copy_private_text_or_notes():
    cases = [make_case('Q1'), make_case('Q2', 'insufficient_evidence')]
    cases[0]['user_input'] = 'PRIVATE_QUESTION'
    cases[0]['reference'] = 'PRIVATE_REFERENCE'
    cases[0]['response'] = 'PRIVATE_RESPONSE'
    rows = [
        {'question_id': 'Q1', 'pipeline_status': 'answered', 'correctness': 'Pass', 'completeness': 'Pass',
         'citation_support': 'Pass', 'withholding': '', 'notes': 'PRIVATE_NOTE'},
        {'question_id': 'Q2', 'pipeline_status': 'insufficient_evidence', 'correctness': '',
         'completeness': '', 'citation_support': '', 'withholding': 'Justified', 'notes': 'PRIVATE_NOTE'},
    ]
    dumped = json.dumps(summarize_review(cases, rows))
    for marker in ('PRIVATE_QUESTION', 'PRIVATE_REFERENCE', 'PRIVATE_RESPONSE', 'PRIVATE_NOTE'):
        assert marker not in dumped
