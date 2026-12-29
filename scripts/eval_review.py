"""Generate and summarize human review scorecards for saved evaluation cases."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.eval_ragas import fingerprint, save
from scripts.eval_suite import load_cases

SCHEMA = 'human_review_summary_v1'
ANSWER_FIELDS = ('correctness', 'completeness', 'citation_support')
ANSWER_VALUES = ('Pass', 'Fail', 'Unclear')
WITHHOLDING_VALUES = ('Justified', 'Unjustified', 'Unclear')
NON_ANSWER_STATUSES = ('insufficient_evidence', 'needs_clarification')
TEMPLATE_FIELDS = ['question_id', 'pipeline_status', *ANSWER_FIELDS, 'withholding', 'notes']


def _field_value(row, field, allowed, *, allow_not_applicable):
    value = (row.get(field) or '').strip()
    if not value:
        return ''
    if value.casefold() in {'not applicable', 'n/a'}:
        if allow_not_applicable:
            return ''
        raise ValueError(f'{field} is not applicable to this case')
    if not allowed:
        raise ValueError(f'{field} is not applicable to this case')
    if value.casefold() not in {item.casefold() for item in allowed}:
        raise ValueError(f'Unsupported {field} value: {value!r}')
    return next(item for item in allowed if item.casefold() == value.casefold())


def template_rows(cases):
    return [{
        'question_id': case['question_id'],
        'pipeline_status': case['status'],
        'correctness': '',
        'completeness': '',
        'citation_support': '',
        'withholding': '',
        'notes': '',
    } for case in cases]


def write_template(cases, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a new scorecard path to preserve the earlier review')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=TEMPLATE_FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(template_rows(cases))
    return len(cases)


def load_scorecard(path):
    path = Path(path)
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        if 'pipeline_status' in fields:
            status_field = 'pipeline_status'
        elif 'status' in fields:
            status_field = 'status'
        else:
            raise ValueError('Scorecard requires a pipeline_status or status column')
        required = {'question_id', *ANSWER_FIELDS, 'withholding'}
        missing = sorted(required - set(fields))
        if missing:
            raise ValueError('Scorecard is missing required columns: ' + ', '.join(missing))
        rows = []
        for line, raw in enumerate(reader, start=2):
            if None in raw:
                raise ValueError(f'Scorecard row {line} has extra columns')
            row = {key: (value or '').strip() for key, value in raw.items()}
            row['pipeline_status'] = row.pop(status_field) if status_field != 'pipeline_status' else row['pipeline_status']
            if not row['question_id']:
                raise ValueError(f'Scorecard row {line} is missing question_id')
            rows.append(row)
    return rows


def summarize_review(cases, rows, *, scorecard_sha256=None):
    if not cases or len({case['question_id'] for case in cases}) != len(cases):
        raise ValueError('Expected nonempty unique cases')
    expected = {case['question_id']: case for case in cases}
    seen = set()
    checked = []
    for row in rows:
        qid = row['question_id']
        if qid in seen:
            raise ValueError(f'Duplicate scorecard row: {qid}')
        if qid not in expected:
            raise ValueError(f'Scorecard row is not in the case manifest: {qid}')
        seen.add(qid)
        case = expected[qid]
        status = case['status']
        if row['pipeline_status'] != status:
            raise ValueError(f'Scorecard status differs from case {qid}')
        answered = status == 'answered'
        withheld = status in NON_ANSWER_STATUSES
        values = {}
        for field in ANSWER_FIELDS:
            values[field] = _field_value(
                row, field, ANSWER_VALUES if answered else (), allow_not_applicable=not answered
            )
        values['withholding'] = _field_value(
            row, 'withholding', WITHHOLDING_VALUES if withheld else (), allow_not_applicable=not withheld
        )
        checked.append((case, values))
    if seen != set(expected):
        missing = len(set(expected) - seen)
        raise ValueError(f'Scorecard is missing {missing} case(s) from the manifest')

    outcomes = Counter(case['status'] for case in cases)
    answered_rows = [(case, values) for case, values in checked if case['status'] == 'answered']
    withheld_rows = [(case, values) for case, values in checked if case['status'] in NON_ANSWER_STATUSES]
    quality = {
        field: Counter(values[field] for _, values in answered_rows if values[field])
        for field in ANSWER_FIELDS
    }
    answer_summary = {'denominator_released': len(answered_rows), 'reviewed_released': 0}
    for field in ANSWER_FIELDS:
        counts = quality[field]
        pass_count, fail_count = counts['Pass'], counts['Fail']
        denominator = pass_count + fail_count
        answer_summary[field] = {
            'pass': pass_count, 'fail': fail_count, 'unclear': counts['Unclear'],
            'unreviewed': len(answered_rows) - sum(counts.values()),
            'pass_rate': pass_count / denominator if denominator else None,
        }
    all_three = Counter()
    for _, values in answered_rows:
        fields = [values[field] for field in ANSWER_FIELDS]
        if any(not value for value in fields):
            all_three['unreviewed'] += 1
        elif any(value == 'Unclear' for value in fields):
            all_three['unclear'] += 1
        elif all(value == 'Pass' for value in fields):
            all_three['pass'] += 1
        else:
            all_three['fail'] += 1
    all_three_denominator = all_three['pass'] + all_three['fail']
    answer_summary['all_three'] = {
        'pass': all_three['pass'], 'fail': all_three['fail'], 'unclear': all_three['unclear'],
        'unreviewed': all_three['unreviewed'],
        'pass_rate': all_three['pass'] / all_three_denominator if all_three_denominator else None,
    }
    answer_summary['reviewed_released'] = sum(
        1 for _, values in answered_rows
        if all(values[field] in ANSWER_VALUES for field in ANSWER_FIELDS)
    )

    withholding_counts = Counter(
        values['withholding'] for _, values in withheld_rows if values['withholding']
    )
    withholding_summary = {
        'denominator_withheld_or_clarified': len(withheld_rows),
        'justified': withholding_counts['Justified'],
        'unjustified': withholding_counts['Unjustified'],
        'unclear': withholding_counts['Unclear'],
        'unreviewed': len(withheld_rows) - sum(withholding_counts.values()),
        'justified_rate': None,
        'by_status': {},
    }
    withholding_denominator = withholding_counts['Justified'] + withholding_counts['Unjustified']
    withholding_summary['justified_rate'] = (
        withholding_counts['Justified'] / withholding_denominator if withholding_denominator else None
    )
    for status in NON_ANSWER_STATUSES:
        subset = [values for case, values in withheld_rows if case['status'] == status]
        counts = Counter(values['withholding'] for values in subset if values['withholding'])
        withholding_summary['by_status'][status] = {
            'total': len(subset), 'justified': counts['Justified'], 'unjustified': counts['Unjustified'],
            'unclear': counts['Unclear'], 'unreviewed': len(subset) - sum(counts.values()),
        }

    unreviewed_ids = []
    operational_errors = []
    for case, values in checked:
        status = case['status']
        if status == 'answered' and not any(values[field] for field in ANSWER_FIELDS):
            unreviewed_ids.append(case['question_id'])
        elif status in NON_ANSWER_STATUSES and not values['withholding']:
            unreviewed_ids.append(case['question_id'])
        elif status == 'generation_error':
            operational_errors.append(case['question_id'])
    identity = sorted(
        (case['question_id'], case['user_input'], case['reference'], case['reference_provenance'])
        for case in cases
    )
    return {
        'schema': SCHEMA,
        'cohort_id': fingerprint(identity),
        'case_count': len(cases),
        'scorecard_sha256': scorecard_sha256,
        'outcomes': dict(outcomes),
        'answer_quality': answer_summary,
        'withholding_quality': withholding_summary,
        'operational_errors': len(operational_errors),
        'operational_error_ids': sorted(operational_errors),
        'unreviewed_case_ids': unreviewed_ids,
        'cases': [
            {'question_id': case['question_id'], 'status': case['status'], **values}
            for case, values in checked
        ],
        'limits': [
            'Human judgments are reviewer judgments, not automated ground truth.',
            'Unclear and unreviewed judgments are excluded from rate denominators and reported separately.',
            'Question, answer, reference, review notes, and evidence text are not copied into this aggregate report.',
            'Status values are checked against the saved case manifest before aggregation.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    template = sub.add_parser('template', help='Create a blank scorecard from saved cases')
    template.add_argument('--cases', type=Path, required=True)
    template.add_argument('--output', type=Path, required=True)
    summary = sub.add_parser('summarize', help='Validate scores and write a private-safe aggregate report')
    summary.add_argument('--cases', type=Path, required=True)
    summary.add_argument('--scores', type=Path, required=True)
    summary.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'template':
        count = write_template(load_cases(args.cases), args.output)
        print(f'Wrote {count} review rows to {args.output}; score fields are blank')
        return
    cases = load_cases(args.cases)
    rows = load_scorecard(args.scores)
    report = summarize_review(
        cases, rows, scorecard_sha256=hashlib.sha256(args.scores.read_bytes()).hexdigest()
    )
    save(args.output, report)
    print(json.dumps({
        'case_count': report['case_count'], 'outcomes': report['outcomes'],
        'answer_quality': report['answer_quality'],
        'withholding_quality': report['withholding_quality'],
    }, indent=2))
    print('Saved', args.output)


if __name__ == '__main__':
    main()
