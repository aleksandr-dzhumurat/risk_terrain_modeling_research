"""Export a frozen Silver batch benchmark or replay its validator offline."""
import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from .cities import CITIES
from .extract import digest, load_latest, publication_day, validate
from .silver_batch_manifest import load_batch


EXTRACTION = 'llm_extraction.jsonl'
VALIDATION = 'page_validation.jsonl'
FULL_TEXT_KINDS = {'raw_content', 'tavily_extract'}
VALIDATION_FIELDS = (
    'status', 'relevance_reason', 'insufficient_evidence_reason',
    'excluded_event_type_counts', 'original_status', 'envelope_warnings',
    'mentions', 'rejected_mentions', 'validation_status', 'validation_version',
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def export_dataset(manifest_path, out, *, full_text_only=False):
    manifest = read_json(manifest_path)
    city = manifest['city']
    bronze_batch_path = manifest.get('source_bronze_batch_manifest')
    bronze_batch_source = None
    if bronze_batch_path:
        raw_batch = Path(bronze_batch_path).read_bytes()
        if digest(raw_batch) != manifest['source_bronze_batch_sha256']:
            raise ValueError('Pinned Bronze batch manifest has changed')
        bronze_batch_source = json.loads(raw_batch).get('source')
    extraction, validation, skipped, prompts = [], [], [], {}
    for folder, run_manifest in load_batch(manifest_path, city):
        config = read_json(folder / 'run.json')
        bronze = Path(config['bronze_path'])
        _, hashes, pages = load_latest(bronze.parent, bronze)
        if hashes != config['input_sha256']:
            raise ValueError(f'Pinned Bronze files have changed: {bronze}')
        by_id = {digest(page['url'].encode()): page for page in pages}
        prompt = (folder / 'prompt.txt').read_bytes()
        prompt_sha = digest(prompt)
        if prompt_sha != config['prompt_sha256']:
            raise ValueError(f'Prompt checksum mismatch: {folder}')
        prompts[prompt_sha] = prompt
        sources = sorted(folder.glob('*.source.txt'))
        if len(sources) != run_manifest['n_pages_processed']:
            raise ValueError(f'Unexpected number of page sources: {folder}')
        for source in sources:
            page_id = source.name.removesuffix('.source.txt')
            case = dict(case_id=f'{folder.name}/{page_id}', page_id=page_id,
                        silver_run_id=folder.name, bronze_run_id=config['bronze_run_id'])
            row = read_json(folder / f'{page_id}.json')
            if full_text_only and row['text_kind'] not in FULL_TEXT_KINDS:
                skipped.append(dict(case, reason='snippet_only', status=row['status']))
                continue
            source_bytes = source.read_bytes()
            if digest(source_bytes) != row['llm_input_text_sha256']:
                raise ValueError(f'Input checksum mismatch: {source}')
            text = source_bytes.decode('utf-8')
            page = by_id[page_id]
            reference = page['reference_date']
            published = row.get('published_date')
            local_day = publication_day(published, city)
            request = dict(url=row.get('canonical_url') or row['url'], title=page.get('title'),
                           published_date=published, source_text_kind=row['text_kind'],
                           source_content_kind=row['source_content_kind'],
                           publication_day_local=local_day.isoformat() if local_day else None,
                           collection_reference_date=reference, city_timezone=CITIES[city]['timezone'],
                           source_text=text)
            response_path = folder / f'{page_id}.response.json'
            response = None
            if response_path.is_file():
                raw = response_path.read_bytes()
                if digest(raw) != row.get('response_sha256'):
                    raise ValueError(f'Response checksum mismatch: {response_path}')
                response = json.loads(raw)
            exclusion = None
            if row.get('llm_skipped'):
                exclusion = 'llm_skipped'
            elif response is None or response.get('finish_reason') != 'stop':
                exclusion = row.get('provider_code') or row.get('reason') or 'no_complete_response'
            else:
                try:
                    output = json.loads(response['text'])
                except (TypeError, ValueError):
                    exclusion = 'invalid_response_json'
                else:
                    if not isinstance(output, dict) or 'original_status' not in row:
                        exclusion = 'no_validation_result'
            if exclusion:
                skipped.append(dict(case, reason=exclusion, status=row['status']))
                continue
            extraction.append(dict(case, input=request, expected=output,
                                   prompt_file=f'prompts/{prompt_sha}.txt',
                                   prompt_version=config['prompt_version'], response_mode=config['response_mode'],
                                   baseline_model=response.get('model'), response_reused=row.get('response_reused', False)))
            validation.append(dict(case, input=dict(
                value=output, text=text, published_date=published, reference_date=reference,
                city=city, text_is_plain=True, excluded_event_types=config['silver_excluded_event_types']),
                expected={key: row[key] for key in VALIDATION_FIELDS}))

    out.mkdir(parents=True, exist_ok=False)
    (out / 'prompts').mkdir()
    for sha, prompt in prompts.items():
        (out / 'prompts' / f'{sha}.txt').write_bytes(prompt)
    write_jsonl(out / EXTRACTION, extraction)
    write_jsonl(out / VALIDATION, validation)
    write_jsonl(out / 'excluded_pages.jsonl', skipped)
    summary = dict(schema_version=1, city=city, source_batch_id=manifest['batch_id'],
                   source_manifest_sha256=digest(manifest_path.read_bytes()),
                   source_bronze_batch_manifest=bronze_batch_path,
                   source_bronze_batch_sha256=manifest.get('source_bronze_batch_sha256'),
                   source_bronze_batch_provider=bronze_batch_source,
                   text_policy='full_text_only' if full_text_only else 'all_source_text_kinds',
                   label_provenance='historical_model_and_validator_outputs_not_human_ground_truth',
                   n_pages=len(extraction) + len(skipped), n_extraction=len(extraction),
                   n_validation=len(validation), n_excluded=len(skipped),
                   extraction_source_text_kinds=dict(Counter(row['input']['source_text_kind'] for row in extraction)),
                   extraction_statuses=dict(Counter(row['expected']['status'] for row in extraction)),
                   validation_statuses=dict(Counter(row['expected']['validation_status'] for row in validation)),
                   exclusion_reasons=dict(Counter(row['reason'] for row in skipped)))
    (out / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def comparable(value):
    """Warning order is unstable across Python hash seeds; mention order is not."""
    if isinstance(value, dict):
        return {key: sorted(item) if key in {'validation_warnings', 'warnings', 'envelope_warnings'}
                and isinstance(item, list) else comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [comparable(item) for item in value]
    return value


def replay(path):
    cases, mismatches = 0, []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            actual = validate(**row['input'])
            diff = [key for key, expected in row['expected'].items()
                    if key not in actual or comparable(actual[key]) != comparable(expected)]
            if diff:
                mismatches.append(dict(case_id=row['case_id'], fields=diff))
            cases += 1
    return dict(cases=cases, matched=cases - len(mismatches), mismatches=mismatches)


def literal_fields(output):
    """Count non-null values by field path, without retaining mention identity."""
    fields = Counter()

    def visit(path, value):
        if isinstance(value, dict):
            for key, item in value.items():
                visit((*path, key), item)
        elif value is not None:
            if isinstance(value, str):
                value = unicodedata.normalize('NFC', ''.join(value.split()))
            elif type(value) not in (int, float, bool):
                raise ValueError(f'Expected a scalar at {".".join(path)}')
            fields[path, type(value).__name__, value] += 1

    mentions = output.get('mentions') if isinstance(output, dict) else None
    if not isinstance(mentions, list) or any(not isinstance(item, dict) for item in mentions):
        raise ValueError('Expected an extraction object with a mentions array of objects')
    for mention in mentions:
        visit((), mention)
    return fields


def load_cases(path, field):
    cases = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            case_id = row['case_id']
            if case_id in cases:
                raise ValueError(f'Duplicate case_id in {path}: {case_id}')
            cases[case_id] = literal_fields(row[field])
    return cases


def agreement_counts(matched, predicted, reference):
    return dict(matched=matched, predicted=predicted, reference=reference,
                precision=matched / predicted if predicted else None,
                recall=matched / reference if reference else None,
                f1=2 * matched / (predicted + reference) if predicted + reference else None)


def score_extraction(dataset, predictions):
    reference = load_cases(dataset, 'expected')
    predicted = load_cases(predictions, 'prediction')
    unknown = predicted.keys() - reference.keys()
    if unknown:
        raise ValueError(f'Unknown prediction case_id: {min(unknown)}')
    if not reference:
        raise ValueError('Extraction dataset is empty')
    fields = [Counter() for _ in range(3)]
    for case_id, expected in reference.items():
        actual = predicted.get(case_id, Counter())
        for totals, values in zip(fields, (expected & actual, actual, expected)):
            for (path, _, _), count in values.items():
                totals['.'.join(path)] += count
    return dict(cases=len(reference), prediction_cases=len(predicted),
                missing_prediction_cases=len(reference) - len(predicted),
                metric='per_article_literal_mention_field_agreement_with_saved_model',
                overall=agreement_counts(*(sum(counts.values()) for counts in fields)),
                by_field={key: agreement_counts(*(counts[key] for counts in fields))
                          for key in sorted(fields[1].keys() | fields[2].keys())})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--silver-batch-manifest', type=Path, required=True)
    export.add_argument('--out', type=Path, required=True)
    export.add_argument('--full-text-only', action='store_true', help='Exclude snippet-only inputs')
    check = commands.add_parser('replay')
    check.add_argument('dataset', type=Path, help=f'Path to {VALIDATION}')
    score = commands.add_parser('score-extraction')
    score.add_argument('dataset', type=Path, help=f'Path to {EXTRACTION}')
    score.add_argument('predictions', type=Path, help='JSONL with case_id and prediction objects')
    args = parser.parse_args(argv)
    if args.command == 'export':
        result = export_dataset(args.silver_batch_manifest, args.out, full_text_only=args.full_text_only)
        print(json.dumps(dict(output=str(args.out), **result), ensure_ascii=False))
        return 0
    if args.command == 'score-extraction':
        print(json.dumps(score_extraction(args.dataset, args.predictions), ensure_ascii=False, indent=2))
        return 0
    result = replay(args.dataset)
    print(json.dumps(result, ensure_ascii=False))
    return int(not result['cases'] or bool(result['mismatches']))


if __name__ == '__main__':
    raise SystemExit(main())
