"""Page outcomes by originating search query, not inferred negative crime counts."""
from collections import Counter
import json
from pathlib import Path


TARGETS = {'assault': {'assault', 'robbery', 'shooting', 'homicide', 'rape'},
           'robbery_street_transit': {'robbery'}, 'robbery_vehicle': {'robbery'},
           'robbery_business': {'robbery'},
           'riot_looting': {'mass_event', 'looting'}, 'protest_blockade': {'mass_event'},
           'transport_strike': {'mass_event'}}


def query_categories(row):
    result = set()
    for reference in row.get('bronze_references', []):
        category = reference.get('query_id')
        if not category and reference.get('file'):
            category = Path(reference['file']).parts[0]
        if category:
            result.add(category)
    return result or {'unknown_source_query'}


def summarize(rows, categories=()):
    counts = {category: Counter() for category in categories}
    for row in rows:
        accepted = Counter(m['event_type'] for m in row.get('mentions', []))
        for category in query_categories(row):
            item = counts.setdefault(category, Counter())
            item['pages'] += 1
            matched = sum(accepted[t] for t in TARGETS.get(category, {category}))
            item['accepted_mentions'] += matched
            if matched:
                item['extracted'] += 1
            elif (row.get('status') == 'error' or row.get('rejected_mentions')
                  or row.get('source_quality') == 'incomplete'
                  or row.get('revalidation_unavailable') or row.get('review_required')):
                item['unresolved'] += 1
            else:
                item['not_confirmed'] += 1
    keys = ['pages', 'extracted', 'not_confirmed', 'unresolved', 'accepted_mentions']
    return {category: {key: item[key] for key in keys} for category, item in sorted(counts.items())}


def load_rows(folder):
    rows = []
    for path in folder.glob('*.json'):
        if path.name in {'manifest.json', 'run.json', 'category_summary.json'}:
            continue
        if path.name.endswith(('.response.json', '.enrichment.json')):
            continue
        row = json.loads(path.read_text())
        if row.get('page_id') and 'bronze_references' in row:
            rows.append(row)
    return rows


def publish(folder, rows, categories=()):
    summary = summarize(rows, categories)
    (folder / 'category_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print('\nLLM results by Tavily search category (pages):')
    print(f'{"category":<24} {"pages":>6} {"extracted":>10} {"not confirmed":>14} {"unresolved":>11}')
    for category, item in summary.items():
        print(f'{category:<24} {item["pages"]:>6} {item["extracted"]:>10} {item["not_confirmed"]:>14} {item["unresolved"]:>11}')
    print('Not confirmed = no accepted target type; unresolved = validation/provider/source failure.')
    print('Pages count once per query per Bronze run; these are not unique event counts.\n')
    return summary
