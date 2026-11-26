"""Pinned Silver batch manifests; optionally reconstruct a completed historical batch."""
import argparse
import hashlib
import json
import shlex
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .cities import ROOT, CITIES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Silver timestamp requires timezone')
    return result


class BatchManifest:
    def __init__(self, silver_root, city, bronze_ids, *, reconstructed=False):
        batch_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
        self.path = silver_root.resolve().parent.parent / 'silver_batches' / city / batch_id / 'manifest.json'
        self.path.parent.mkdir(parents=True, exist_ok=False)
        self.data = {'schema_version': 1, 'layer': 'silver_batch', 'city': city,
            'batch_id': batch_id, 'status': 'running', 'reconstructed': reconstructed,
            'started_at': datetime.now(UTC).isoformat(),
            'semantics': 'union_of_accepted_mentions_no_event_deduplication',
            'runs': [{'bronze_run_id': name, 'status': 'pending'} for name in bronze_ids]}
        self.save()

    def record(self, index, folder, reused=False):
        folder = folder.resolve()
        manifest = json.loads((folder / 'manifest.json').read_text())
        expected = self.data['runs'][index]['bronze_run_id']
        if manifest.get('city') != self.data['city'] or manifest.get('bronze_run_id') != expected:
            raise ValueError('Silver batch lineage mismatch')
        if manifest.get('status') not in {'complete', 'partial'}:
            raise ValueError('Silver must be finalized')
        self.data['runs'][index].update(status=manifest['status'], silver_run_id=folder.name,
            silver_manifest=str(folder / 'manifest.json'), mentions_jsonl=str(folder / 'mentions.jsonl'),
            silver_manifest_sha256=digest(folder / 'manifest.json'),
            mentions_sha256=digest(folder / 'mentions.jsonl'), reused=reused,
            n_mentions=manifest['n_mentions'], n_pages_processed=manifest['n_pages_processed'],
            n_pages_selected=manifest['n_pages_selected'],
            all_pages_processed=manifest['n_pages_processed'] == manifest['n_pages_selected'],
             outcome_counts=manifest.get('outcome_counts', {}),
             insufficient_evidence_reason_counts=manifest.get('insufficient_evidence_reason_counts', {}),
             silver_excluded_event_types=manifest.get('silver_excluded_event_types', []),
             excluded_event_type_counts=manifest.get('excluded_event_type_counts', {}))
        self.save()

    def save(self):
        runs = self.data['runs']
        self.data.update(n_selected_runs=len(runs),
            n_finalized_runs=sum('silver_manifest' in r for r in runs),
            n_partial_runs=sum(r['status'] == 'partial' for r in runs),
            n_mentions=sum(r.get('n_mentions', 0) for r in runs),
            outcome_counts=dict(sum((Counter(r.get('outcome_counts', {})) for r in runs), Counter())),
            insufficient_evidence_reason_counts=dict(sum((Counter(r.get('insufficient_evidence_reason_counts', {})) for r in runs), Counter())),
            excluded_event_type_counts=dict(sum((Counter(r.get('excluded_event_type_counts', {})) for r in runs), Counter())))
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(self.path)

    def finish(self, success):
        from .silver_summary import load_rows, publish
        rows, categories = [], set()
        for entry in self.data['runs']:
            if not entry.get('silver_manifest'):
                continue
            folder = Path(entry['silver_manifest']).parent
            rows.extend(load_rows(folder))
            config_file = folder / 'run.json'
            if config_file.is_file():
                config = json.loads(config_file.read_text())
                categories.update(Path(name).parts[0] for name in config.get('input_sha256', {})
                                  if name.endswith('/results.jsonl'))
        self.data['category_summary'] = publish(self.path.parent, rows, categories)
        self.data.update(status='complete' if success else 'partial', finished_at=datetime.now(UTC).isoformat())
        self.save()
        print(f'Silver batch manifest: {self.path}', flush=True)
        if success:
            command = ['uv', 'run', '--extra', 'observability', '-m',
                'pipelines.news_feed_aggregation.geocode_batch', '--city', self.data['city'],
                '--provider', 'google', '--silver-batch-manifest', str(self.path)]
            print('Next step (Google geocoding):', flush=True)
            print(shlex.join(command), flush=True)


def load_batch(path, city):
    batch = json.loads(path.read_text())
    if batch.get('layer') != 'silver_batch' or batch.get('city') != city or batch.get('status') != 'complete':
        raise ValueError('Expected complete Silver batch manifest for selected city')
    if not batch.get('runs'):
        raise ValueError('Silver batch is empty')
    result, seen, bronze_seen = [], set(), set()
    for entry in batch['runs']:
        manifest_path = Path(entry['silver_manifest'])
        mentions = manifest_path.with_name('mentions.jsonl')
        if digest(manifest_path) != entry['silver_manifest_sha256'] or digest(mentions) != entry['mentions_sha256']:
            raise ValueError('Pinned Silver files have changed')
        manifest = json.loads(manifest_path.read_text())
        folder = manifest_path.parent.resolve()
        if folder in seen or manifest['bronze_run_id'] in bronze_seen:
            raise ValueError('Duplicate Silver or Bronze in batch')
        if (manifest.get('city') != city or manifest.get('status') not in {'complete', 'partial'}
            or manifest['bronze_run_id'] != entry['bronze_run_id'] or folder.name != entry['silver_run_id']):
            raise ValueError('Invalid Silver batch lineage')
        seen.add(folder)
        bronze_seen.add(manifest['bronze_run_id'])
        result.append((folder, manifest))
    return result


def reconstruct(anchor, root, city):
    """Latest finalized snapshot per Bronze up to anchor with matching extraction configuration."""
    config = json.loads(anchor.with_name('run.json').read_text())
    last = json.loads(anchor.read_text())
    if last.get('city') != city:
        raise ValueError('Anchor city mismatch')
    cutoff = (timestamp(last['finished_at']), anchor.parent.name)
    keys = ['prompt_version', 'prompt_sha256', 'validation_version', 'model_requested',
            'comparison_id', 'model_variant', 'limit', 'enrich_pages', 'response_mode', 'silver_excluded_event_types']
    winners = {}
    for path in root.glob('*/manifest.json'):
        cfgpath = path.with_name('run.json')
        if not cfgpath.is_file():
            continue
        cfg = json.loads(cfgpath.read_text())
        manifest = json.loads(path.read_text())
        if manifest.get('city') != city or manifest.get('status') not in {'complete', 'partial'}:
            continue
        if any(cfg.get(k) != config.get(k) for k in keys):
            continue
        order = (timestamp(manifest['finished_at']), path.parent.name)
        if order > cutoff or not path.with_name('mentions.jsonl').is_file():
            continue
        bronze = manifest['bronze_run_id']
        if bronze not in winners or order > winners[bronze][0]:
            winners[bronze] = (order, path.parent)
    if not winners or anchor.parent.resolve() not in {folder.resolve() for _, folder in winners.values()}:
        raise ValueError('Anchor not in reconstructed batch')
    selected = sorted(winners.items(), key=lambda item: item[1][0])
    batch = BatchManifest(root, city, [bronze for bronze, _ in selected], reconstructed=True)
    for index, (_, (_, folder)) in enumerate(selected):
        batch.record(index, folder, reused=True)
    batch.data['reconstruction'] = {'through_manifest': str(anchor.resolve()),
        'policy': 'latest_per_bronze_matching_anchor_configuration_up_to_anchor'}
    batch.finish(True)
    return batch.path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-manifest', type=Path, required=True)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--silver-root', type=Path)
    args = parser.parse_args(argv)
    reconstruct(args.through_manifest.resolve(), args.silver_root or ROOT / 'data/news_feed_aggregation/silver' / args.city, args.city)


if __name__ == '__main__':
    main()
