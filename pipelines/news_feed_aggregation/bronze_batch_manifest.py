"""Pinned handoff from weekly collection to Silver extraction."""
import hashlib
import json
import shlex
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()}


def find_matching(root, fingerprint):
    matches = []
    for path in root.glob('*/run.json'):
        manifest = path.with_name('manifest.json')
        if not manifest.is_file():
            continue
        cfg = json.loads(path.read_text())
        if cfg.get('collection_fingerprint') == fingerprint and json.loads(manifest.read_text()).get('status') == 'complete':
            matches.append((cfg['started_at'], path.parent.name, path.parent))
    return max(matches)[2] if matches else None


def publish(root, city, runs, since, end):
    now = datetime.now(UTC)
    folder = root.resolve().parent.parent / 'bronze_batches' / city / (now.strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8])
    folder.mkdir(parents=True)
    data = dict(layer='bronze_batch', city=city, status='complete', created_at=now.isoformat(),
                since=since.isoformat(), end_date=end.isoformat(), n_runs=len(runs),
                runs=[dict(bronze_run_id=r.name, path=str(r.resolve()), sha256=hashes(r)) for r in runs])
    path = folder / 'manifest.json'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(f'Bronze batch manifest: {path}', flush=True)
    print('Next step (Silver):', flush=True)
    print(shlex.join(['uv','run','--extra','observability','-m','pipelines.news_feed_aggregation.llm',
                     '--city',city,'--bronze-batch-manifest',str(path)]), flush=True)
    return path


def load_batch(path, city):
    data = json.loads(path.read_text())
    if data.get('layer') != 'bronze_batch' or data.get('status') != 'complete' or data.get('city') != city:
        raise ValueError('Expected complete Bronze batch for selected city')
    runs, seen = [], set()
    for entry in data.get('runs', []):
        folder = Path(entry['path']).resolve()
        if folder in seen or folder.name != entry['bronze_run_id'] or hashes(folder) != entry['sha256']:
            raise ValueError('Duplicate or changed pinned Bronze snapshot')
        cfg = json.loads((folder / 'run.json').read_text())
        manifest = json.loads((folder / 'manifest.json').read_text())
        if cfg.get('city') != city or manifest.get('status') != 'complete':
            raise ValueError('Invalid Bronze lineage')
        seen.add(folder)
        runs.append(folder)
    if not runs or len(runs) != data.get('n_runs'):
        raise ValueError('Empty or incomplete Bronze batch')
    return runs
