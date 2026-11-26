"""Geocode the latest finalized Silver runs sequentially (12 by default)."""

import argparse
import asyncio
import json
import shlex
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from . import observability as obs
from .cities import CITIES, ROOT
from .geocode import geocode_mentions, load_silver_manifest
from .silver_batch_manifest import load_batch, digest


def select_runs(root, city, last=12, manifest_path=None, prompt_version=None):
    anchor = None
    if manifest_path:
        folder, manifest = load_silver_manifest(manifest_path, city)
        anchor = (datetime.fromisoformat(manifest["finished_at"].replace("Z", "+00:00")), folder.name)
    candidates = []
    for path in root.glob('*/manifest.json'):
        manifest = json.loads(path.read_text())
        if prompt_version:
            config_path = path.parent / 'run.json'
            if not config_path.is_file() or json.loads(config_path.read_text()).get('prompt_version') != prompt_version:
                continue
        if manifest.get('status') not in {'complete', 'partial'}:
            continue
        if not (path.parent / 'mentions.jsonl').is_file():
            continue
        if manifest.get('city', city) != city:
            raise ValueError(f'Silver city differs from --city: {path.parent.name}')
        finished = datetime.fromisoformat(manifest['finished_at'].replace('Z', '+00:00'))
        if finished.tzinfo is None:
            raise ValueError('Silver completion timestamp must include timezone')
        if anchor is None or (finished, path.parent.name) <= anchor:
            candidates.append((finished, path.parent.resolve(), manifest))
    if not candidates:
        raise ValueError(f'No finalized Silver with mentions.jsonl in {root}')
    # Select by completion time, then process the selected batch oldest first.
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return [(folder, manifest) for _, folder, manifest in candidates[-last:]]


async def process_runs(runs, out, city, force=False, provider="geoapify", boundaries=None, manifest_only=False, silver_batch_manifest=None, osm_index=None):
    if osm_index is not None:
        if provider != 'google':
            raise ValueError('--osm-index currently supports Google only')
        from .osm_prefilter import load_index
        load_index(str(osm_index.resolve()),city)
    out = out.resolve()
    batch_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    batch_dir = out.parent.parent / 'gold_batches' / city / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    batch_path = batch_dir / 'manifest.json'
    batch = {'schema_version': 1, 'layer': 'gold_batch', 'batch_id': batch_id,
             'city': city, 'provider': provider, 'status': 'running', 'force': force,
             'started_at': datetime.now(UTC).isoformat(),
             'semantics': 'union_of_mentions_no_event_deduplication',
             'runs': [{'silver_run_id': source.name, 'silver_manifest': str(source / 'manifest.json'),
                       'status': 'pending'} for source, _ in runs]}
    if silver_batch_manifest:
        batch['source_silver_batch'] = {'manifest': str(silver_batch_manifest.resolve()),
                                        'sha256': digest(silver_batch_manifest)}

    def save():
        counts = Counter()
        for entry in batch['runs']:
            counts.update(entry.get('counts', {}))
        batch['counts'] = dict(counts)
        batch['n_selected_runs'] = len(runs)
        batch['n_completed_runs'] = sum(r['status'] == 'complete' for r in batch['runs'])
        batch['n_processed_mentions'] = sum(counts.values())
        # Atomic checkpoints: readers never see a partially written manifest.
        temporary = batch_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(batch, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(batch_path)

    save()
    print(f'Gold batch manifest: {batch_path}', flush=True)
    for index, (source, manifest) in enumerate(runs, 1):
        print(f'Gold batch {index}/{len(runs)}: {source.name}', flush=True)
        result = {}
        entry = batch['runs'][index - 1]
        try:
            with obs.span('gold.geocode', metadata={'city': city, 'source_silver_run_id': source.name, 'gold_batch_id': batch_id}):
                code = await geocode_mentions(source, manifest, out, city, force=force,
                    provider=provider, boundaries=boundaries, result_out=result, reuse_only=manifest_only, osm_index=osm_index)
            gold = result['path']
            gold_manifest = result['manifest']
            entry.update(status=gold_manifest['status'], gold_run_id=gold.name,
                gold_manifest=str(gold / 'manifest.json'), places_jsonl=str(gold / 'places.jsonl'),
                reused=result['reused'], counts=gold_manifest.get('counts', {}),
                input=gold_manifest['input'])
        except BaseException as exc:
            entry.update(status='error', error_type=type(exc).__name__)
            if result.get('path'):
                entry['gold_run_id'] = result['path'].name
                entry['gold_directory'] = str(result['path'])
            batch.update(status='partial', finished_at=datetime.now(UTC).isoformat())
            save()
            print(f'Gold batch manifest: {batch_path}', flush=True)
            raise
        if code:
            batch.update(status='partial', finished_at=datetime.now(UTC).isoformat())
            save()
            print('GOLD BATCH STOPPED: partial Gold saved; fix the error and rerun the same command.')
            print(f'Gold batch manifest: {batch_path}', flush=True)
            return code
        save()
    batch.update(status='complete', finished_at=datetime.now(UTC).isoformat())
    save()
    print(f'GOLD BATCH DONE: Silver runs={len(runs)}')
    print(f'Gold batch manifest: {batch_path}', flush=True)
    if city == 'mexico_city' and batch['counts'].get('geocoded', 0):
        basemap = ROOT / 'data/news_feed_aggregation/maps/basemaps/geofabrik_interactive_cdmx_v2.json'
        map_out = out.parent.parent / 'maps' / city / f'{batch_id}_interactive_en'
        command = ['uv', 'run', '-m', 'pipelines.news_feed_aggregation.webapp.build_news_interactive',
                   '--city', city, '--batch-manifest', str(batch_path), '--basemap', str(basemap),
                   '--out', str(map_out)]
        if not basemap.is_file():
            print(f'Local basemap required: {basemap}', flush=True)
        print('Next step (interactive San Andreas map):', flush=True)
        print(shlex.join(command), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--last', type=int, help='Latest run count (default: 12)')
    parser.add_argument('--silver-root', type=Path)
    parser.add_argument('--silver-batch-manifest', type=Path, help='Use exact pinned Silver batch instead of latest runs')
    parser.add_argument('--silver-prompt-version', help='Only select Silver produced with this prompt version')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--boundaries', type=Path)
    parser.add_argument('--manifest', type=Path, help='Select latest runs up to this Silver manifest, inclusive')
    parser.add_argument('--provider', choices=['google', 'geoapify'], default='geoapify')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--osm-index', type=Path, help='Pinned local OSM SQLite index for Google pre-search')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--manifest-only', action='store_true', help='Group existing matching complete Gold runs without API calls')
    parser.add_argument('--dry-run', action='store_true', help='List selected Silver runs and count input mentions without API calls')
    args = parser.parse_args(argv)
    if args.last is not None and args.last < 1:
        parser.error('--last must be positive')
    if args.force and args.manifest_only:
        parser.error('--force and --manifest-only cannot be combined')
    if args.silver_batch_manifest and (args.silver_root or args.manifest or args.silver_prompt_version or args.last is not None):
        parser.error('--silver-batch-manifest cannot be combined with Silver selection options')
    base = ROOT / 'data/news_feed_aggregation'
    try:
        runs = (load_batch(args.silver_batch_manifest, args.city) if args.silver_batch_manifest else
            select_runs(args.silver_root or base / 'silver' / args.city, args.city, args.last or 12, args.manifest, args.silver_prompt_version))
        print(f'Selected {len(runs)} Silver runs for {args.city}')
        if args.dry_run:
            total_mentions = 0
            for source, manifest in runs:
                with (source / 'mentions.jsonl').open(encoding='utf-8') as mentions:
                    count = sum(1 for line in mentions if line.strip())
                total_mentions += count
                print(f'{source.name}  {manifest["status"]}  {count} mentions')
            print(f'Total Silver mentions selected for geocoding: {total_mentions}')
            print('Counts are input rows, not unique incidents, API calls, or successful matches.')
            return 0
        load_dotenv(args.env_file, override=False)
        obs.configure()
        try:
            return asyncio.run(process_runs(runs, args.out or base / 'gold' / args.city, args.city, args.force, args.provider, args.boundaries, args.manifest_only, args.silver_batch_manifest, args.osm_index))
        finally:
            obs.flush()
    except (ValueError, KeyError, OSError) as exc:
        # Do not expose request URLs, credentials or input contents in CLI errors.
        parser.exit(1, f'Gold batch failed ({type(exc).__name__}); check input manifests and geocoder configuration.\n')


if __name__ == '__main__':
    raise SystemExit(main())
