"""Initialize Neon/Postgres and transactionally import immutable local snapshots."""
import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from collections import defaultdict
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from .cities import ROOT, CITIES
from .taxonomy import canonical_event_type


def bronze_identity(config):
    """Compare request parameters, excluding generated IDs and execution times."""
    normalized = dict(config)
    for key in ['run_id', 'started_at', 'collection_fingerprint']:
        normalized.pop(key, None)
    window = dict(normalized.get('requested_window', {}))
    # Legacy relative-week runs represent the same calendar-date search window.
    if window.get('time_range') == 'week':
        timezone = ZoneInfo(window.get('timezone', 'UTC'))
        start = parse_timestamp(window.get('nominal_start_utc'))
        end = parse_timestamp(window.get('reference_utc'))
        if start is None or end is None:
            raise ValueError('Invalid legacy Bronze window')
        window['start_date'] = start.astimezone(timezone).date().isoformat()
        window['end_date'] = end.astimezone(timezone).date().isoformat()
        window.pop('nominal_start_utc', None)
    window.pop('reference_utc', None)
    normalized['requested_window'] = window
    normalized['query_ids'] = sorted(normalized.get('query_ids', []))
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def import_plan(city, base=None):
    base = base or ROOT / 'data/news_feed_aggregation'
    winners, skipped = {}, []
    for path in sorted((base/'bronze'/city).glob('*/run.json')):
        manifest_path = path.with_name('manifest.json')
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('status') not in {'complete','partial'}:
            continue
        config = json.loads(path.read_text())
        if config.get('city') != city:
            raise ValueError('Bronze city mismatch')
        identity = bronze_identity(config)
        # Use timestamp embedded in run.json, never filesystem mtime.
        started = parse_timestamp(config.get('started_at'))
        if started is None:
            raise ValueError('Missing Bronze start timestamp')
        rank = (started, path.parent.name)
        if identity not in winners or rank > winners[identity][0]:
            if identity in winners:
                skipped.append(('bronze', winners[identity][1], 'duplicate parameters'))
            winners[identity] = (rank,path.parent)
        else:
            skipped.append(('bronze',path.parent,'duplicate parameters'))
    plan = [('bronze', item[1]) for item in sorted(winners.values())]
    selected = {p.name for _,p in plan}
    for layer in ['silver','gold']:
        next_selected = set()
        for path in sorted((base/layer/city).glob('*/manifest.json')):
            manifest = json.loads(path.read_text())
            if manifest.get('status') not in {'complete','partial'}:
                continue
            config = json.loads(path.with_name('run.json').read_text())
            source = (config.get('bronze_run_id') or manifest.get('bronze_run_id')) if layer == 'silver' else manifest['input']['source_run']
            if source not in selected:
                skipped.append((layer,path.parent,'source snapshot excluded'))
                continue
            plan.append((layer,path.parent))
            next_selected.add(path.parent.name)
        selected = next_selected
    return plan,skipped


def parse_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (ValueError, TypeError, OverflowError):
            return None
    return parsed.astimezone(UTC) if parsed.tzinfo else None


def publication_rows(path, manifest):
    for results in sorted(path.glob('*/results.jsonl')):
        received = None
        for attempt in sorted(results.parent.glob('attempt_*.json')):
            data = json.loads(attempt.read_text())
            if data.get('status_code') == 200:
                received = parse_timestamp(data.get('finished_at'))
                if received:
                    break
        for line in results.read_text().splitlines():
            if not line.strip():
                continue
            occurrence = json.loads(line)
            item = occurrence['result']
            url = item['url']
            split = urlsplit(url)
            if split.scheme not in {'http', 'https'} or not split.hostname:
                raise ValueError('Invalid publication source URL')
            domain = split.hostname.lower().removeprefix('www.')
            recorded = parse_timestamp(occurrence.get('ingested_at'))
            ingested = recorded or received or parse_timestamp(manifest.get('finished_at'))
            if ingested is None:
                raise ValueError('No valid ingestion timestamp')
            name = item.get('source_name') or item.get('publisher')
            name = name.strip() if isinstance(name, str) and name.strip() else None
            raw = item.get('published_date')
            yield (occurrence.get('query_id', results.parent.name), occurrence['rank'], url, domain,
                   name, parse_timestamp(raw), raw if isinstance(raw,str) else None, ingested,
                   'recorded' if recorded else ('response_finished_at' if received else 'run_finished_at'), item)


def import_publications(conn, city, path, manifest):
    from psycopg.types.json import Jsonb
    for row in publication_rows(path, manifest):
        conn.execute('''insert into bronze.publications
            (city,run_id,query_id,rank,source_url,source_domain,source_name,published_at,
             published_at_raw,ingested_at,ingested_at_basis,payload)
            values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing''',
            (city,path.name,*row[:-1],Jsonb(row[-1])))


def load_latest_bronze(city):
    """Read one complete run and its publications in a single Postgres snapshot."""
    from .extract import parse_bronze_pages

    url = os.environ.get('NEWS_DATABASE_URL', '').strip()
    if not url:
        raise ValueError('Set NEWS_DATABASE_URL to read Bronze from Postgres')
    try:
        import psycopg
    except ImportError:
        raise ValueError('Install the postgres extra to read Bronze from Postgres') from None
    try:
        with psycopg.connect(url, connect_timeout=15, autocommit=True) as conn:
            rows = conn.execute("""
                with latest as (
                    select city, run_id, manifest, config
                    from news_ops.runs
                    where city = %s and layer = 'bronze' and status = 'complete'
                    order by finished_at desc, run_id desc
                    limit 1
                )
                select r.run_id, r.manifest, r.config, p.query_id, p.rank, p.payload
                from latest r
                left join bronze.publications p using (city, run_id)
                order by p.query_id, p.rank
            """, (city,)).fetchall()
    except psycopg.Error as exc:
        raise ValueError(f'Could not read Bronze from Postgres ({type(exc).__name__})') from None
    if not rows:
        raise ValueError(f'No complete Bronze run found in Postgres for {city}')
    run_id, manifest, config = rows[0][:3]

    def json_bytes(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')

    results = defaultdict(list)
    for _, _, _, query_id, rank, payload in rows:
        if query_id is not None:
            results[query_id].append(json_bytes({'rank': rank, 'result': payload}))
    files = {'manifest.json': json_bytes(manifest), 'run.json': json_bytes(config)}
    query_files = {}
    for query in manifest['queries']:
        query_id = query['query_id']
        occurrences = results.pop(query_id, [])
        if len(occurrences) != query['n_results']:
            raise ValueError('Postgres publication counts differ from the Bronze manifest')
        query_files[f'{query_id}/results.jsonl'] = b'\n'.join(occurrences)
    if results:
        raise ValueError('Postgres contains publications outside the Bronze manifest')
    reference = config.get('started_at') or manifest.get('finished_at')
    return parse_bronze_pages(Path('postgres', city, run_id), manifest, files, reference, query_files.__getitem__)


def snapshot(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest.get('status') not in {'complete', 'partial'}:
        raise ValueError('Only finalized snapshots can be imported')
    config = json.loads((path / 'run.json').read_text())
    files = []
    for file in sorted(path.rglob('*')):
        if file.is_symlink():
            raise ValueError('Snapshot symlinks are not supported')
        if file.is_file():
            raw = file.read_bytes()
            files.append((file.relative_to(path).as_posix(), hashlib.sha256(raw).hexdigest(), raw))
    digest = hashlib.sha256(json.dumps([(p, h) for p, h, _ in files]).encode()).hexdigest()
    return manifest, config, files, digest


def import_run(conn, city, layer, path):
    from psycopg.types.json import Jsonb
    manifest, config, files, digest = snapshot(path)
    if config.get('city', manifest.get('city', city)) != city:
        raise ValueError('Snapshot belongs to a different city')
    source = None
    if layer == 'silver':
        source = config.get('bronze_run_id') or manifest.get('bronze_run_id')
    if layer == 'gold':
        source = manifest['input']['source_run']
    with conn.transaction():
        inserted = conn.execute('''insert into news_ops.runs
            (city,layer,run_id,status,finished_at,manifest,config,snapshot_sha256)
            values (%s,%s,%s,%s,%s,%s,%s,%s) on conflict do nothing returning run_id''',
            (city, layer, path.name, manifest['status'], manifest['finished_at'], Jsonb(manifest), Jsonb(config), digest)).fetchone()
        if not inserted:
            existing = conn.execute('select snapshot_sha256 from news_ops.runs where city=%s and layer=%s and run_id=%s',
                                    (city, layer, path.name)).fetchone()
            if existing[0] != digest:
                raise ValueError('Previously imported snapshot has changed; refusing overwrite')
            if layer == 'bronze':
                import_publications(conn, city, path, manifest)
            return False
        if source:
            source_layer = 'bronze' if layer == 'silver' else 'silver'
            conn.execute('insert into news_ops.lineage values (%s,%s,%s,%s,%s)', (city, layer, path.name, source_layer, source))
        elif layer != 'bronze':
            raise ValueError('Missing source lineage')
        for relative, sha, raw in files:
            if layer == 'bronze':
                conn.execute('insert into bronze.artifacts(city,run_id,path,sha256,content) values (%s,%s,%s,%s,%s)',
                             (city, path.name, relative, sha, raw))
            else:
                conn.execute('insert into news_ops.artifacts values (%s,%s,%s,%s,%s,%s)',
                             (city, layer, path.name, relative, sha, raw))
        if layer == 'bronze':
            import_publications(conn, city, path, manifest)
        if layer in {'silver', 'gold'}:
            name = 'mentions.jsonl' if layer == 'silver' else 'places.jsonl'
            rows = [json.loads(line) for line in (path / name).read_text().splitlines() if line.strip()]
            for index, row in enumerate(rows):
                row = dict(row,event_type=canonical_event_type(row.get('event_type')))
                if layer == 'silver':
                    conn.execute('''insert into silver.mentions(city,run_id,row_index,page_id,event_type,event_date,payload)
                        values (%s,%s,%s,%s,%s,%s,%s)''', (city,path.name,index,row.get('page_id'),row.get('event_type'),row.get('event_date'),Jsonb(row)))
                else:
                    source_index = row['source_row_index']
                    if not conn.execute('select 1 from silver.mentions where city=%s and run_id=%s and row_index=%s',
                                        (city,source,source_index)).fetchone():
                        raise ValueError('Gold source mention is missing')
                    conn.execute('''insert into gold.places(city,run_id,row_index,source_row_index,status,payload)
                        values (%s,%s,%s,%s,%s,%s)''', (city,path.name,index,source_index,row['status'],Jsonb(row)))
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['init', 'check', 'import-local'])
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--dry-run', action='store_true', help='Preview import-local deduplication without database access')
    args = parser.parse_args(argv)
    if args.dry_run and args.command != 'import-local':
        parser.error('--dry-run requires import-local')
    plan = None
    if args.command == 'import-local':
        try:
            plan, skipped = import_plan(args.city)
            for layer,path,reason in skipped:
                print(f'SKIPPED {layer}/{path.name}: {reason}')
            if args.dry_run:
                for layer,path in plan:
                    print(f'IMPORT {layer}/{path.name}')
                return 0
        except (ValueError,OSError,KeyError) as exc:
            parser.exit(1,f'Import planning failed ({type(exc).__name__}); check local run metadata.\n')
    load_dotenv(args.env_file, override=False)
    url = os.environ.get('NEWS_DATABASE_URL', '').strip()
    if not url:
        parser.exit(1, 'Set NEWS_DATABASE_URL in .env (Neon connection string with TLS).\n')
    try:
        import psycopg
        from psycopg.types.json import Jsonb
    except ImportError:
        parser.exit(1, 'Install the postgres extra: uv sync --extra postgres\n')
    try:
        with psycopg.connect(url, connect_timeout=15, autocommit=True) as conn:
            if args.command == 'init':
                with conn.transaction():
                    for migration in sorted(Path(__file__).with_name('sql').glob('*.sql')):
                        conn.execute(migration.read_text())
                    for city, config in CITIES.items():
                        conn.execute('''insert into news_ref.city_config(city,config) values (%s,%s)
                            on conflict(city) do update set config=excluded.config,updated_at=now()''', (city,Jsonb(config)))
                print('Initialized news schemas and city profiles.')
            elif args.command == 'check':
                conn.execute('select 1 from news_ops.runs limit 1')
                print('PostgreSQL connection and schema: OK')
            else:
                for layer,path in plan:
                    added = import_run(conn,args.city,layer,path)
                    print(f'{layer}/{path.name}: {"imported" if added else "already imported"}')
        return 0
    except (psycopg.Error, OSError, ValueError, KeyError) as exc:
        # Driver errors may contain credentials, SQL parameters, article text or URLs.
        parser.exit(1, f'PostgreSQL operation failed ({type(exc).__name__}); check credentials, schema and source lineage.\n')


if __name__ == '__main__':
    raise SystemExit(main())
