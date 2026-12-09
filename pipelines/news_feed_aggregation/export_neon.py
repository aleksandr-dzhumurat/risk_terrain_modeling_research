"""Export complete Neon Bronze runs and pin them for local Silver extraction."""
import argparse
import hashlib
import json
import re
import shlex
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from dotenv import dotenv_values

from .cities import CITIES, ROOT


def checked_path(value):
    parts = value.split('/')
    if any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', part) for part in parts):
        raise ValueError('Unsafe Neon artifact path')
    return Path(*parts)


def export_runs(conn, city, destination):
    """Read from one snapshot and publish only after all input checks succeed."""
    conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
    conn.execute('SET LOCAL statement_timeout = 30000')
    runs = conn.execute('''
        SELECT run_id FROM news_ops.runs
        WHERE city = %s AND layer = 'bronze' AND status = 'complete'
        ORDER BY finished_at, run_id
    ''', (city,)).fetchall()
    if not runs:
        raise ValueError('No complete Neon Bronze runs for this city')
    artifacts = defaultdict(list)
    for run_id, path, sha256, content in conn.execute('''
        SELECT a.run_id, a.path, a.sha256, a.content FROM bronze.artifacts a
        JOIN news_ops.runs r USING (city, run_id)
        WHERE r.city = %s AND r.layer = 'bronze' AND r.status = 'complete'
        ORDER BY a.run_id, a.path
    ''', (city,)):
        artifacts[run_id].append((path, sha256, content))
    publications = defaultdict(list)
    for run_id, query_id, rank, url, ingested_at, payload in conn.execute('''
        SELECT p.run_id, p.query_id, p.rank, p.source_url, p.ingested_at, p.payload
        FROM bronze.publications p
        JOIN news_ops.runs r USING (city, run_id)
        WHERE r.city = %s AND r.layer = 'bronze' AND r.status = 'complete'
        ORDER BY p.run_id, p.query_id, p.rank
    ''', (city,)):
        publications[run_id].append((query_id, rank, url, ingested_at, payload))

    now = datetime.now(UTC)
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / (now.strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid4().hex[:8])
    entries = []
    with TemporaryDirectory(dir=destination, prefix='.staging-') as temporary:
        staged = Path(temporary) / 'export'
        for (run_id,) in runs:
            relative = checked_path(run_id)
            if len(relative.parts) != 1:
                raise ValueError('Invalid Neon run ID')
            folder = staged / 'bronze' / city / relative
            folder.mkdir(parents=True)
            hashes = {}
            for path, expected, content in artifacts[run_id]:
                file = folder / checked_path(path)
                digest = hashlib.sha256(content).hexdigest()
                if digest != expected:
                    raise ValueError('Neon artifact checksum mismatch')
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open('xb') as stream:
                    stream.write(content)
                hashes[path] = digest

            config = json.loads((folder / 'run.json').read_bytes())
            manifest = json.loads((folder / 'manifest.json').read_bytes())
            if config.get('city') != city or manifest.get('status') != 'complete':
                raise ValueError('Invalid Neon Bronze run metadata')
            by_query = defaultdict(list)
            for query_id, rank, url, ingested_at, payload in publications[run_id]:
                if payload.get('url') != url:
                    raise ValueError('Neon publication URL differs from its payload')
                row = dict(query_id=query_id, rank=rank, result=payload)
                if ingested_at is not None:
                    row['ingested_at'] = ingested_at.astimezone(UTC).isoformat()
                by_query[query_id].append(row)
            occurrences = []
            generated = []
            for query in manifest['queries']:
                query_id = query['query_id']
                if query.get('status') != 'complete' or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', query_id):
                    raise ValueError('Invalid query in Neon Bronze run')
                path = f'{query_id}/results.jsonl'
                if path in hashes:
                    rows = [json.loads(line) for line in (folder / path).read_bytes().splitlines() if line.strip()]
                else:
                    # n8n stores publication payloads and raw responses but not results.jsonl.
                    rows = by_query[query_id]
                    content = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                                      for row in rows).encode('utf-8')
                    (folder / query_id).mkdir(exist_ok=True)
                    (folder / path).write_bytes(content)
                    hashes[path] = hashlib.sha256(content).hexdigest()
                    generated.append(path)
                if len(rows) != query['n_results']:
                    raise ValueError('Neon artifact row count differs from Bronze manifest')
                occurrences.extend((query_id, row['rank'], row['result']['url']) for row in rows)
            if sorted(occurrences) != sorted(row[:3] for row in publications[run_id]):
                raise ValueError('Neon Bronze artifacts differ from the publications table')
            entries.append(dict(bronze_run_id=run_id, path=str(final / folder.relative_to(staged)),
                                sha256=hashes, n_publications=len(occurrences), generated_results=generated))

        manifest = dict(layer='bronze_batch', city=city, status='complete', source='neon',
                        created_at=now.isoformat(), n_runs=len(entries), runs=entries,
                        n_publications=sum(len(rows) for rows in publications.values()),
                        n_distinct_source_urls=len({row[2] for rows in publications.values() for row in rows}))
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        staged.rename(final)
    return final / 'manifest.json', manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/news_feed_aggregation/neon_exports')
    args = parser.parse_args(argv)
    url = (dotenv_values(args.env_file).get('NEWS_DATABASE_URL') or '').strip()
    if not url:
        parser.error('Set NEWS_DATABASE_URL in the selected .env file')
    try:
        import psycopg
    except ImportError:
        parser.exit(1, 'Install the postgres extra: uv sync --extra postgres\n')
    try:
        with psycopg.connect(url, connect_timeout=15) as conn:
            path, manifest = export_runs(conn, args.city, args.out / args.city)
    except psycopg.Error as exc:
        parser.exit(1, f'Neon export failed ({type(exc).__name__}); check credentials and schema.\n')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        detail = str(exc) if type(exc) is ValueError else type(exc).__name__
        parser.exit(1, f'Neon export failed: {detail}\n')
    print(f"Exported {manifest['n_runs']} Bronze runs, {manifest['n_publications']} publication records, "
          f"{manifest['n_distinct_source_urls']} distinct source URLs.")
    print(f'Bronze batch manifest: {path}')
    print(shlex.join(['uv', 'run', '--extra', 'observability', '-m', 'pipelines.news_feed_aggregation.llm',
                      '--city', args.city, '--bronze-batch-manifest', str(path)]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
