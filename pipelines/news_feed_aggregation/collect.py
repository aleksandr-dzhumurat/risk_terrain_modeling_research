"""Collect news searches into a new local Bronze run. No import-time I/O."""

from __future__ import annotations
from .cities import CITIES

import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

from . import brave_api

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = 'https://api.tavily.com/search'


def latest_complete_run(root):
    """Use recorded completion time, never directory mtime changed by copying files."""
    candidates = []
    if not root.exists():
        return None
    for folder in root.iterdir():
        manifest = folder / 'manifest.json'
        if not folder.is_dir() or not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('status') != 'complete':
                continue
            finished = datetime.fromisoformat(data['finished_at'].replace('Z', '+00:00'))
            if finished.tzinfo is None:
                raise ValueError('Completion timestamp needs a timezone')
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            # A broken completed manifest must not silently enable another paid run.
            raise ValueError(f'Invalid Bronze manifest: {manifest}') from exc
        candidates.append((finished.astimezone(UTC), folder))
    return max(candidates, key=lambda item: (item[0], item[1].name)) if candidates else None


def timestamp():
    return datetime.now(UTC).isoformat()


def requested_window(depth, end_date, timezone, now):
    if type(depth) is not int or depth < 1:
        raise ValueError('--depth must be a positive number of days')
    today = now.astimezone(ZoneInfo(timezone)).date()
    end = date.fromisoformat(end_date) if end_date else today
    if end_date and end.isoformat() != end_date:
        raise ValueError('--date must have format YYYY-MM-DD')
    if end > today:
        raise ValueError(f'Exclusive end date {end} is in the future in {timezone} (today is {today}).')
    start = end - timedelta(days=depth)
    return {'depth_days': depth, 'start_date': start.isoformat(), 'end_date': end.isoformat(),
            'timezone': timezone, 'interval': '[start_date, end_date)',
            'reference_utc': now.isoformat()}


def skip_matching_collection(root, fingerprint):
    for run in sorted(root.glob('*/run.json')):
        path = run.with_name('manifest.json')
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if manifest.get('status') != 'complete':
            continue
        spec = json.loads(run.read_text())
        stored = spec.get('collection_fingerprint')
        if stored is None:
            window = spec.get('requested_window', {})
            stored = {'city': spec.get('city'), 'start_date': window.get('start_date'),
                      'end_date': window.get('end_date'), 'config_sha256': spec.get('config_sha256'),
                      'query_ids': sorted(spec.get('query_ids', [])), 'max_results': spec.get('max_results')}
        if stored == fingerprint:
            print(f'SKIPPED: this period and query configuration are already collected: {path.parent}')
            return True
    return False


def write_json(path, value):
    # Each file is created once; existing runs are never overwritten.
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def read_config(path):
    raw = path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict) or not isinstance(config.get('city'), str) or not config['city'].strip():
        raise ValueError('Config needs a nonempty city')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', config['city']):
        raise ValueError('City must be a safe lowercase directory name')
    if config.get('language') is not None and not isinstance(config['language'], str):
        raise ValueError('Language must be a string or null')
    ZoneInfo(config['timezone'])
    queries = config.get('queries')
    if not isinstance(queries, list) or not queries:
        raise ValueError('Config needs a nonempty queries list')
    seen = set()
    for item in queries:
        if not isinstance(item, dict):
            raise ValueError('Every query must be an object')
        key = item.get('id')
        if not isinstance(key, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', key) or key in seen:
            raise ValueError('Query IDs must be unique safe lowercase names')
        if not isinstance(item.get('query'), str) or not item['query'].strip():
            raise ValueError('Every query needs nonempty text')
        seen.add(key)
    return config, raw


def fetch(session, payload, folder, *, attempts, timeout, provider='tavily'):
    """Persist every HTTP attempt before validation. Never persist auth headers."""
    for attempt in range(1, attempts + 1):
        prefix = f'attempt_{attempt:02d}'
        record = {'attempt': attempt, 'started_at': timestamp()}
        response = None
        try:
            if provider == 'brave':
                response = session.get(brave_api.ENDPOINT, params=payload, timeout=(10, timeout), allow_redirects=False)
            else:
                response = session.post(ENDPOINT, json=payload, timeout=(10, timeout), allow_redirects=False)
        except requests.RequestException as exc:
            # Exception strings can contain request details; retain only the type.
            record.update(error_type=type(exc).__name__, finished_at=timestamp())
            write_json(folder / f'{prefix}.json', record)
            if attempt == attempts:
                return None, {'error': 'transport_error', 'error_type': type(exc).__name__}
        else:
            body = response.content
            (folder / f'{prefix}.response.bin').write_bytes(body)
            record.update(status_code=response.status_code, finished_at=timestamp(),
                          response_sha256=hashlib.sha256(body).hexdigest(),
                          response_headers={k: response.headers[k] for k in
                                            ('Content-Type', 'Retry-After', 'X-Request-ID')
                                            if k in response.headers})
            write_json(folder / f'{prefix}.json', record)
            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError:
                    return None, {'error': 'invalid_json'}
                if (not isinstance(data, dict) or data.get('error') or data.get('detail')
                        or not isinstance(data.get('results'), list)
                        or any(not isinstance(r, dict) or not isinstance(r.get('url'), str)
                               or not r['url'].strip() for r in data['results'])):
                    return None, {'error': 'invalid_search_response'}
                return (brave_api.normalize_response(data) if provider == 'brave' else data), None
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                return None, {'error': 'http_error', 'status_code': response.status_code}
            if attempt == attempts:
                return None, {'error': 'http_error', 'status_code': response.status_code}
        delay = float(2 ** (attempt - 1))
        if response is not None:
            try:
                delay = max(delay, float(response.headers.get('Retry-After', '0')))
            except ValueError:
                pass
        time.sleep(min(delay, 60))
    raise AssertionError('unreachable')


def collect(args):
    now = datetime.now(UTC)
    config, raw_config = read_config(args.config)
    provider = getattr(args, 'provider', 'tavily')
    endpoint = brave_api.ENDPOINT if provider == 'brave' else ENDPOINT
    window = requested_window(getattr(args, 'depth', 7), getattr(args, 'date', None), config['timezone'], now)
    if args.query_id:
        requested = set(args.query_id)
        queries = [q for q in config['queries'] if q['id'] in requested]
        if requested != {q['id'] for q in queries}:
            raise ValueError('Unknown --query-id')
    else:
        queries = config['queries']
    fingerprint = {'city': config['city'], 'start_date': window['start_date'],
                   'end_date': window['end_date'], 'config_sha256': hashlib.sha256(raw_config).hexdigest(),
                   'query_ids': sorted(q['id'] for q in queries), 'max_results': args.max_results}
    # Keep existing Tavily snapshots reusable and give Brave its own collection identity.
    if provider == 'brave':
        fingerprint['provider'] = provider
    if skip_matching_collection(args.out, fingerprint):
        return 0
    if provider == 'brave':
        auth_headers = brave_api.auth_headers()
    else:
        api_key = os.environ.get('TAVILY_API_KEY', '').strip()
        if not api_key:
            raise ValueError('TAVILY_API_KEY is missing or empty. Set it in the environment '
                             'or in the repository .env file: TAVILY_API_KEY=your-key')
        auth_headers = {'Authorization': f'Bearer {api_key}'}
    now = datetime.now(UTC)
    run_id = now.strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    run = args.out / run_id
    run.mkdir(parents=True, exist_ok=False)
    (run / 'queries.config.json').write_bytes(raw_config)
    spec = dict(run_id=run_id, city=config['city'], started_at=now.isoformat(),
                config_sha256=hashlib.sha256(raw_config).hexdigest(), endpoint=endpoint, provider=provider,
                requested_window=window, collection_fingerprint=fingerprint,
                query_ids=[q['id'] for q in queries], max_results=args.max_results,
                attempts=args.attempts, timeout_seconds=args.timeout)
    write_json(run / 'run.json', spec)
    outcomes, unique = [], {}
    with requests.Session() as session:
        session.headers.update(auth_headers, **{'User-Agent': 'crime-data-order/news-bronze/0.1'})
        for query in queries:
            folder = run / query['id']
            folder.mkdir()
            payload = dict(query=query['query'], topic='news', start_date=window['start_date'], end_date=window['end_date'],
                           search_depth='basic', max_results=args.max_results,
                           include_answer=False, include_raw_content='text',
                           include_published_date=True, filter_by_published_date=True,
                           include_usage=True, auto_parameters=False)
            if config.get('language'):
                payload.update(language=config['language'], filter_by_language=True)
            if provider == 'brave':
                payload = brave_api.search_params(query['query'], config, window, args.max_results)
                request = {'method': 'GET', 'params': payload}
            else:
                request = {'body': payload}
            write_json(folder / 'request.json', {'endpoint': endpoint, **request, 'created_at': timestamp()})
            data, error = fetch(session, payload, folder, attempts=args.attempts, timeout=args.timeout,
                                provider=provider)
            if error:
                result = dict(query_id=query['id'], status='error', **error)
            else:
                ingested_at = timestamp()
                usage = data.get('usage') or {}
                credits = usage.get('credits') if isinstance(usage, dict) else None
                if isinstance(credits, bool) or not isinstance(credits, (int, float)):
                    credits = None
                result = dict(query_id=query['id'], status='complete',
                              n_results=len(data['results']), reported_credits=credits,
                              provider_request_id=data.get('request_id'))
                with (folder / 'results.jsonl').open('x', encoding='utf-8') as f:
                    for rank, item in enumerate(data['results'], 1):
                        # Preserve every result occurrence and its original provider fields.
                        row = {'run_id': run_id, 'query_id': query['id'], 'rank': rank,
                               'ingested_at': ingested_at, 'result': item}
                        if provider == 'brave':
                            row['provider'] = provider
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        url = item['url']
                        article = unique.setdefault(url, {'url': url, 'references': []})
                        article['references'].append({'query_id': query['id'], 'rank': rank})
            write_json(folder / 'outcome.json', result)
            outcomes.append(result)
            print(f'{query["id"]}: {result["status"]}', flush=True)
            # Invalid credentials or exhausted quota should not trigger more paid calls.
            if error and error.get('status_code') in (401, 403, 432, 433):
                break
    with (run / 'url_index.jsonl').open('x', encoding='utf-8') as f:
        for article in unique.values():
            f.write(json.dumps(article, ensure_ascii=False) + '\n')
    complete = len(outcomes) == len(queries) and all(r['status'] == 'complete' for r in outcomes)
    write_json(run / 'manifest.json', dict(
        status='complete' if complete else 'partial', finished_at=timestamp(),
        run_id=run_id, provider=provider, queries=outcomes, n_unique_urls=len(unique),
        not_attempted=[q['id'] for q in queries if q['id'] not in {r['query_id'] for r in outcomes}],
        reported_success_credits=sum(r.get('reported_credits') or 0 for r in outcomes),
        unknown_usage_queries=[r['query_id'] for r in outcomes if r.get('reported_credits') is None],
        usage_note='Successful responses only; timed-out/retried requests may also be billed.'))
    print(f'Output: {run}')
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--provider', choices=('tavily', 'brave'), default='tavily')
    parser.add_argument('--depth', type=int, default=7, help='Number of days before --date (default: 7)')
    parser.add_argument('--date', help='Exclusive end date YYYY-MM-DD (default: today in city timezone)')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env',
                        help='Optional dotenv file; exported environment variables take precedence')
    parser.add_argument('--out', type=Path, help='Default: data/news_feed_aggregation/bronze/<config city>')
    parser.add_argument('--query-id', action='append', help='Run only this query ID; repeatable')
    parser.add_argument('--max-results', type=int, choices=range(1, 21), default=20)
    parser.add_argument('--attempts', type=int, choices=range(1, 4), default=3)
    parser.add_argument('--timeout', type=int, default=90, help='Read timeout in seconds')
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    try:
        load_dotenv(args.env_file, override=False)
        args.config = args.config or Path(__file__).with_name(CITIES[args.city or 'mexico_city']['queries_file'])
        config, _ = read_config(args.config)
        if args.city and config['city'] != args.city:
            raise ValueError('--city conflicts with query config city')
        requested_window(args.depth, args.date, config['timezone'], datetime.now(UTC))
        if args.out is None:
            args.out = ROOT / 'data/news_feed_aggregation/bronze' / config['city']
        # One local collector at a time; concurrent invocations cannot both pass the gate.
        args.out.mkdir(parents=True, exist_ok=True)
        lock = args.out / '.collect.lock'
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise ValueError(f'Collector lock exists: {lock}. Check for a running collector; '
                             'remove the lock manually only if its process has stopped.') from None
        try:
            with os.fdopen(fd, 'w') as handle:
                handle.write(f'{os.getpid()}\n')
            return collect(args)
        finally:
            lock.unlink(missing_ok=True)
    except ValueError as exc:
        print(f'Collection stopped: {exc}', file=sys.stderr)
        return 1
    except KeyError as exc:
        print(f'Collection stopped: missing config field {exc}.', file=sys.stderr)
        return 1
    except OSError as exc:
        print(f'Collection stopped: cannot access a config or output file '
              f'({type(exc).__name__}, errno={exc.errno}). Check paths and permissions.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
