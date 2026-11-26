"""Local or opt-in full resource ingestion; lossless raw files plus parse diagnostics."""

import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from .ckan import action, datastore
from .versions import digest, identifier, publish, write_json


def canonical(resources):
    ids = [identifier(r['id']) for r in resources]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate resource ID')
    crime = [r for r in resources if r['role'] == 'crime']
    modes = {r['representation'] for r in crime}
    if modes == {'annual'}:
        years = [r['year'] for r in crime]
        if any(type(y) is not int or not 2016 <= y <= 2100 for y in years) or len(set(years)) != len(years):
            raise ValueError('Annual FGJ resources must declare distinct coverage years')
    elif modes != {'cumulative'} or len(crime) != 1:
        raise ValueError('Choose annual resources OR one cumulative resource, not both')
    return crime


def download(client, url, target, attempts=3):
    if not url.startswith('https://'):
        raise ValueError('Data URLs must be HTTPS')
    part = target.with_name(target.name + '.part')
    for attempt in range(attempts):
        try:
            with client.get(url, stream=True, timeout=(10, 90), headers={'Accept-Encoding': 'identity'}) as res:
                res.raise_for_status()
                if res.status_code != 200 or not res.url.startswith('https://'):
                    raise ValueError('Expected a complete HTTPS response, not a range or insecure redirect')
                with part.open('wb') as out:
                    for chunk in res.iter_content(1 << 20):
                        out.write(chunk)
                n = part.stat().st_size
                if res.headers.get('Content-Encoding', 'identity') == 'identity' and 'Content-Length' in res.headers:
                    if n != int(res.headers['Content-Length']):
                        raise IOError('Incomplete HTTP body')
                if not n:
                    raise ValueError('Empty HTTP resource')
                result = dict(url=res.url, bytes=n, etag=res.headers.get('ETag'),
                              last_modified=res.headers.get('Last-Modified'))
            part.rename(target)
            return result
        except (requests.RequestException, OSError) as exc:
            if isinstance(exc, requests.HTTPError) and exc.response.status_code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)
        finally:
            part.unlink(missing_ok=True)


def parse_csv(raw, target, *, encoding, delimiter):
    """Logical row offsets include malformed records; raw is preserved verbatim beside Parquet."""
    with raw.open(encoding=encoding, newline='') as src, target.with_suffix('.errors.jsonl').open('w') as errors:
        reader = csv.reader(src, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(not h.strip() or h.startswith('_cdmx_') for h in header):
            raise ValueError('Invalid, duplicate, or reserved CSV header')
        schema = pa.schema([(c, pa.string()) for c in header] + [('_cdmx_row', pa.int64()), ('_cdmx_hash', pa.string())])
        batch, n, bad, fatal = [], 0, 0, False
        with pq.ParquetWriter(target, schema, compression='zstd') as writer:
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except (csv.Error, UnicodeError) as exc:
                    n += 1
                    bad += 1
                    errors.write(json.dumps(dict(row=n, line=reader.line_num, error=str(exc))) + '\n')
                    fatal = True  # no safe resynchronization after a malformed quoted record
                    break
                n += 1
                if len(row) != len(header):
                    bad += 1
                    errors.write(json.dumps(dict(row=n, line=reader.line_num, fields=len(row), expected=len(header))) + '\n')
                    continue
                value_hash = hashlib.sha256(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
                batch.append(dict(zip(header, row), _cdmx_row=n, _cdmx_hash=value_hash))
                if len(batch) >= 10_000:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    return dict(header=header, schema_sha256=hashlib.sha256(json.dumps(header, ensure_ascii=False).encode()).hexdigest(),
                attempted=n, parsed=n-bad, malformed=bad, fatal=fatal, encoding=encoding, delimiter=delimiter)


def multiset(path, fields):
    out = Counter()
    for batch in pq.ParquetFile(path).iter_batches(columns=fields):
        out.update(tuple(row[f] for f in fields) for row in batch.to_pylist())
    return out


def bronze(spec, target, *, base=Path('.'), allow_download=False, client=None):
    resources = spec['resources']
    canonical(resources)
    for r in resources:
        if r['role'] not in {'crime', 'comparison', 'boundaries', 'dictionary', 'catalog'}:
            raise ValueError(f'Unknown resource role: {r["role"]}')
        if sum(key in r for key in ('path', 'url', 'datastore')) != 1:
            raise ValueError('Each resource needs exactly one path, url, or datastore description')
        if ('url' in r or 'datastore' in r or 'ckan' in r) and not allow_download:
            raise ValueError('Network access is off; explicitly authorize with --allow-download')
        if 'url' in r and not (r.get('sha256') or r.get('ckan')):
            raise ValueError('Pin remote CSV/ancillary resources by SHA-256 or CKAN metadata')
    meta = {'resources': [], 'created_utc': datetime.now(UTC).isoformat()}
    with publish(target, 'bronze', meta) as out:
        with (requests.Session() if client is None else nullcontext(client)) as http:
            for r in resources:
                folder = out / r['id']
                folder.mkdir()
                raw = folder / 'source'
                info = dict(r)
                ckan = r.get('ckan') or r.get('datastore')
                if ckan:
                    before, bytes_before = action(http, ckan['base'], 'resource_show', id=r['id'])
                    (folder / 'metadata.before.json').write_bytes(bytes_before)
                    if 'url' in r and before.get('url') != r['url']:
                        raise ValueError('CKAN resource URL differs from the plan')
                if 'path' in r:
                    shutil.copyfile(base / r['path'], raw)
                elif 'url' in r:
                    info['http'] = download(http, r['url'], raw)
                else:
                    with raw.open('w', encoding='utf-8', newline='') as f, (folder / 'records.jsonl').open('w', encoding='utf-8') as original:
                        writer = csv.writer(f)
                        for i, (columns, rows) in enumerate(datastore(http, ckan['base'], r['id'], ckan.get('page_size', 1000))):
                            if i == 0:
                                writer.writerow(columns)
                            for row in rows:
                                original.write(json.dumps(row, ensure_ascii=False) + '\n')
                                writer.writerow([json.dumps(row[c], ensure_ascii=False) if isinstance(row[c], (dict, list)) else row[c] for c in columns])
                if ckan:
                    after, bytes_after = action(http, ckan['base'], 'resource_show', id=r['id'])
                    (folder / 'metadata.after.json').write_bytes(bytes_after)
                    if before != after:
                        raise ValueError('Resource metadata changed during ingestion')
                info.update(bytes=raw.stat().st_size, content_sha256=digest(raw))
                if r.get('sha256') and r['sha256'] != info['content_sha256']:
                    raise ValueError(f'Resource checksum mismatch: {r["id"]}')
                if r['role'] in {'crime', 'comparison'}:
                    info['parse'] = parse_csv(raw, folder / 'records.parquet', encoding=r.get('encoding', 'utf-8-sig'),
                                              delimiter=r.get('delimiter', ','))
                    if 'expected_rows' in r and info['parse']['parsed'] != r['expected_rows']:
                        info['parse']['expected_rows_mismatch'] = True
                meta['resources'].append(info)
        write_json(out / 'source_plan.json', spec)
