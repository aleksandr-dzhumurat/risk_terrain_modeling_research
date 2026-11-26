"""Opt-in CKAN discovery and strict DataStore pagination."""

import json


def action(client, base, name, **params):
    if not base.startswith('https://'):
        raise ValueError('CKAN base must be HTTPS')
    response = client.get(f'{base.rstrip("/")}/api/3/action/{name}', params=params, timeout=(10, 60))
    response.raise_for_status()
    raw = response.content
    body = json.loads(raw)
    if body.get('success') is not True or not isinstance(body.get('result'), dict):
        raise ValueError(f'CKAN action failed: {name}')
    return body['result'], raw


def datastore(client, base, resource, size=1000):
    """Return complete pages ordered by snapshot-local integer _id, never a case ID."""
    offset, last, expected, schema = 0, None, None, None
    if size <= 0:
        raise ValueError('Page size must be positive')
    while True:
        page, _ = action(client, base, 'datastore_search', resource_id=resource,
                         sort='_id asc', offset=offset, limit=size, include_total='true')
        total, fields, rows = page['total'], page['fields'], page['records']
        if type(total) is not int or total < 0 or page.get('total_was_estimated') or page.get('records_truncated'):
            raise ValueError('DataStore did not return an exact untruncated result')
        columns = [f['id'] for f in fields]
        if '_id' not in columns or len(set(columns)) != len(columns):
            raise ValueError('DataStore needs a stable _id and unique fields')
        if expected is not None and (expected, schema) != (total, fields):
            raise ValueError('DataStore changed during pagination')
        expected, schema = total, fields
        if len(rows) != min(size, total - offset):
            raise ValueError('Truncated DataStore page; try a smaller page size')
        for row in rows:
            key = row['_id']
            if type(key) is not int or (last is not None and key <= last) or set(row) != set(columns):
                raise ValueError('Invalid, duplicate, or unordered DataStore row')
            last = key
        yield columns, rows
        offset += len(rows)
        if offset == total:
            return
