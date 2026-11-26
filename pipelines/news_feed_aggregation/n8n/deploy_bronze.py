"""Update and publish the existing Mexico City Bronze n8n workflow."""

import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def update_payload(export, current):
    if current.get('name') != export['name']:
        raise ValueError('The target is not the expected Mexico City Bronze workflow')
    existing = {node['name']: node for node in current['nodes']}
    nodes = []
    for template in export['nodes']:
        node = dict(template)
        deployed = existing.get(node['name'])
        if deployed and deployed['type'] == node['type']:
            node['id'] = deployed['id']
            if deployed.get('credentials'):
                node['credentials'] = deployed['credentials']
        required = {
            'n8n-nodes-base.postgres': 'postgres',
            'n8n-nodes-base.httpRequest': 'httpHeaderAuth',
        }.get(node['type'])
        if required and not node.get('credentials', {}).get(required, {}).get('id'):
            raise ValueError(f'Missing existing credential on {node["name"]}')
        nodes.append(node)
    return {
        'name': export['name'],
        'nodes': nodes,
        'connections': export['connections'],
        'settings': {**current.get('settings', {}), **export['settings']},
    }


def publish(call, export, version_name):
    current = call('GET')
    desired = update_payload(export, current)
    changed = any(current.get(key) != value for key, value in desired.items())
    saved = call('PUT', payload=desired) if changed else current
    version = saved.get('versionId')
    if not version:
        raise ValueError('n8n did not return the saved workflow version')
    if not saved.get('active') or saved.get('activeVersionId') != version:
        call('POST', '/activate', {'versionId': version, 'name': version_name})
    live = call('GET')
    if not live.get('active') or live.get('activeVersionId') != version:
        raise ValueError('Could not verify that the expected version is published in n8n')
    print(f'Published Bronze version: {version}')


def main():
    base = os.environ.get('N8N_URL', '').rstrip('/')
    workflow_id = os.environ.get('N8N_BRONZE_WORKFLOW_ID', '')
    key = os.environ.get('N8N_API_KEY', '')
    url = urlsplit(base)
    if (url.scheme != 'https' or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment
            or not re.fullmatch(r'[A-Za-z0-9_-]+', workflow_id) or not key):
        raise SystemExit('Set N8N_URL (HTTPS), N8N_BRONZE_WORKFLOW_ID and N8N_API_KEY')
    endpoint = f'{base}/api/v1/workflows/{workflow_id}'
    opener = build_opener(RejectRedirects())

    def call(method, suffix='', payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        request = Request(endpoint + suffix, method=method, data=body, headers={
            'X-N8N-API-KEY': key,
            'Accept': 'application/json',
            'Content-Type': 'application/json',
        })
        try:
            with opener.open(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(f'n8n {method} failed with HTTP {exc.code}') from None
        except (URLError, TimeoutError, json.JSONDecodeError):
            raise ValueError(f'n8n {method} failed or returned invalid JSON') from None

    export = json.loads(Path(__file__).with_name('bronze_mexico_city_daily.json').read_text())
    try:
        publish(call, export, os.environ.get('N8N_VERSION_NAME', 'Mexico City Bronze'))
    except (ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
