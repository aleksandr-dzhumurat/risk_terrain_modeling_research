"""Transfer a Mexico City atlas export and publish its HTML on the site VM."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory

from ..cities import ROOT

EXPORTS = ROOT / 'data/news_feed_aggregation/maps/mexico_city'
HOST = 'al_dzhumurat@35.212.232.34'
SITE = 'n8n/citycrimeradar-site'
EXPORT_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')
DATA_TAG = '<script id="news-data" type="application/json">'
DATA_SCRIPT = re.compile(rf'({re.escape(DATA_TAG)})(.*?)(</script>)', re.DOTALL)


def latest_export(directory):
    candidates = (
        page for page in directory.glob('*/index.html')
        if EXPORT_NAME.fullmatch(page.parent.name) and page.is_file()
    )
    for page in sorted(candidates, key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True):
        with page.open('rb') as html:
            if any(DATA_TAG.encode() in line for line in html):
                return page.parent
    raise ValueError(f'No interactive atlas exports found in {directory}')


def public_html(source):
    html = source.read_text(encoding='utf-8')
    match = DATA_SCRIPT.search(html)
    if match is None:
        raise ValueError('Expected an interactive atlas export with embedded news data')
    payload = json.loads(match[2])
    for field in ('source_manifest', 'source_manifest_sha256', 'basemap'):
        payload['summary'].pop(field, None)
    safe_data = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    return html[:match.start(2)] + safe_data + html[match.end(2):]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', help='Mexico City export directory name (default: latest interactive export)')
    parser.add_argument('--identity', type=Path, help='SSH private key')
    parser.add_argument('--known-hosts', type=Path, help='SSH known-hosts file with the verified VM key')
    parser.add_argument('--remote-rsync', default='.local/share/citycrimeradar-rsync/usr/bin/rsync',
                        help='Path to the rsync executable on the VM')
    args = parser.parse_args(argv)
    if args.input is not None and not EXPORT_NAME.fullmatch(args.input):
        parser.error('--input must be a single export directory name')
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10']
    if args.identity:
        ssh.extend(['-o', 'IdentitiesOnly=yes', '-i', str(args.identity.resolve())])
    if args.known_hosts:
        ssh.extend(['-o', f'UserKnownHostsFile={args.known_hosts.resolve()}'])

    try:
        source = EXPORTS / args.input if args.input is not None else latest_export(EXPORTS)
        print(f'Selected export: {source.name}', flush=True)
        with TemporaryDirectory() as tmp:
            page = Path(tmp) / 'index.html'
            page.write_text(public_html(source / 'index.html'), encoding='utf-8')
            stage = subprocess.check_output(
                [*ssh, HOST, f'test -w {SITE} && umask 077 && mkdir -p n8n/citycrimeradar-releases'
                 f' && mktemp -d n8n/citycrimeradar-releases/{source.name}.XXXXXXXX'],
                text=True,
            ).strip()
            if re.fullmatch(r'n8n/citycrimeradar-releases/[A-Za-z0-9_-]+\.[A-Za-z0-9]+', stage) is None:
                raise ValueError('Unexpected release path from the VM')
            rsync = ['rsync', '-rtz', '-e', shlex.join(ssh), '--rsync-path', shlex.quote(args.remote_rsync)]
            subprocess.run([*rsync, str(source) + '/', f'{HOST}:{stage}/export/'], check=True)
            subprocess.run([*rsync, str(page), f'{HOST}:{stage}/public.html'], check=True)
            publish_preview = (
                f'install -m 644 {stage}/export/link-preview.jpg {stage}/link-preview.jpg'
                f' && mv -f {stage}/link-preview.jpg {SITE}/link-preview.jpg && '
                if (source / 'link-preview.jpg').is_file() else ''
            )
            subprocess.run([*ssh, HOST, publish_preview
                            + f'chmod 644 {stage}/public.html && mv -f {stage}/public.html {SITE}/index.html'],
                           check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Deployment failed: {exc}\n')
    print(f'Release files: {HOST}:~/{stage}/export/')
    print('Published: https://citycrimeradar.online/')


if __name__ == '__main__':
    main()
