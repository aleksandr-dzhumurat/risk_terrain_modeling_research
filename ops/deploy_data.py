"""Incremental VM data deploy, with Gold replaced by the active local snapshot only.

Other data retain rsync --update semantics. Gold is staged and verified before old
remote Gold (including its version history) is removed. Local versions are untouched.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import uuid

from pipelines.chicago.versions import hashes, validate_snapshot, validate_version


def remote_path(value):
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or p.parts[:2] != ('project', 'data'):
        raise ValueError('remote destination must be project/data or a subdirectory without ..')
    return str(p)


def gold_plan(source, destination):
    source = source.absolute()
    if not source.is_dir():
        raise ValueError(f'local data directory does not exist: {source}')
    if source.name == 'gold':
        if 'versions' in source.parts:
            raise ValueError('deploy the active Gold path, not its version-history directory')
        if PurePosixPath(destination).name != 'gold':
            raise ValueError('a Gold-only source requires a destination ending in /gold')
        candidates = [(source, str(PurePosixPath(destination).parent))]
    else:
        candidates = []
        for p in sorted(source.rglob('gold')):
            relative = p.relative_to(source)
            if any(part in ('versions', '.layer_builds', 'crimes_archive') for part in relative.parts):
                continue
            if p.is_dir():
                candidates.append((p, str(PurePosixPath(destination).joinpath(*relative.parts[:-1]))))
    plan = []
    for gold, parent in candidates:
        remote_path(parent)
        data = gold.resolve()
        snapshot = data.parent
        version = None
        if data.name == 'data' and (snapshot / 'manifest.json').is_file():
            m = validate_snapshot(snapshot)
            if m.get('layer') != 'gold':
                raise ValueError(f'Gold pointer resolves to a different layer: {gold}')
            version = validate_version(m['version'])
            if snapshot.name != version:
                raise ValueError('Gold version directory differs from manifest')
        plan.append({'local_gold': gold, 'data': data, 'snapshot': snapshot if version else None,
                     'version': version, 'parent': parent, 'expected': hashes(data)})
        if not plan[-1]['expected']:
            raise ValueError(f'local Gold is empty: {gold}')
    return plan


def install_gold(parent, stage_name, version, expected, allowed_root='project/data'):
    """Standalone installer sent over SSH; imports must remain local to this function."""
    import hashlib
    import os
    from pathlib import Path
    import re
    import shutil

    parent = Path(parent)
    allowed = Path(allowed_root).resolve()
    if not parent.resolve().is_relative_to(allowed):
        raise ValueError('Gold destination escapes project/data')
    if not re.fullmatch(r'\.deploy-gold-[a-f0-9]{32}', stage_name):
        raise ValueError('invalid upload directory')
    if version is not None and (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', version) or version in ('.', '..')):
        raise ValueError('invalid Gold version')
    stage = parent / stage_name
    if stage.is_symlink() or not (stage / 'data').is_dir() or (stage / 'data').is_symlink():
        raise ValueError('invalid staged Gold')
    actual = {}
    for p in sorted((stage / 'data').rglob('*')):
        if p.is_symlink():
            raise ValueError('staged Gold must contain real files, not symbolic links')
        if p.is_file():
            h = hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    h.update(block)
            actual[str(p.relative_to(stage / 'data'))] = h.hexdigest()
    if actual != expected:
        raise ValueError('staged Gold checksum mismatch; existing Gold not removed')
    versions = parent / 'versions'
    if versions.is_symlink():
        raise ValueError('refusing to traverse a symbolic versions directory')
    def remove(p):
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    # Delete only Gold paths, and never follow an old Gold symlink to arbitrary data.
    remove(parent / 'gold')
    remove(versions / 'gold')
    if version:
        (versions / 'gold').mkdir(parents=True, exist_ok=True)
        os.replace(stage, versions / 'gold' / version)
        (parent / 'gold').symlink_to(f'versions/gold/{version}/data', target_is_directory=True)
    else:
        os.replace(stage / 'data', parent / 'gold')
        shutil.rmtree(stage)
    print(f'Gold replaced: {parent}/gold; version={version or "unversioned"}; files={len(expected)}')


def deploy(source, destination, host, ssh, gold_only=False, dry_run=False):
    destination = remote_path(destination)
    if not re.fullmatch(r'[A-Za-z0-9_.@:-]+', host) or host.startswith('-'):
        raise ValueError('invalid remote host')
    source = source.absolute()
    plan = gold_plan(source, destination)  # Validate every snapshot before remote changes.
    if dry_run:
        print(json.dumps({'source': str(source), 'destination': destination, 'gold_only': gold_only,
            'gold': [{'path': p['parent']+'/gold', 'active_version': p['version'],
                      'files': len(p['expected']), 'remove_history': p['parent']+'/versions/gold'} for p in plan]}, indent=2))
        return
    ssh_args = shlex.split(ssh)
    if not ssh_args or Path(ssh_args[0]).name != 'ssh':
        raise ValueError('--ssh must be an ssh command')
    def remote(command, input=None):
        subprocess.run([*ssh_args, host, command], input=input, text=True, check=True)
    # Preserve newer VM-written training results. Gold, archives and incomplete builds
    # are intentionally excluded: active Gold is transferred separately below.
    if not gold_only and source.name != 'gold':
        remote(shlex.join(['mkdir', '-p', destination]))
        # Materialize directory pointers such as Silver when the VM still has a real
        # directory there; rsync -a cannot replace a nonempty directory with a symlink.
        subprocess.run(['rsync', '-av', '--update', '--copy-dirlinks', '--progress', '-e', ssh,
            '--exclude=gold', '--exclude=.layer_builds', '--exclude=.layers.lock',
            '--exclude=crimes_archive', str(source)+'/', f'{host}:{shlex.quote(destination)}/'], check=True)
    for item in plan:
        stage_name = '.deploy-gold-' + uuid.uuid4().hex
        stage = item['parent']+'/'+stage_name
        remote(shlex.join(['mkdir', '-p', stage+'/data']))
        if item['snapshot']:
            subprocess.run(['rsync', '-av', '--copy-links', '-e', ssh,
                str(item['snapshot'])+'/', f'{host}:{shlex.quote(stage)}/'], check=True)
        else:
            subprocess.run(['rsync', '-av', '--copy-links', '-e', ssh,
                str(item['data'])+'/', f'{host}:{shlex.quote(stage)}/data/'], check=True)
        # No --update for Gold: a newer remote mtime cannot preserve stale inputs.
        payload = json.dumps({'parent': item['parent'], 'stage_name': stage_name,
                              'version': item['version'], 'expected': item['expected']})
        code = inspect.getsource(install_gold) + '\nimport json, sys\ninstall_gold(**json.loads(sys.argv[1]))\n'
        remote(shlex.join(['python3', '-', payload]), input=code)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data')
    p.add_argument('--destination', default='project/data')
    p.add_argument('--host', required=True)
    p.add_argument('--ssh', default='ssh')
    p.add_argument('--gold-only', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    deploy(Path(args.source), args.destination, args.host, args.ssh, args.gold_only, args.dry_run)


if __name__ == '__main__':
    main()
