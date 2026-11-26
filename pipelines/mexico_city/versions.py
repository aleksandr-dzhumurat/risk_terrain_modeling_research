"""Immutable on-disk versions and checksum verification."""

import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path('data/mexico_city')


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', value):
        raise ValueError(f'Invalid version or resource identifier: {value!r}')
    return value


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


@contextmanager
def publish(path, kind, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    lock = path.with_name(f'.{path.name}.lock')
    lock.mkdir()
    try:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        with TemporaryDirectory(prefix=f'.{path.name}-', dir=path.parent) as tmp:
            stage = Path(tmp) / 'stage'
            stage.mkdir()
            yield stage
            files = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}
            if not files:
                raise ValueError('Refusing to publish an empty version')
            write_json(stage / 'manifest.json', dict(metadata, schema_version=1, kind=kind, version=path.name,
                                                     status='complete', files=files))
            stage.rename(path)
    finally:
        lock.rmdir()


def verify(path, kind=None):
    doc = read_json(path / 'manifest.json')
    if (doc.get('status'), doc.get('schema_version'), doc.get('version')) != ('complete', 1, path.name):
        raise ValueError(f'Not a complete pinned version: {path}')
    if kind is not None and doc['kind'] != kind:
        raise ValueError(f'Expected {kind}: {path}')
    actual = {p.relative_to(path).as_posix(): p for p in path.rglob('*') if p.is_file() and p != path / 'manifest.json'}
    if not actual or actual.keys() != doc['files'].keys() or any(
        p.is_symlink() or digest(p) != doc['files'][name] for name, p in actual.items()
    ):
        raise ValueError(f'Files or checksums do not match: {path}')
    return doc, digest(path / 'manifest.json')
