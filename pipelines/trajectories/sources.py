"""Bronze ingestion for Porto Taxi and Beijing T-Drive."""

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests


def _copy(stream, target: Path) -> None:
    with target.open("xb") as out:
        shutil.copyfileobj(stream, out, length=1024 * 1024)


def _porto_members(archive: ZipFile, dest: Path, *, allow_nested: bool) -> None:
    names = {"train.csv", "train.csv.zip"} if allow_nested else {"train.csv"}
    members = [i for i in archive.infolist() if not i.is_dir() and PurePosixPath(i.filename).name in names]
    if len(members) != 1:
        raise ValueError("Porto ZIP must contain exactly one train.csv or train.csv.zip")
    member = members[0]
    with archive.open(member) as stream:
        if PurePosixPath(member.filename).name == "train.csv":
            _copy(stream, dest / "train.csv")
        else:
            with tempfile.TemporaryFile(dir=dest) as nested:
                shutil.copyfileobj(stream, nested, length=1024 * 1024)
                with ZipFile(nested) as inner:
                    _porto_members(inner, dest, allow_nested=False)


def _taxi_file(name: str) -> bool:
    path = PurePosixPath(name)
    return path.suffix.lower() == ".txt" and path.stem.isascii() and path.stem.isdecimal()


def ingest(region: str, source: Path, dest: Path) -> None:
    """Copy source bytes, extracting only known files into fixed, flat output paths."""
    if region == "porto":
        if source.suffix.lower() == ".csv":
            with source.open("rb") as stream:
                _copy(stream, dest / "train.csv")
        else:
            with ZipFile(source) as archive:
                _porto_members(archive, dest, allow_nested=True)
    elif region == "beijing":
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                if path.is_file() and not path.is_symlink() and _taxi_file(path.name):
                    with path.open("rb") as stream:
                        _copy(stream, dest / f"{path.stem}.txt")
        else:
            with ZipFile(source) as archive:
                for member in archive.infolist():
                    if not member.is_dir() and _taxi_file(member.filename):
                        # Never let a ZIP member choose the output directory.
                        with archive.open(member) as stream:
                            _copy(stream, dest / f"{PurePosixPath(member.filename).stem}.txt")
    else:
        raise ValueError(f"unsupported region: {region}")
    if not any(p.is_file() and p.stat().st_size for p in dest.iterdir()):
        raise ValueError(f"no nonempty {region} data files found in {source.name}")


def download(url: str, dest: Path) -> None:
    """Stream a user-selected public HTTPS ZIP to a staging area, never to Bronze."""
    if urlsplit(url).scheme != "https":
        raise ValueError("--url requires an HTTPS URL to a source ZIP")
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with dest.open("xb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                out.write(chunk)
