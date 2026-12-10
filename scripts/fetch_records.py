"""Bring the raw records of the runs into place: read the archives, check them, and unpack them.

The records are the original archives written by the Colab runs: one zip per run, or one per part for
the runs that were split into parts. data/records_manifest.json lists each archive with its size and
SHA-256. An archive whose size or checksum differs is refused and nothing of it is unpacked.

    python scripts/fetch_records.py --source /path/to/a/folder/with/the/zips
    python scripts/fetch_records.py --source https://a.base/address --runs rq3-confirm-v1 confirmation-v4

The archives are not part of the repository. `--source` names the folder or the base URL that holds
them; without it the `source` of the manifest is used, when it has one.

Archives are saved and unpacked under archive/study/, in the layout the runs were collected in.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "records_manifest.json"


class WrongFile(Exception):
    """An archive is not the one the manifest describes, or would write outside its folder."""


class NotFetched(Exception):
    """An archive could not be read from the source, or a run was asked for that the manifest does not list."""


TIMEOUT = 60        # Seconds without a byte from the server before a download is given up.


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def download(source, name, destination):
    """Copy from a folder, or download from a base URL, to a temporary file beside the destination."""
    partial = destination.with_name(destination.name + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    address = f"{source.rstrip('/')}/{name}" if "://" in source else str(Path(source) / name)
    try:
        if "://" in source:
            with urllib.request.urlopen(address, timeout=TIMEOUT) as response, open(partial, "wb") as out:
                shutil.copyfileobj(response, out)
        else:
            shutil.copyfile(address, partial)
    except OSError as error:                         # Not found, refused, timed out, or the connection broke.
        partial.unlink(missing_ok=True)
        raise NotFetched(f"{name}: could not be read from {address} ({error})") from error
    return partial


def members(archive, target):
    """The files of an archive with the place each one is written to; refuses a path outside the target."""
    pairs = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            place = (target / info.filename).resolve()
            if target.resolve() not in place.parents:
                raise WrongFile(f"{archive.name}: member {info.filename!r} would be written outside {target}")
            pairs.append((info, place))
    return pairs


def unpacked(archive, target):
    return all(place.is_file() and place.stat().st_size == info.file_size for info, place in members(archive, target))


def unpack(archive, target):
    pairs = members(archive, target)                 # checks every path before anything is written
    with zipfile.ZipFile(archive) as z:
        for info, place in pairs:
            place.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(place, "wb") as out:
                shutil.copyfileobj(src, out)


def source_of(manifest):
    """Where the archives are when no --source is given: the `source` of the manifest, or nowhere."""
    return manifest.get("source") or None


def fetch(manifest_path=MANIFEST, source=None, root=ROOT, runs=None):
    """Bring every listed archive into place. Returns (archive name, what was done) in manifest order."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    source = source or source_of(manifest)
    listed = sorted({entry["run_id"] for entry in manifest["files"]})
    unknown = sorted(set(runs or ()) - set(listed))
    if unknown:
        raise NotFetched(f"not in the manifest: {', '.join(unknown)}. The runs are: {', '.join(listed)}")
    done = []
    for entry in manifest["files"]:
        if runs and entry["run_id"] not in runs:
            continue
        saved, target = Path(root) / entry["saved_as"], Path(root) / entry["unpack_to"]
        if matches(saved, entry) and unpacked(saved, target):
            done.append((entry["name"], "already present"))
            continue
        if not matches(saved, entry):
            if not source:
                raise SystemExit("The archives are not in the repository: pass --source with the folder or the base URL "
                                 "that holds them (README, section Records).")
            partial = download(source, entry["name"], saved)
            if not matches(partial, entry):
                found = f"{partial.stat().st_size} bytes, sha256 {sha256(partial)}"
                partial.unlink()
                raise WrongFile(f"{entry['name']}: expected {entry['bytes']} bytes, sha256 {entry['sha256']}; "
                                f"found {found}. Nothing was unpacked.")
            try:
                members(partial, target)
            except WrongFile:
                partial.unlink()
                raise
            partial.replace(saved)
        unpack(saved, target)
        done.append((entry["name"], "unpacked"))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", help="run IDs to fetch (default: all)")
    parser.add_argument("--source", help="folder or base URL holding the archives (default: the `source` of the manifest)")
    args = parser.parse_args()
    try:
        done = fetch(source=args.source, runs=args.runs)
    except WrongFile as error:
        print(f"REFUSED  {error}")
        return 1
    except NotFetched as error:
        print(f"NOT FETCHED  {error}")
        return 1
    for name, what in done:
        print(f"{what:16s}{name}")
    print(f"{len(done)} archives in place under {ROOT / 'archive' / 'study'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
