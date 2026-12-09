"""Durable, immutable records: every experiment write goes through this file.

A record is written once and never changed. `commit_record` writes a hidden
temporary file in the destination folder, forces it to disk, renames it to its
final name, then reads it back and checks its SHA-256. Rename within one folder
is atomic on ordinary file systems, so a half-written file never appears under
the final name. Whether Google Drive's Colab mount keeps that promise is not
verified; the read-back check is what catches a bad write there.

One call attempt is a folder with three files, written in this order:
  request.json   saved before the model starts
  result.json    saved after the model returns or fails
  complete.json  last; holds both files' hashes. Valid only if both verify.
"""
import datetime
import hashlib
import json
import os
import uuid
from pathlib import Path

from pilot.model import RESULT_FIELDS, STATUSES

ATTEMPT_FILES = ("request.json", "result.json", "complete.json")


class StorageError(RuntimeError):
    """Saved data is missing, changed or corrupt. Stop the run and inspect it by hand."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def to_bytes(record):
    """One canonical encoding, so the same record always has the same hash."""
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def jsonl_bytes(rows):
    return b"".join(to_bytes(r) for r in rows)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- Writing ----------------------------------------------------------------------

def commit_bytes(path, data):
    """Publish `data` at `path` once and return its verified SHA-256.

    If the file already exists with the same bytes, nothing is written (so a
    resumed run can safely repeat a commit). Different bytes are refused:
    records are never overwritten.
    """
    path = Path(path)
    digest = hashlib.sha256(data).hexdigest()
    if path.exists():
        if sha256_file(path) != digest:
            raise StorageError(f"{path} already exists with different content; records are never overwritten")
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if sha256_file(path) != digest:
        raise StorageError(f"{path} does not match what was written")
    return digest


def commit_record(path, record):
    """The guide's `commit_record`: one JSON record, written once, verified."""
    return commit_bytes(path, to_bytes(record))


def append_event(run_dir, event, **fields):
    """One line in status_events.jsonl: a log of what happened, never read to decide anything."""
    with open(Path(run_dir) / "status_events.jsonl", "ab") as f:
        f.write(to_bytes({"at_utc": utc_now(), "event": event, **fields}))
        f.flush()
        os.fsync(f.fileno())


# ---- Reading ----------------------------------------------------------------------

def read_record(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise StorageError(f"{path} cannot be read: {err}") from err


def read_jsonl(path):
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as err:
        raise StorageError(f"{path} cannot be read: {err}") from err


# ---- One call's attempts ------------------------------------------------------------

def attempt_id(n):
    return f"attempt-{n:03d}"


def _check_result(result, call_id, attempt):
    if not isinstance(result, dict) or set(result) != set(RESULT_FIELDS):
        raise StorageError(f"{call_id}/{attempt}: result.json does not have the result fields")
    if (result["call_id"], result["attempt_id"]) != (call_id, attempt) or result["status"] not in STATUSES:
        raise StorageError(f"{call_id}/{attempt}: result.json belongs to another call or has an unknown status")


def read_attempts(call_dir, call_id):
    """Every saved attempt of one logical call, checked, in order.

    Each attempt is {"attempt_id", "request", "result", "marker_missing"}.
    `result` is None when the request was saved but no result followed: the
    call was interrupted mid-way. A result without its completion marker is
    valid if it checks out (`marker_missing` True); the runner then finishes
    the marker. Anything else that does not verify raises StorageError.
    """
    call_dir = Path(call_dir)
    attempts = []
    for n in range(1, 100):
        folder = call_dir / attempt_id(n)
        if not (folder / "request.json").exists():
            if folder.exists() and any((folder / name).exists() for name in ATTEMPT_FILES[1:]):
                raise StorageError(f"{folder} has a result or marker but no request")
            break
        request = read_record(folder / "request.json")
        result_path, marker_path = folder / "result.json", folder / "complete.json"
        saved_call = request.get("call") if isinstance(request, dict) else None
        if not isinstance(saved_call, dict) or (saved_call.get("call_id"), saved_call.get("attempt_id")) \
                != (call_id, attempt_id(n)):
            raise StorageError(f"{folder}: request.json belongs to another call")
        result = None
        if result_path.exists():
            result = read_record(result_path)
            _check_result(result, call_id, attempt_id(n))
        if marker_path.exists():
            marker = read_record(marker_path)
            if result is None or marker != completion_marker(folder):
                raise StorageError(f"{folder}: complete.json does not match the saved files (checksum failure)")
        attempts.append({"attempt_id": attempt_id(n), "request": request, "result": result,
                         "marker_missing": result is not None and not marker_path.exists()})
    if (call_dir / attempt_id(len(attempts) + 2)).exists():
        raise StorageError(f"{call_dir}: attempt folders are not consecutive")
    return attempts


def completion_marker(folder):
    folder = Path(folder)
    return {"request_sha256": sha256_file(folder / "request.json"),
            "result_sha256": sha256_file(folder / "result.json")}


def commit_attempt_marker(folder):
    """Write complete.json last, from the files as they are on disk."""
    return commit_record(Path(folder) / "complete.json", completion_marker(folder))
