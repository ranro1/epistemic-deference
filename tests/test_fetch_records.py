"""Downloading the records: a correct archive is unpacked, a wrong one is refused, a second call does nothing."""
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_records", ROOT / "scripts" / "fetch_records.py")
fetch_records = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_records)


def make_source(tmp_path, members):
    """A source folder with one archive and the manifest that describes it."""
    source = tmp_path / "source"
    source.mkdir()
    archive = source / "run-a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)
    data = archive.read_bytes()
    manifest = tmp_path / "records_manifest.json"
    manifest.write_text(json.dumps({"source": None, "files": [{
        "run_id": "run-a", "name": "run-a.zip", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "saved_as": "archive/study/run-a.zip", "unpack_to": "archive/study/run-a"}]}))
    return source, manifest, archive


def test_correct_archive_is_unpacked(tmp_path):
    source, manifest, _ = make_source(tmp_path, {"manifest.json": "{}", "episodes/e1.json": '{"calls": {}}'})
    root = tmp_path / "repo"
    done = fetch_records.fetch(manifest, str(source), root)
    assert done == [("run-a.zip", "unpacked")]
    assert (root / "archive/study/run-a/episodes/e1.json").read_text() == '{"calls": {}}'
    assert (root / "archive/study/run-a.zip").is_file()


def test_changed_archive_is_refused_and_nothing_is_unpacked(tmp_path):
    source, manifest, archive = make_source(tmp_path, {"episodes/e1.json": "{}"})
    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 1
    archive.write_bytes(bytes(data))
    root = tmp_path / "repo"
    with pytest.raises(fetch_records.WrongFile) as error:
        fetch_records.fetch(manifest, str(source), root)
    assert "run-a.zip" in str(error.value)
    assert not (root / "archive/study/run-a").exists()
    assert not (root / "archive/study/run-a.zip").exists()


def test_second_call_skips_what_is_already_there(tmp_path):
    source, manifest, archive = make_source(tmp_path, {"episodes/e1.json": "{}"})
    root = tmp_path / "repo"
    fetch_records.fetch(manifest, str(source), root)
    archive.unlink()                                   # the source is not needed again
    assert fetch_records.fetch(manifest, str(source), root) == [("run-a.zip", "already present")]


def test_archive_that_writes_outside_its_folder_is_refused(tmp_path):
    source, manifest, _ = make_source(tmp_path, {"../outside.json": "{}"})
    root = tmp_path / "repo"
    with pytest.raises(fetch_records.WrongFile):
        fetch_records.fetch(manifest, str(source), root)
    assert not (root / "archive/study/outside.json").exists()


def test_only_the_named_runs_are_fetched(tmp_path):
    source, manifest, _ = make_source(tmp_path, {"episodes/e1.json": "{}"})
    assert fetch_records.fetch(manifest, str(source), tmp_path / "repo", runs=["run-a"]) == [("run-a.zip", "unpacked")]


def test_a_run_the_manifest_does_not_list_is_an_error(tmp_path):
    source, manifest, _ = make_source(tmp_path, {"episodes/e1.json": "{}"})
    with pytest.raises(fetch_records.NotFetched, match="another-run.*run-a"):
        fetch_records.fetch(manifest, str(source), tmp_path / "repo", runs=["another-run"])


def test_an_archive_that_cannot_be_read_is_reported_with_its_address(tmp_path):
    source, manifest, archive = make_source(tmp_path, {"episodes/e1.json": "{}"})
    archive.unlink()
    with pytest.raises(fetch_records.NotFetched, match="run-a.zip"):
        fetch_records.fetch(manifest, str(source), tmp_path / "repo")
    assert not list((tmp_path / "repo").rglob("*.part"))          # No half-written file is left behind.
    with pytest.raises(fetch_records.NotFetched, match="127.0.0.1:9/run-a.zip"):
        fetch_records.fetch(manifest, "http://127.0.0.1:9", tmp_path / "repo")   # Nothing listens on port 9.


def test_released_manifest_lists_every_run():
    manifest = json.loads((ROOT / "data" / "records_manifest.json").read_text())
    runs = {f["run_id"] for f in manifest["files"]}
    assert len(runs) == 11 and len(manifest["files"]) == 40
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in manifest["files"])


def test_without_a_source_the_manifest_names_it_or_nothing_does():
    assert fetch_records.source_of({"source": "/a/folder"}) == "/a/folder"
    assert fetch_records.source_of({"source": None}) is None


def test_with_no_source_anywhere_the_reader_is_told_what_to_pass(tmp_path):
    _, manifest, _ = make_source(tmp_path, {"episodes/e1.json": "{}"})
    with pytest.raises(SystemExit, match="--source"):
        fetch_records.fetch(manifest, None, tmp_path / "repo")
