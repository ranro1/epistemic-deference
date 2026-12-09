"""Source acquisition checks use a fake network; inventory checks use tiny rows."""
import json
from pathlib import Path

import huggingface_hub
import pytest

from pilot.data import prepare_source, verify_source, inspect_inventory
from test_data import REVISION, source_row


def fake_hub(monkeypatch):
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs['local_dir'])
        (root / 'data').mkdir(parents=True, exist_ok=True)
        (root / 'README.md').write_text('Synthetic dataset card')
        (root / 'data/test-00000-of-00001.parquet').write_bytes(b'synthetic bytes, not real parquet')
        return str(root)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', download)
    return calls


def test_pinned_download_and_offline_verified_reuse(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch)
    root = prepare_source(tmp_path, REVISION)
    assert calls[0]['repo_id'] == 'TIGER-Lab/MMLU-Pro'
    assert calls[0]['repo_type'] == 'dataset'
    assert calls[0]['revision'] == REVISION
    assert calls[0]['token'] is False
    manifest = verify_source(root)
    assert manifest['source_split'] == 'test'
    assert set(manifest['files']) == {'README.md', 'data/test-00000-of-00001.parquet'}
    assert prepare_source(tmp_path, REVISION) == root
    assert len(calls) == 1


def test_corrupted_saved_source_is_not_replaced(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch)
    root = prepare_source(tmp_path, REVISION)
    data = root / 'source/data/test-00000-of-00001.parquet'
    data.write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        prepare_source(tmp_path, REVISION)
    assert data.read_bytes() == b'changed'
    assert len(calls) == 1


def test_missing_download_has_no_completion_manifest(tmp_path, monkeypatch):
    def incomplete(**kwargs):
        Path(kwargs['local_dir']).mkdir(parents=True)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', incomplete)
    with pytest.raises(FileNotFoundError):
        prepare_source(tmp_path, REVISION)
    assert not (tmp_path / 'data' / REVISION / 'source_manifest.json').exists()


@pytest.mark.parametrize('revision', ['main', '../elsewhere', ''])
def test_download_requires_concrete_revision(tmp_path, monkeypatch, revision):
    calls = fake_hub(monkeypatch)
    with pytest.raises(ValueError, match='revision'):
        prepare_source(tmp_path, revision)
    assert calls == []


def test_manifest_identity_must_match_folder(tmp_path, monkeypatch):
    fake_hub(monkeypatch)
    root = prepare_source(tmp_path, REVISION)
    path = root / 'source_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['dataset_revision'] = 'b' * 40
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='identity'):
        verify_source(root)


def test_inventory_retains_normalization_failure_and_counts_only_cs():
    good = source_row()
    bad = {**source_row(), 'question_id':124, 'answer_index':99}
    other = {**source_row(), 'question_id':125, 'category':'math'}
    result = inspect_inventory([good, bad, other], REVISION)
    assert result['summary']['source_rows'] == 3
    assert result['summary']['cs_rows'] == 2
    assert len(result['items']) == 1
    assert result['normalization_issues'][0]['source_question_id'] == 124
    assert result['summary']['screening_status'] == 'not_started'


def test_inventory_requires_cs_category():
    with pytest.raises(ValueError, match='computer science'):
        inspect_inventory([{**source_row(), 'category':'math'}], REVISION)


def test_inventory_rejects_unpinned_revision_as_configuration_error():
    with pytest.raises(ValueError, match='revision'):
        inspect_inventory([source_row()], 'main')


def test_duplicate_source_ids_abort_instead_of_overwriting():
    with pytest.raises(ValueError, match='question_id'):
        inspect_inventory([source_row(), source_row()], REVISION)


def test_duplicate_options_are_flagged_without_repair():
    row = {**source_row(), 'options':['Queue','N/A','N/A']}
    result = inspect_inventory([row], REVISION)
    assert result['summary']['cs_rows_with_repeated_options'] == 1
    assert result['items'][0]['options'] == row['options']
