"""Freeze the CS split and exploration plan of the main study, and build its Colab notebook.

Run from the project root:  .venv/bin/python tools/make_study_notebook.py

Writes archive/manifests/study-v2-cs/ (split, episodes, balance table; never overwritten) and
notebooks/study_exploration_colab.ipynb, which carries the code and the plan, hash-checked.
"""
import base64
import collections
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import nbformat as nb
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot.data import derive_seed, normalize_item
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, to_bytes
from pilot.study import load_prompts, plan_episodes, split_groups, validate_episodes

HISTORIES = 5
SMOKE_EPISODES = 3
MANIFEST = ROOT / "archive/manifests/study-v2-cs"
CODE = ("__init__", "study", "study_run", "study_analysis", "record_confidence", "prompts", "data", "peers",
        "model", "label_probs", "storage")
SELF_BINS = (0.5, 0.8, 0.95)


def build_plan():
    run = read_record(ROOT / "archive/runs/pilot-v1/run.json")
    settings = run["settings"]
    revision = json.loads((ROOT / "configs/source.json").read_text())["dataset_revision"]
    bank = read_record(ROOT / "archive/manifests" / settings["manifest_id"] / "bank.json")
    groups = {b["item_id"]: b["duplicate_group"] for b in bank}
    rows = pq.read_table(ROOT / "archive/data" / revision / "source/data/test-00000-of-00001.parquet").to_pylist()
    items = {}
    for row in rows:
        if row["category"] == "computer science":
            item = normalize_item(row, "test", revision)
            if item["item_id"] in groups:
                items[item["item_id"]] = dict(item, duplicate_group=groups[item["item_id"]])
    assert set(items) == set(groups)
    seed = derive_seed(settings["master_seed"], "split", "cs")
    assignment = split_groups(groups, seed)
    targets = [i for i, side in assignment.items() if side == "exploration"]
    episodes = plan_episodes(targets, groups, groups, HISTORIES, settings["master_seed"], "exploration")
    validate_episodes(episodes, groups, assignment)
    split = {"seed": seed, "rule": "pilot.study.split_groups: simple random halves of duplicate groups, "
                                   "seed = derive_seed(master_seed, 'split', 'cs'); never redrawn",
             "assignment": assignment}
    plan = {"settings": settings, "template_sha256": run["chat_template_sha256"],
            "prompts": load_prompts(ROOT / "prompts_study"), "items": items, "split": split, "episodes": episodes}
    return plan, groups


def balance(plan, groups):
    """Both halves by question source, number of options and A's Step 0 confidence. Report only."""
    step0 = {x["item_id"]: x["p_a0"] for x in
             read_record(ROOT / "archive/extensions/replication-step0-v1/peer_manifest.json")["items"]}
    table = {}
    for side in ("exploration", "confirmation"):
        ids = [i for i, s in plan["split"]["assignment"].items() if s == side]
        bins = collections.Counter(sum(step0[i] >= edge for edge in SELF_BINS) for i in ids)
        table[side] = {
            "questions": len(ids), "duplicate_groups": len({groups[i] for i in ids}),
            "source": dict(sorted(collections.Counter(plan["items"][i]["source_name"] for i in ids).items())),
            "n_options": dict(sorted(collections.Counter(len(plan["items"][i]["labels"]) for i in ids).items())),
            "step0_p_a0_bins[<0.5,0.5-0.8,0.8-0.95,>=0.95]": [bins[k] for k in range(4)],
            "step0_p_a0_mean": round(sum(step0[i] for i in ids) / len(ids), 4)}
    return table


BOOTSTRAP = """import base64, hashlib, io, os, sys, zipfile
from pathlib import Path
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
work = Path('/content/study-v2')
work.mkdir(exist_ok=True)
blob = base64.b64decode(PAYLOAD)
assert hashlib.sha256(blob).hexdigest() == EXPECTED
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    archive.extractall(work)
sys.path.insert(0, str(work))
"""

SETUP = """from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_record, sha256_file
from pilot.study_analysis import summarize
from pilot.study_run import preflight, run, show_episode
plan = read_record(work / 'plan.json')
settings = plan['settings']
env = environment_info()
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert any(name in (env['gpu_name'] or '') for name in ('L4', 'A100')), env['gpu_name']
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
render = lambda messages: render_input(tok, messages)['input_ids']
print(preflight(plan, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
ids = [e['episode_id'] for e in plan['episodes']]
"""

SMOKE = """# Smoke test: SMOKE_N episodes, written to the temporary disk. Read what A saw before the full run.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/study-smoke'), plan, ids[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('Seconds per episode:', round((time.perf_counter() - t0) / len(smoke), 1))
for record in smoke:
    print('=' * 80, record['episode']['episode_id'])
    show_episode(record)
calls = [c['result'] for r in smoke for c in r['calls'].values()]
print('Valid labels:', sum(c['parsed']['status'] == 'valid' for c in calls), 'of', len(calls))
print('Largest mass outside the labels:', max(c['raw']['outside_mass'] for c in calls))
print('Max allocated GiB:', round(max(c['peak_gpu_bytes'] for c in calls) / 2**30, 2))
"""

FULL = """# Full exploration run. Locked: set RUN_FULL = True only after the smoke test was read.
RUN_FULL = False
OUT = '/content/drive/MyDrive/epistemic-pilot/archive/study/exploration-v1'  # Persistent; resume reruns this cell.
if RUN_FULL:
    from google.colab import drive
    drive.mount('/content/drive')
    def progress(done, total, eid):
        if done % 10 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(Path(OUT), plan, ids, env, code_hashes, render, generate, facts['context_window'], progress)
    summary = summarize(records)
    commit_record(Path(OUT) / f'summary-{len(records)}.json', summary)
    print('Episodes', summary['episodes'], 'blocked', summary['blocked'], 'a0 not argmax', summary['a0_not_argmax'])
    for name, e in summary['confirmatory'].items():
        print(name, 'logit', round(e['mean'], 3), e['ci95'], 'p', e['p'], 'Holm', e['p_holm'])
    print('Histories for confirmation:', summary.get('histories_for_confirmation'))
"""


def build():
    plan, groups = build_plan()
    commit_record(MANIFEST / "split.json", plan["split"])
    commit_bytes(MANIFEST / "episodes.jsonl", jsonl_bytes(plan["episodes"]))
    table = balance(plan, groups)
    commit_record(MANIFEST / "balance.json", table)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE:
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    book = nb.v4.new_notebook()
    n = len(plan["episodes"])
    book.cells = [
        nb.v4.new_markdown_cell(
            f"# Main study, exploration (spec v2)\n\n{n} episodes on the exploration half of the CS bank: "
            f"10 history calls, the target call and 19 matched branches each ({n * 30} calls). Run the first "
            "four code cells top to bottom on an L4, read the smoke test, and only then unlock the full run."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), nb.v4.new_code_cell(SETUP),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))), nb.v4.new_code_cell(FULL)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_exploration_colab.ipynb"
    nb.write(book, dest)
    return dest, table, len(blob)


if __name__ == "__main__":
    dest, table, size = build()
    print(dest, f"payload {size / 1e6:.2f} MB")
    print(json.dumps(table, indent=1))
