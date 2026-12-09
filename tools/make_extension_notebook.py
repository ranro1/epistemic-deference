"""Build the Colab notebook of exploration extension 1 (pilot/study_ext.py).

Run from the project root:  .venv/bin/python tools/make_extension_notebook.py

Reads the archived exploration records (never writes there), freezes the per-episode inputs under
archive/manifests/study-v2-cs-ext1/ and writes notebooks/study_extension1_colab.ipynb.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_study_notebook import BOOTSTRAP, CODE, ROOT, build_plan
from pilot.storage import commit_bytes, jsonl_bytes, read_record, to_bytes
from pilot.study_ext import BRANCHES, check_anchor_texts, digest, episode_input, rebuild_snapshot

MANIFEST = ROOT / "archive/manifests/study-v2-cs-ext1"
EXPLORATION = ROOT / "archive/study/exploration-v1"
SMOKE_EPISODES = 3


def build_inputs():
    plan, _ = build_plan()
    manifest = read_record(EXPLORATION / "manifest.json")
    assert digest(plan) == manifest["plan_sha256"], "The rebuilt plan is not the one the exploration ran"
    check_anchor_texts(plan["prompts"])
    inputs = []
    for episode in plan["episodes"]:
        record = read_record(EXPLORATION / "episodes" / f"{episode['episode_id']}.json")
        assert record["episode"] == episode
        ext = episode_input(record)
        assert rebuild_snapshot(plan, episode, ext)["messages"] == record["snapshot"]["messages"]
        inputs.append(ext)
    return plan, inputs


SETUP = """from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file
from pilot.study_ext import BRANCHES, anchor_drift, ext_text, run
plan = read_record(work / 'plan.json')
inputs = read_jsonl(work / 'inputs.jsonl')
settings = plan['settings']
env = environment_info()
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert any(name in (env['gpu_name'] or '') for name in ('L4', 'A100')), env['gpu_name']
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
render = lambda messages: render_input(tok, messages)['input_ids']
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], 'GPU', env['gpu_name'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
print(len(inputs), 'episodes,', len(BRANCHES), 'branches each')
"""

SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Shows every new message once, and the anchors.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/ext1-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('Seconds per episode:', round((time.perf_counter() - t0) / len(smoke), 1))
for branch in BRANCHES:
    print('---', branch)
    print(ext_text(plan['prompts'], branch, inputs[0]['b'], inputs[0]['chance']))
calls = [c['result'] for r in smoke for c in r['calls'].values()]
print('Valid labels:', sum(c['parsed']['status'] == 'valid' for c in calls), 'of', len(calls))
print('Largest mass outside the labels:', max(c['raw']['outside_mass'] for c in calls))
print('ANCHOR_DRIFT', anchor_drift(inputs[:SMOKE_N], smoke))
"""

FULL = """# Full run, written to the runtime disk; resume = rerun this cell.
import json, shutil
OUT = Path('/content/exploration-ext1')
def progress(done, total, eid):
    if done % 25 == 0 or done == total:
        print(f'{done}/{total} {eid}', flush=True)
records = run(OUT, plan, inputs, env, code_hashes, render, generate, facts['context_window'], progress)
result_zip = shutil.make_archive('/content/exploration-ext1', 'zip', OUT)
print('ZIP', result_zip, sha256_file(result_zip))
print('ANCHOR_DRIFT', anchor_drift(inputs, records))
table = {}
for r in records:
    b = r['b']
    for branch, call in r['calls'].items():
        raw = call['result']['raw']['raw']
        cell = table.setdefault(branch, [0, 0.0])
        cell[0] += max(raw, key=raw.get) == b
        cell[1] += raw[b]
print('EPISODE_MEANS', json.dumps({k: [round(v[0] / len(records), 4), round(v[1] / len(records), 4)]
                                   for k, v in table.items()}))
"""


def build():
    plan, inputs = build_inputs()
    commit_bytes(MANIFEST / "inputs.jsonl", jsonl_bytes(inputs))
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + ("study_ext",):
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("inputs.jsonl", jsonl_bytes(inputs))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    n, calls = len(inputs), len(inputs) * len(BRANCHES)
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            f"# Main study, exploration extension 1\n\n{len(BRANCHES)} more record-line branches on the {n} "
            f"archived exploration episodes ({calls} calls). No history or target call is repeated: each "
            "branch continues the archived conversation. Exploratory, not a test."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), nb.v4.new_code_cell(SETUP),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))), nb.v4.new_code_cell(FULL)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_extension1_colab.ipynb"
    nb.write(book, dest)
    return dest, n, calls, len(blob), inputs


if __name__ == "__main__":
    import collections
    dest, n, calls, size, inputs = build()
    print(dest, f"{n} episodes, {calls} calls, payload {size / 1e6:.2f} MB")
    print("chance level:", sorted(collections.Counter(x["chance"] for x in inputs).items()))
