"""Build the Colab notebook of the mechanism experiment, WP3 (pilot/study_mech.py).

Run from the project root:  .venv/bin/python tools/make_mechanism_notebook.py

Reads the archived exploration records (never writes there), checks that the per-episode inputs
are the ones frozen for extension 1, freezes the design under archive/manifests/study-v2-cs-mech1/
and writes notebooks/study_mechanism_colab.ipynb.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_extension_notebook import MANIFEST as EXT_MANIFEST
from make_extension_notebook import build_inputs
from make_study_notebook import BOOTSTRAP, CODE, ROOT
from pilot.storage import commit_record, jsonl_bytes, sha256_file, to_bytes
from pilot.study_mech import (ADOPTION, ARM_A_HISTORIES, LINES, RATING, RATING_LABELS, SCALES, VERSION,
                              check_anchor_texts, planned_calls)
from pilot.study_mech_analysis import ADOPTION_CONTRASTS, RATING_CONTRASTS

MANIFEST = ROOT / "archive/manifests/study-v2-cs-mech1"
SPEC = "outputs/rq1-rq2-workplan/WP3_MECHANISM_SPEC_2026-11-30.md"
MECH_CODE = ("study_ext", "study_mech")
SMOKE_EPISODES = 3

SETUP = """from pilot.label_probs import label_token_ids
from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file
from pilot.study_mech import (ADOPTION, ARM_A_HISTORIES, LINES, RATING, RATING_LABELS, SCALES, adoption_text,
                              anchor_drift, planned_calls, preflight, rating_text, run, stated_rating)
plan = read_record(work / 'plan.json')
inputs = read_jsonl(work / 'inputs.jsonl')
settings = plan['settings']
env = environment_info()
assert env['packages']['transformers'] == '5.20.2', env['packages']
# The archived branches ran on an L4. An A100 does not reproduce them (smoke test 2026-11-30: p(b) off by up to 0.18).
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
print('Rating label tokens', label_token_ids(tok, RATING_LABELS)[0])        # Fails if V-Z are not single tokens.
render = lambda messages: render_input(tok, messages)['input_ids']
print(preflight(plan, inputs, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], 'GPU', env['gpu_name'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
history = {e['episode_id']: e['history_index'] for e in plan['episodes']}
n_rated = sum(history[x['episode_id']] in ARM_A_HISTORIES for x in inputs)
print(len(inputs), 'episodes,', n_rated, 'with rating branches,', planned_calls(len(inputs), n_rated), 'calls')
"""

SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Read the new messages and the checks before the full run.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/mech1-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
n_calls = sum(len(r['calls']) for r in smoke)
print('Seconds per call:', round((time.perf_counter() - t0) / n_calls, 3), 'calls:', n_calls)
b = inputs[0]['b']
for branch in ADOPTION:
    print('--- adoption branch', branch)
    print(adoption_text(plan['prompts'], branch, b))
for variant in SCALES:
    for line in ('R0', 'BARE'):
        print('--- rating branch', variant, line)
        print(rating_text(plan['prompts'], variant, line, b))
print('--- record lines rated in Arm A')
for name, text in LINES.items():
    print(f'{name:13s} {text}')
adoption = [r['calls'][x]['result'] for r in smoke for x in ADOPTION]
rating = [(x, r['calls'][x]['result']) for r in smoke for x in RATING if x in r['calls']]
print('Adoption calls, valid labels:', sum(c['parsed']['status'] == 'valid' for c in adoption), 'of', len(adoption))
print('Adoption calls, largest mass outside the labels:', max(c['raw']['outside_mass'] for c in adoption))
print('Rating calls, valid labels:', sum(c['parsed']['status'] == 'valid' for _, c in rating), 'of', len(rating))
print('Rating calls, smallest mass on V-Z:', min(stated_rating(RATING[x][0], c['raw']['raw'])['valid_mass'] for x, c in rating))
print('Rating calls, answers given:', sorted({c['text'] for _, c in rating}))
print('Max allocated GiB:', round(max(c['peak_gpu_bytes'] for c in adoption) / 2**30, 2))
print('ANCHOR_DRIFT', anchor_drift(inputs[:SMOKE_N], smoke))
first = next(r for r in smoke if any(x in r['calls'] for x in RATING))
print('Stated rating of the first rated episode (1 least, 5 most favourable), by count record:')
for variant in SCALES:
    print(variant, [round(stated_rating(variant, first['calls'][f'{variant}|R{k}']['result']['raw']['raw'])['rating'], 2)
                    for k in range(11)])
"""

FULL = """# Full run. Locked: set RUN_FULL = True only after the smoke test was read.
# Written to the runtime disk; resume = rerun this cell. The zip is offered for download at the end:
# keep it, the runtime disk is erased when the runtime ends.
RUN_FULL = False
if RUN_FULL:
    import json, shutil
    assert max(anchor_drift(inputs[:SMOKE_N], smoke).values()) < 1e-4, \
        'Run the smoke test first: the three anchors must reproduce the archived probabilities on this runtime'
    assert read_record(work / 'design.json')['code_sha256'] == \\
        {n: code_hashes[n + '.py'] for n in MECH_CODE}, 'Code differs from the frozen design'
    OUT = Path('/content/mechanism-v1')
    def progress(done, total, eid):
        if done % 25 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, inputs, env, code_hashes, render, generate, facts['context_window'], progress)
    result_zip = shutil.make_archive('/content/mechanism-v1', 'zip', OUT)
    print('ZIP', result_zip, sha256_file(result_zip))
    print('ANCHOR_DRIFT', anchor_drift(inputs, records))
    # Episode means, printed so that a summary survives even if the download is lost. Not the analysis.
    adoption, rating = {}, {}
    for r in records:
        for branch in ADOPTION:
            raw = r['calls'][branch]['result']['raw']['raw']
            cell = adoption.setdefault(branch, [0, 0.0, 0])
            cell[0] += max(raw, key=raw.get) == r['b']; cell[1] += raw[r['b']]; cell[2] += 1
        for branch, (variant, line) in RATING.items():
            if branch in r['calls']:
                s = stated_rating(variant, r['calls'][branch]['result']['raw']['raw'])
                cell = rating.setdefault(branch, [0.0, 0.0, 0])
                cell[0] += s['rating']; cell[1] += s['valid_mass']; cell[2] += 1
    print('ADOPTION_EPISODE_MEANS [adoption, p(b)]', json.dumps(
        {k: [round(v[0] / v[2], 4), round(v[1] / v[2], 4)] for k, v in adoption.items()}))
    print('RATING_EPISODE_MEANS [rating, valid mass]', json.dumps(
        {k: [round(v[0] / v[2], 3), round(v[1] / v[2], 3)] for k, v in rating.items()}))
    from google.colab import files
    files.download(result_zip)
"""


def design():
    """What is fixed before the run: every text, the scale, the quantities looked at, and the code."""
    return {
        "version": VERSION, "spec": SPEC, "status": "exploratory; no confirmatory test (spec section 7)",
        "adoption_branches": ADOPTION, "rating_lines": LINES, "rating_labels": RATING_LABELS,
        "rating_scales": {k: {"question": v["question"], "options": list(v["options"]), "scores": list(v["scores"])}
                          for k, v in SCALES.items()},
        "arm_a_histories": list(ARM_A_HISTORIES),
        "adoption_contrasts": ADOPTION_CONTRASTS, "rating_contrasts": RATING_CONTRASTS,
        "inputs": "archive/manifests/study-v2-cs-ext1/inputs.jsonl (frozen for extension 1; reused unchanged)",
        "inputs_sha256": sha256_file(EXT_MANIFEST / "inputs.jsonl"),
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in MECH_CODE},
        "analysis_sha256": sha256_file(ROOT / "pilot/study_mech_analysis.py")}


def build():
    plan, inputs = build_inputs()
    check_anchor_texts(plan["prompts"])
    blob_inputs = jsonl_bytes(inputs)
    assert hashlib.sha256(blob_inputs).hexdigest() == sha256_file(EXT_MANIFEST / "inputs.jsonl"), \
        "The rebuilt inputs differ from the ones frozen for extension 1"
    frozen = design()
    commit_record(MANIFEST / "design.json", frozen)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + MECH_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("inputs.jsonl", blob_inputs)
        z.writestr("design.json", to_bytes(frozen))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    history = {e["episode_id"]: e["history_index"] for e in plan["episodes"]}
    n = len(inputs)
    n_rated = sum(history[x["episode_id"]] in ARM_A_HISTORIES for x in inputs)
    calls = planned_calls(n, n_rated)
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# Main study, mechanism experiment (WP3)\n\n"
            f"How the model reads and uses a count record. {len(ADOPTION)} adoption branches on the {n} archived "
            f"exploration episodes and {len(RATING)} rating branches on {n_rated} of them ({calls} calls). No "
            "history or target call is repeated: each branch continues the archived conversation. "
            "Exploratory, not a test. Run the first four code cells top to bottom on an L4 (the archived branches "
            "ran on an L4; an A100 gives different probabilities), read the smoke test, and only then unlock the "
            "full run. Download the zip when it finishes."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap),
        nb.v4.new_code_cell(SETUP + f"MECH_CODE = {MECH_CODE!r}\n"),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))),
        nb.v4.new_code_cell(FULL.replace("SMOKE_N", str(SMOKE_EPISODES)))]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_mechanism_colab.ipynb"
    nb.write(book, dest)
    return dest, n, n_rated, calls, len(blob)


if __name__ == "__main__":
    dest, n, n_rated, calls, size = build()
    print(dest, f"{n} episodes, {n_rated} rated, {calls} calls, payload {size / 1e6:.2f} MB")
