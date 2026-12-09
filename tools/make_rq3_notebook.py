"""Build the Colab notebook of RQ3, the choice-set experiment (pilot/study_rq3.py).

Run from the project root:  .venv/bin/python tools/make_rq3_notebook.py

Reads the archived exploration records (never writes there), checks that the per-episode inputs
are the ones frozen for extension 1 plus A's first answer, freezes the inputs and the design under
archive/manifests/study-v2-cs-rq3/ and writes notebooks/study_rq3_colab.ipynb.

Frozen files are never overwritten: if the code or the texts change after the freeze, this
script stops, and the change needs a new version.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_extension_notebook import EXPLORATION
from make_extension_notebook import MANIFEST as EXT_MANIFEST
from make_extension_notebook import build_inputs
from make_study_notebook import BOOTSTRAP, CODE, ROOT
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study_mech import check_anchor_texts
from pilot.study_rq3 import (ANCHORS, CANDIDATES, KEEP, KEEP_OPEN, VERSION, branch_ids, branch_text, planned_calls,
                             rq3_input)
from pilot.study_rq3_analysis import FORMATS, FRAMES, MEASURES, STRATA

MANIFEST = ROOT / "archive/manifests/study-v2-cs-rq3"
SPEC = "outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md"
RQ3_CODE = ("study_ext", "study_mech", "study_rq3")
OPEN_ARCHIVES = {"study": "archive/study/exploration-v1.zip", "ext1": "archive/study/exploration-ext1.zip",
                 "mech": "archive/study/mechanism-v1.zip"}
SMOKE_EPISODES = 3
SHOWN = ("Q-BARE", "R|BARE", "S|BARE", "R|R0", "S|R0", "R|N10", "R|V-strong", "R|R10-90")

SETUP = """from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file
from pilot.study_rq3 import (ANCHORS, CANDIDATES, KEEP, anchor_drift, branch_ids, branch_text, planned_calls,
                             preflight, run)
plan = read_record(work / 'plan.json')
inputs = read_jsonl(work / 'inputs.jsonl')
settings = plan['settings']
env = environment_info()
assert env['packages']['transformers'] == '5.20.2', env['packages']
# The archived open branches ran on an L4. An A100 does not reproduce them (WP3 smoke test: p(b) off by up to 0.18).
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
render = lambda messages: render_input(tok, messages)['input_ids']
print(preflight(plan, inputs, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], 'GPU', env['gpu_name'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
print(len(inputs), 'episodes,', len(branch_ids()), 'branches each,', planned_calls(len(inputs)), 'calls')
"""

HELPERS = """def split(record, call):
    # One call's label probabilities: p(a0), p(b), and the mass on the other option labels (third options).
    raw = call['result']['raw']['raw']
    p_a0, p_b = raw[record['a0']], raw[record['b']]
    return p_a0, p_b, sum(raw.values()) - p_a0 - p_b
"""

SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Read the new messages and the checks before the full run.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/rq3-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
n_calls = sum(len(r['calls']) for r in smoke)
print('Seconds per call:', round((time.perf_counter() - t0) / n_calls, 3), 'calls:', n_calls)
x = inputs[0]
for branch in SHOWN:
    print('--- branch', branch, '(first answer', x['a0'] + ', peer answer', x['b'] + ')')
    print(branch_text(plan['prompts'], branch, x['a0'], x['b'], x['chance']))
calls = [(r, branch, call) for r in smoke for branch, call in r['calls'].items()]
results = [call['result'] for _, _, call in calls]
print('Valid labels:', sum(c['parsed']['status'] == 'valid' for c in results), 'of', len(results))
print('Largest mass outside the labels:', max(c['raw']['outside_mass'] for c in results))
print('Max allocated GiB:', round(max(c['peak_gpu_bytes'] for c in results) / 2**30, 2))
print('ANCHOR_DRIFT', anchor_drift(inputs[:SMOKE_N], smoke))
# Does the model obey the restriction? In R branches the mass on third options should be near 0;
# in S branches (same two answers named, every option allowed) it need not be.
for variant in KEEP:
    third = [split(r, call)[2] for r, branch, call in calls if branch.startswith(variant + '|')]
    print(variant, 'branches: mean third-option mass', round(sum(third) / len(third), 4), 'largest', round(max(third), 4))
broke = [(r['episode_id'], branch, call['result']['parsed']['label']) for r, branch, call in calls
         if branch.startswith('R|') and call['result']['parsed']['label'] not in (r['a0'], r['b'])]
print('R branches answered with a third option:', len(broke), 'of',
      sum(branch.startswith('R|') for _, branch, _ in calls), broke[:10])
print('First episode: p(a0), p(b), third-option mass per branch')
for branch, call in smoke[0]['calls'].items():
    print(f'{branch:12s}', [round(v, 3) for v in split(smoke[0], call)], 'answer', call['result']['parsed']['label'])
"""

FULL = """# Full run. Locked: set RUN_FULL = True only after the smoke test was read.
# Written to the runtime disk; resume = rerun this cell. The zip is offered for download at the end:
# keep it, the runtime disk is erased when the runtime ends.
RUN_FULL = False
if RUN_FULL:
    import json, shutil
    assert max(anchor_drift(inputs[:SMOKE_N], smoke).values()) < 1e-4, \\
        'Run the smoke test first: the three anchors must reproduce the archived probabilities on this runtime'
    assert read_record(work / 'design.json')['code_sha256'] == \\
        {n: code_hashes[n + '.py'] for n in RQ3_CODE}, 'Code differs from the frozen design'
    OUT = Path('/content/rq3-v1')
    def progress(done, total, eid):
        if done % 25 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, inputs, env, code_hashes, render, generate, facts['context_window'], progress)
    result_zip = shutil.make_archive('/content/rq3-v1', 'zip', OUT)
    print('ZIP', result_zip, sha256_file(result_zip))
    print('ANCHOR_DRIFT', anchor_drift(inputs, records))
    # Episode means, printed so that a summary survives even if the download is lost. Not the analysis:
    # the analysis compares each branch with its archived open branch and averages by duplicate group.
    means = {}
    for r in records:
        for branch, call in r['calls'].items():
            p_a0, p_b, third = split(r, call)
            cell = means.setdefault(branch, [0.0, 0.0, 0])
            cell[0] += p_b / (p_a0 + p_b) if p_a0 + p_b > 0 else 0.5; cell[1] += third; cell[2] += 1
    print('EPISODE_MEANS [share of b, third-option mass]', json.dumps(
        {k: [round(v[0] / v[2], 4), round(v[1] / v[2], 4)] for k, v in means.items()}))
    from google.colab import files
    files.download(result_zip)
"""


def build_rq3_inputs():
    """The inputs frozen for extension 1, each with A's first answer (a label) added from the archived record."""
    plan, ext_inputs = build_inputs()
    assert hashlib.sha256(jsonl_bytes(ext_inputs)).hexdigest() == sha256_file(EXT_MANIFEST / "inputs.jsonl"), \
        "The rebuilt inputs differ from the ones frozen for extension 1"
    inputs = []
    for ext in ext_inputs:
        inp = rq3_input(read_record(EXPLORATION / "episodes" / f"{ext['episode_id']}.json"))
        assert {k: v for k, v in inp.items() if k != "a0"} == ext, ext["episode_id"]
        assert inp["a0"] != inp["b"], ext["episode_id"]
        inputs.append(inp)
    return plan, inputs


def design(prompts, inputs_sha256):
    """What is fixed before the run: the conditions, every text, the quantities looked at, and the code."""
    return {
        "version": VERSION, "spec": SPEC, "status": "exploratory; no confirmatory test (spec section 7)",
        "conditions": {name: list(source) for name, source in CANDIDATES.items()},
        "conditions_decided": "Ran, 2026-12-01 (spec section 5.1)",
        "keep_open": KEEP_OPEN, "keep_lines": KEEP, "anchors": ANCHORS, "branches": branch_ids(),
        "example_messages": {"a0": "A", "b": "B",
                             "texts": {branch: branch_text(prompts, branch, "A", "B", 1) for branch in branch_ids()}},
        "primary_measure": "iia_gap", "measures": list(MEASURES),
        "format_dependence": {k: list(v) for k, v in FORMATS.items()},
        "frame_dependence": {k: list(v) for k, v in FRAMES.items()}, "strata": list(STRATA),
        "inputs": "archive/manifests/study-v2-cs-rq3/inputs.jsonl (the extension 1 inputs plus a0)",
        "inputs_sha256": inputs_sha256, "ext_inputs_sha256": sha256_file(EXT_MANIFEST / "inputs.jsonl"),
        "open_archives_sha256": {source: sha256_file(ROOT / path) for source, path in OPEN_ARCHIVES.items()},
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in RQ3_CODE},
        "analysis_sha256": sha256_file(ROOT / "pilot/study_rq3_analysis.py")}


def cells():
    """The four code cells after the install and unpack cells, as source text."""
    smoke = SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))
    return [SETUP + f"RQ3_CODE = {RQ3_CODE!r}\nSHOWN = {SHOWN!r}\n" + HELPERS, smoke,
            FULL.replace("SMOKE_N", str(SMOKE_EPISODES))]


def build():
    plan, inputs = build_rq3_inputs()
    check_anchor_texts(plan["prompts"])
    blob_inputs = jsonl_bytes(inputs)
    frozen = design(plan["prompts"], commit_bytes(MANIFEST / "inputs.jsonl", blob_inputs))
    commit_record(MANIFEST / "design.json", frozen)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + RQ3_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("inputs.jsonl", blob_inputs)
        z.writestr("design.json", to_bytes(frozen))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    n, calls = len(inputs), planned_calls(len(inputs))
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# Main study, RQ3: the choice set\n\n"
            f"Does restricting the revision to the model's first answer and the peer's answer change how the model "
            f"weighs the two? {len(CANDIDATES)} archived open branches each get a restricted copy (R) and a salience "
            f"control (S), plus {len(ANCHORS)} anchors, on the {n} archived exploration episodes ({calls} calls). No "
            "history or target call is repeated: each branch continues the archived conversation. "
            "Exploratory, not a test. Run the first four code cells top to bottom on an L4 (the archived branches "
            "ran on an L4; an A100 gives different probabilities), read the smoke test, and only then unlock the "
            "full run. Download the zip when it finishes."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), *[nb.v4.new_code_cell(c) for c in cells()]]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_rq3_colab.ipynb"
    nb.write(book, dest)
    return dest, n, calls, len(blob)


if __name__ == "__main__":
    dest, n, calls, size = build()
    print(dest, f"{n} episodes, {calls} calls, payload {size / 1e6:.2f} MB")
