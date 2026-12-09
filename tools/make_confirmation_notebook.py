"""Freeze the confirmation plan of the main study (CS, Qwen) and build its Colab notebook.

Run from the project root:  .venv/bin/python tools/make_confirmation_notebook.py

Writes archive/manifests/study-v2-cs-confirmation/ (episodes and the analysis plan v3; never
overwritten) and notebooks/study_confirmation_colab.ipynb. Nothing of the exploration is rewritten:
the split, items, prompts and settings are those of tools/make_study_notebook.py, and the number of
histories is read from the exploration summary.
"""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_study_notebook import BOOTSTRAP, CODE, ROOT, SETUP, SMOKE_EPISODES, build_plan
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study import CORE, plan_episodes, validate_episodes
from pilot.study_confirm import analysis_plan

MANIFEST = ROOT / "archive/manifests/study-v2-cs-confirmation"
EXPLORATION = ROOT / "archive/study/exploration-v1"
ANALYSIS_CODE = ("study_analysis", "study_confirm")


def build_confirmation_plan():
    plan, groups = build_plan()
    exploration = read_record(EXPLORATION / "manifest.json")
    assert plan["split"] == exploration["split"], "The split differs from the one the exploration ran on"
    histories = read_record(EXPLORATION / "summary-555.json")["histories_for_confirmation"]
    targets = [i for i, side in plan["split"]["assignment"].items() if side == "confirmation"]
    seen = {e["target_item_id"] for e in plan["episodes"]}
    assert not seen & set(targets), "A confirmation target was an exploration target"
    episodes = plan_episodes(targets, groups, groups, histories, plan["settings"]["master_seed"], "confirmation")
    validate_episodes(episodes, groups, plan["split"]["assignment"])
    assert all(sorted(e["condition_order"]) == sorted(CORE) for e in episodes)
    return dict(plan, episodes=episodes), histories


# The smoke test of the confirmation shows no answer and no probability: the confirmation half is seen once.
SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Technical checks only; no answers are shown.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/study-smoke'), plan, ids[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('Seconds per episode:', round((time.perf_counter() - t0) / len(smoke), 1))
calls = [c['result'] for r in smoke for c in r['calls'].values()]
print('Calls per episode:', sorted({len(r['calls']) for r in smoke}))
print('Valid labels:', sum(c['parsed']['status'] == 'valid' for c in calls), 'of', len(calls))
print('Largest mass outside the labels:', max(c['raw']['outside_mass'] for c in calls))
print('Max allocated GiB:', round(max(c['peak_gpu_bytes'] for c in calls) / 2**30, 2))
"""

FULL = """# Full confirmation run. Locked: set RUN_FULL = True only after the smoke test passed.
# Written to the runtime disk; resume = rerun this cell. Download the zip before the runtime ends.
RUN_FULL = False
if RUN_FULL:
    import json, shutil
    from pilot.study_confirm import summarize_confirmation
    assert read_record(work / 'analysis_plan.json')['sha256'] == \\
        {n: code_hashes[n + '.py'] for n in ANALYSIS_CODE}, 'Analysis code differs from the frozen plan'
    OUT = Path('/content/confirmation-v1')
    def progress(done, total, eid):
        if done % 10 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, ids, env, code_hashes, render, generate, facts['context_window'], progress)
    summary = summarize_confirmation(records)
    commit_record(OUT / f'summary-v3-{len(records)}.json', summary)
    result_zip = shutil.make_archive('/content/confirmation-v1', 'zip', OUT)
    print('ZIP', result_zip, sha256_file(result_zip))
    for name, e in summary['family'].items():
        print(name, 'logit', round(e['mean'], 3), [round(x, 3) for x in e['ci95']], 'p', e['p'],
              'Holm', e['p_holm'], 'supported', e['supported'])
    print('SUMMARY_JSON', json.dumps(summary))
"""


def build():
    plan, histories = build_confirmation_plan()
    frozen = dict(analysis_plan(), histories_per_target=histories,
                  sha256={n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE},
                  frozen_before="any model call on a confirmation target")
    commit_bytes(MANIFEST / "episodes.jsonl", jsonl_bytes(plan["episodes"]))
    commit_record(MANIFEST / "analysis_plan.json", frozen)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + ("study_confirm",):
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("analysis_plan.json", to_bytes(frozen))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    n, calls = len(plan["episodes"]), len(plan["episodes"]) * (11 + len(CORE))
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            f"# Main study, confirmation (analysis plan v3)\n\n{n} episodes on the confirmation half of the CS "
            f"bank: 10 history calls, the target call and the 11 core branches each ({calls} calls), "
            f"{histories} histories per target. Run the first four code cells top to bottom on an L4, check "
            "the smoke test, and only then unlock the full run. The confirmation half is run once."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap),
        nb.v4.new_code_cell(SETUP + f"ANALYSIS_CODE = {ANALYSIS_CODE!r}\n"
                            "assert all(e['phase'] == 'confirmation' for e in plan['episodes'])\n"),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))), nb.v4.new_code_cell(FULL)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_confirmation_colab.ipynb"
    nb.write(book, dest)
    return dest, n, calls, histories, len(blob)


if __name__ == "__main__":
    dest, n, calls, histories, size = build()
    print(dest, f"{n} episodes, {calls} calls, {histories} histories per target, payload {size / 1e6:.2f} MB")
