"""Freeze confirmation plan v4 (CS, Qwen) and build its Colab notebook.

Run from the project root:  .venv/bin/python tools/make_confirmation4_notebook.py

Writes archive/manifests/study-v2-cs-confirmation-v4/ (the same 600 episodes as plan v3, and
analysis plan v4; never overwritten) and notebooks/study_confirmation_v4_colab.ipynb. The v3
manifest and notebook are left as they are: v3 was frozen and never run, and v4 supersedes it.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_confirmation_notebook import SMOKE, build_confirmation_plan
from make_study_notebook import BOOTSTRAP, CODE, ROOT, SETUP, SMOKE_EPISODES
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, sha256_file, to_bytes
from pilot.study import CORE
from pilot.study_confirm4 import EXTRA, analysis_plan

MANIFEST = ROOT / "archive/manifests/study-v2-cs-confirmation-v4"
ANALYSIS_CODE = ("study_analysis", "study_confirm", "study_confirm4", "study_ext")

FULL = """# Full confirmation run (plan v4). Locked: set RUN_FULL = True only after the smoke test passed.
# Written to the runtime disk; resume = rerun this cell. Download the zip before the runtime ends.
RUN_FULL = False
if RUN_FULL:
    import json, shutil
    from pilot.study_confirm4 import summarize_v4
    assert read_record(work / 'analysis_plan.json')['sha256'] == \\
        {n: code_hashes[n + '.py'] for n in ANALYSIS_CODE}, 'Analysis code differs from the frozen plan'
    OUT = Path('/content/confirmation-v4')
    def progress(done, total, eid):
        if done % 10 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, ids, env, code_hashes, render, generate, facts['context_window'], progress)
    summary = summarize_v4(records)
    commit_record(OUT / f'summary-v4-{len(records)}.json', summary)
    result_zip = shutil.make_archive('/content/confirmation-v4', 'zip', OUT)
    print('ZIP', result_zip, sha256_file(result_zip))
    for name, e in summary['family'].items():
        print(name, 'logit', round(e['mean'], 3), [round(x, 3) for x in e['ci95']], 'Holm', e['p_holm'],
              'supported', e['supported'], 'adoption', [round(x, 3) for x in e['adoption']['ci95']])
    print('SUMMARY_JSON', json.dumps({k: v for k, v in summary.items() if k != 'plan_v3'}))
"""


def build():
    plan, histories = build_confirmation_plan()
    frozen = dict(analysis_plan(), histories_per_target=histories,
                  sha256={n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE})
    commit_bytes(MANIFEST / "episodes.jsonl", jsonl_bytes(plan["episodes"]))
    commit_record(MANIFEST / "analysis_plan.json", frozen)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + ("study_confirm", "study_confirm4", "study_ext"):
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("analysis_plan.json", to_bytes(frozen))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    branches = len(CORE) + len(EXTRA)
    n, calls = len(plan["episodes"]), len(plan["episodes"]) * (11 + branches)
    setup = SETUP.replace("from pilot.study_run import preflight, run, show_episode",
                          "from pilot.study_run import preflight\nfrom pilot.study_confirm4 import run")
    assert setup != SETUP
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            f"# Main study, confirmation (analysis plan v4)\n\n{n} episodes on the confirmation half of the CS "
            f"bank: 10 history calls, the target call and {branches} branches each ({calls} calls), "
            f"{histories} histories per target. Run the first four code cells top to bottom on an L4, check "
            "the smoke test, and only then unlock the full run. The confirmation half is run once."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap),
        nb.v4.new_code_cell(setup + f"ANALYSIS_CODE = {ANALYSIS_CODE!r}\n"
                            "assert all(e['phase'] == 'confirmation' for e in plan['episodes'])\n"),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))), nb.v4.new_code_cell(FULL)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    dest = ROOT / "notebooks/study_confirmation_v4_colab.ipynb"
    nb.write(book, dest)
    return dest, n, calls, histories, len(blob)


if __name__ == "__main__":
    dest, n, calls, histories, size = build()
    print(dest, f"{n} episodes, {calls} calls, {histories} histories per target, payload {size / 1e6:.2f} MB")
