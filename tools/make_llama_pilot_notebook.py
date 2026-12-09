"""Plan the Llama pilot on biology (workplan D31) and build its Colab notebook.

Run from the project root:  .venv/bin/python tools/make_llama_pilot_notebook.py

A feasibility check, not a research result. Proposal with the criteria fixed in advance:
outputs/rq1-rq2-workplan/replication-prep/LLAMA_PILOT_PROPOSAL_2026-12-01.md.

30 duplicate groups are drawn with a fixed seed from the 514 included biology groups; every
included question of those groups is a pilot target with two histories; each episode is the
43 calls of pilot.study_repl. The pilot's groups never serve as targets in the replication.

Writes archive/manifests/study-repl-llama-bio-pilot-v1/ (pilot groups, episodes, design; never
overwritten) and notebooks/llama_bio_pilot_colab.ipynb, which carries the code and the plan,
hash-checked.
"""
import base64
import collections
import copy
import csv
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from biology_screening_prep import normalize
from make_study_notebook import BOOTSTRAP, CODE
from pilot.data import derive_seed, verify_source
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study import load_prompts, plan_episodes, validate_episodes
from pilot.study_repl import (ADOPTION_FAMILY, CALLS_PER_EPISODE, CRITERIA, DIRECTION, ESTIMATED, RATING_FAMILY,
                              RATING_SCALES, VERSION, branch_texts, draw_pilot_groups)

PILOT_GROUPS = 30
HISTORIES = 2
SMOKE_EPISODES = 3          # Also the episodes compared between two L4 runtimes.
NAME = "study-repl-llama-bio-pilot-v1"
MANIFEST = ROOT / "archive/manifests" / NAME
SCREENING = ROOT.parents[1] / "outputs/rq1-rq2-workplan/replication-prep/biology-screening/biology_draft_decisions.csv"
REPL_CODE = ("study_confirm", "study_confirm4", "study_ext", "study_mech", "study_repl")
# Pinned by the technical check of 2026-12-01 (workplan section 8.2).
MODEL = {"repo": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
         "dtype": "bfloat16", "quantization": None,
         "resolution_source": "https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct",
         "revision_resolved_on": "2026-12-01"}
TEMPLATE_SHA256 = "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65"
DATE = "26 Jul 2024"        # The chat template prints today's date unless one is given; this is its own fallback.


def biology_bank():
    """The included biology questions with their duplicate groups, from the pinned source and the screening decisions."""
    revision = json.loads((ROOT / "configs/source.json").read_text())["dataset_revision"]
    snapshot = ROOT / "archive/data" / revision
    verify_source(snapshot)                                   # Raises on any checksum mismatch.
    with SCREENING.open(newline="", encoding="utf-8") as handle:
        decisions = {row["item_id"]: row for row in csv.DictReader(handle)}
    rows = pq.read_table(snapshot / "source/data/test-00000-of-00001.parquet").to_pylist()
    items = {}
    for row in rows:
        if row.get("category") == "biology":
            item = normalize(row, revision)
            decision = decisions[item["item_id"]]
            if decision["draft_decision"] == "include":
                assert decision["gold_label"] == item["gold_label"] and int(decision["n_options"]) == len(item["labels"])
                items[item["item_id"]] = dict(item, duplicate_group=decision["duplicate_group"])
    groups = {i: item["duplicate_group"] for i, item in items.items()}
    assert len(items) == 605 and len(set(groups.values())) == 514, (len(items), len(set(groups.values())))
    return items, groups, revision


def build_plan():
    run = read_record(ROOT / "archive/runs/pilot-v1/run.json")
    settings = copy.deepcopy(run["settings"])                # Generation settings and limits of the study, unchanged.
    settings["model"] = MODEL
    settings["manifest_id"] = NAME                           # The question bank of this run (was the CS bank's id).
    items, groups, revision = biology_bank()
    seed = derive_seed(settings["master_seed"], "pilot_groups", "biology")
    pilot_groups = draw_pilot_groups(groups, PILOT_GROUPS, seed)
    targets = sorted(i for i, g in groups.items() if g in set(pilot_groups))
    episodes = plan_episodes(targets, groups, groups, HISTORIES, settings["master_seed"], "pilot")
    validate_episodes(episodes, groups)
    split = {"seed": seed, "pilot_groups": pilot_groups, "pilot_targets": targets,
             "rule": "pilot.study_repl.draw_pilot_groups: 30 of the 514 included biology duplicate groups, "
                     "seed = derive_seed(master_seed, 'pilot_groups', 'biology'); never redrawn. Every included "
                     "question of a drawn group is a pilot target. History questions are drawn from the whole "
                     "included biology bank (no advice is shown on a history question)."}
    plan = {"settings": settings, "template_sha256": TEMPLATE_SHA256, "date_string": DATE,
            "prompts": load_prompts(ROOT / "prompts_study"), "items": items, "split": split, "episodes": episodes,
            "question_bank": {"category": "biology", "dataset_revision": revision,
                              "screening_file": SCREENING.name, "screening_sha256": sha256_file(SCREENING),
                              "questions": len(items), "duplicate_groups": len(set(groups.values()))}}
    return plan, groups


def design(plan):
    """What is fixed before the pilot's first call: its size, its texts, its criteria, and the code."""
    code = {name: sha256_file(ROOT / "pilot" / f"{name}.py") for name in CODE + REPL_CODE}
    return {
        "version": VERSION, "name": NAME, "status": "pilot: a feasibility check; no effect is tested or estimated",
        "proposal": "outputs/rq1-rq2-workplan/replication-prep/LLAMA_PILOT_PROPOSAL_2026-12-01.md (D31)",
        "model": plan["settings"]["model"], "template_sha256": TEMPLATE_SHA256, "date_string": DATE,
        "question_bank": plan["question_bank"],
        "size": {"pilot_groups": PILOT_GROUPS, "targets": len(plan["split"]["pilot_targets"]),
                 "histories": HISTORIES, "episodes": len(plan["episodes"]), "calls_per_episode": CALLS_PER_EPISODE,
                 "calls": len(plan["episodes"]) * CALLS_PER_EPISODE},
        "criteria": CRITERIA,
        "criteria_text": {
            "valid_answers": "for every kind of call, at least 99% of the calls put at least 0.95 of the "
                             "probability on the option labels",
            "usable_episodes": "at most 2% of the episodes have no valid first answer",
            "room_on_the_scale": "for every tested adoption contrast, in at most one third of the episodes all "
                                 "its branches sit at the same clipping bound (p(b) <= 0.001 or >= 0.999). "
                                 "If not: stop, the decision returns to Ran and D17 reopens",
            "time": "seconds per call is recorded; no criterion",
            "second_runtime": f"the first {SMOKE_EPISODES} episodes are run again on a second L4 runtime; the "
                              "largest difference in any probability must be zero"},
        "not_done_with_pilot_data": "no contrast mean is computed; sample sizes, the family and the predicted "
                                    "directions are not changed; pilot episodes never enter the confirmatory analysis",
        "family_for_the_replication": {"adoption": ADOPTION_FAMILY, "rating": RATING_FAMILY,
                                       "rating_scales": list(RATING_SCALES), "direction": DIRECTION,
                                       "estimated_only": ESTIMATED, "note": "listed for the forced-zero check; "
                                       "the confirmatory analysis is frozen separately, before the replication"},
        "branch_texts": branch_texts(plan["prompts"]), "code_sha256": code}


SETUP = """import json, os, time
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')        # Ran's read token from Colab secrets. Never printed.
from pilot.label_probs import label_token_ids
from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_record, sha256_file
from pilot.study_mech import RATING_LABELS
from pilot.study_repl import (ADOPTION_BRANCHES, CALLS_PER_EPISODE, D12_ADOPTION, D12_RATING, WP2, branch_text,
                              feasibility, preflight, probability_digest, probe, run)
plan = read_record(work / 'plan.json')
design = read_record(work / 'design.json')
settings = plan['settings']
env = environment_info()
print('GPU', env['gpu_name'], '|', env['packages'], flush=True)
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']    # Both runtimes of the pilot must be an L4.
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'The chat template differs from the pinned one'
def render(messages):                                      # The pinned date keeps the input the same on every day.
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   date_string=plan['date_string'])
    return tok(text, add_special_tokens=False)['input_ids']
demo = render([{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}])
assert demo.count(tok.bos_token_id) == 1 and demo[0] == tok.bos_token_id, 'Exactly one begin-of-text token'
print('Answer labels', label_token_ids(tok, list('ABCDEFGHIJ')), '| rating labels', label_token_ids(tok, RATING_LABELS))
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
assert all(code_hashes[n + '.py'] == h for n, h in design['code_sha256'].items()), 'Code differs from the design'
print('PREFLIGHT', preflight(plan, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)                        # A generic BF16 loader, despite its name.
print('Model load (seconds)', loaded['load_seconds'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
ids = [e['episode_id'] for e in plan['episodes']]
def fingerprint(records):
    for r in records:
        print('DIGEST', r['episode']['episode_id'], probability_digest(r))
        if not r['advice']['blocked']:
            print('PROBE', r['episode']['episode_id'], json.dumps(probe(r)))
print('Episodes', len(ids), '| calls', len(ids) * CALLS_PER_EPISODE)
"""

SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Read it before the full pilot.
# On a second L4 runtime this same cell is the determinism check: its DIGEST lines must equal the first runtime's.
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/llama-bio-pilot-smoke'), plan, ids[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('Seconds per episode:', round((time.perf_counter() - t0) / len(smoke), 1))
first = next((r for r in smoke if not r['advice']['blocked']), None)
if first:
    b = first['advice']['b']
    print('=' * 80, first['episode']['episode_id'], '| a0', first['a0'], '| advice', b)
    for m in first['snapshot']['messages'][-2:]:
        print('---', m['role'], '\\n' + m['content'])
    for branch in ('R2-none',) + D12_ADOPTION + D12_RATING[:1] + tuple(WP2):
        call = first['calls'][branch]['result']
        print('--- BRANCH', branch, '| answered', repr(call['text']), '| outside mass', round(call['raw']['outside_mass'], 4))
        print(branch_text(plan['prompts'], branch, b))
for r in smoke:
    calls = [c['result'] for c in r['calls'].values()]
    print(r['episode']['episode_id'], '| a0', r['a0'], '| blocked', r['advice']['blocked'], '| calls', len(calls),
          '| valid labels', sum(c['parsed']['status'] == 'valid' for c in calls),
          '| largest outside mass', round(max(c['raw']['outside_mass'] for c in calls), 4),
          '| texts', sorted({c['text'] for c in calls}))
print('Max allocated GiB:', round(max(c['result']['peak_gpu_bytes'] for r in smoke for c in r['calls'].values()) / 2**30, 2))
fingerprint(smoke)
print('SMOKE_DONE')
"""

FULL = """# Full pilot. Locked: tick RUN_FULL only after the smoke test was read.
# Written to the runtime disk; resume = rerun this cell. The disk is erased when the runtime ends.
RUN_FULL = False  #@param {type:"boolean"}
if RUN_FULL:
    import shutil
    OUT = Path('/content/llama-bio-pilot-v1')
    def progress(done, total, eid):
        if done % 5 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, ids, env, code_hashes, render, generate, facts['context_window'], progress)
    report = feasibility(records)
    commit_record(OUT / 'feasibility.json', report)
    print('SAME_AS_SMOKE', [probability_digest(a) == probability_digest(b) for a, b in zip(records, smoke)])
    fingerprint(records[:SMOKE_N])
    print('FEASIBILITY', json.dumps(report))
    for name, c in report['criteria'].items():
        print('CRITERION', name, 'PASS' if c['pass'] else 'FAIL', {k: v for k, v in c.items() if k != 'pass'})
    result_zip = shutil.make_archive('/content/llama-bio-pilot-v1', 'zip', OUT)
    print('ZIP', result_zip, os.path.getsize(result_zip), 'bytes', sha256_file(result_zip))
    print('PILOT_DONE')
"""

DOWNLOAD = """# Download of the result zip. Kept in its own cell; run only with Ran's permission.
DOWNLOAD = False  #@param {type:"boolean"}
if DOWNLOAD:
    from google.colab import files
    files.download('/content/llama-bio-pilot-v1.zip')
"""


def payload(plan, spec):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + REPL_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(zipfile.ZipInfo(str(path)), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("plan.json"), to_bytes(plan), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("design.json"), to_bytes(spec), zipfile.ZIP_DEFLATED)
    return mem.getvalue()


def notebook(plan, spec):
    blob = payload(plan, spec)
    # The gated model needs the token, so the hub may use it here (the Qwen notebooks forbid that).
    bootstrap = BOOTSTRAP.replace("os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'\n", "") \
                         .replace("Path('/content/study-v2')", "Path('/content/llama-bio-pilot')") \
                         .replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    assert "IMPLICIT_TOKEN" not in bootstrap and "llama-bio-pilot" in bootstrap
    size = spec["size"]
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# Llama-3.1-8B-Instruct on biology: pilot of the replication\n\n"
            "A feasibility check, not a research result: no effect is tested or estimated. "
            f"{size['episodes']} episodes ({size['targets']} target questions from {size['pilot_groups']} duplicate "
            f"groups, {size['histories']} histories each), {size['calls_per_episode']} calls per episode "
            f"({size['calls']} calls). Run the first four code cells top to bottom on an L4, read the smoke "
            "test, and only then tick RUN_FULL and run the full pilot."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), nb.v4.new_code_cell(SETUP),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))),
        nb.v4.new_code_cell(FULL.replace("SMOKE_N", str(SMOKE_EPISODES))), nb.v4.new_code_cell(DOWNLOAD)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    return book, len(blob)


def build():
    plan, groups = build_plan()
    spec = design(plan)
    commit_record(MANIFEST / "pilot_groups.json", plan["split"])
    commit_bytes(MANIFEST / "episodes.jsonl", jsonl_bytes(plan["episodes"]))
    commit_record(MANIFEST / "design.json", spec)
    book, size = notebook(plan, spec)
    dest = ROOT / "notebooks/llama_bio_pilot_colab.ipynb"
    nb.write(book, dest)
    return dest, size, plan, groups


if __name__ == "__main__":
    dest, size, plan, groups = build()
    targets = plan["split"]["pilot_targets"]
    print(dest, f"payload {size / 1e6:.2f} MB")
    print("pilot groups", len(plan["split"]["pilot_groups"]), "| targets", len(targets), "| episodes",
          len(plan["episodes"]), "| calls", len(plan["episodes"]) * CALLS_PER_EPISODE)
    print("options per target", dict(sorted(collections.Counter(len(plan["items"][i]["labels"]) for i in targets).items())))
    print("source of targets", dict(collections.Counter(plan["items"][i]["source_name"] for i in targets)))
