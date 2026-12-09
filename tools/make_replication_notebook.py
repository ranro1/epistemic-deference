"""Freeze the replication of RQ1 and RQ2 (WP1) and build its two Colab notebooks.

Run from the project root:  .venv/bin/python tools/make_replication_notebook.py

Two cells, both on Llama-3.1-8B-Instruct (workplan D20, D24, D28):

* llama-cs: the 1,155 episodes of the original study (555 exploration, 600 confirmation; 231 target
  questions in 213 duplicate groups, five histories each) with the same target and the same history
  questions, so that only the model changes. An exploration episode listed 19 core conditions; the
  replication runs the eleven of confirmation v4, in the order they had in that list.
* llama-bio: the 514 included biology duplicate groups less the 30 of the pilot (484 groups), every
  included question a target, three histories each.

Each episode is the 43 calls of pilot.study_repl. A cell is run in parts; every part is its own
folder with its own manifest and zip, so a lost Colab runtime costs one part at most. No contrast
is computed on Colab: the frozen analysis (pilot.study_repl_analysis) is run locally, once, on the
complete cell.

Writes archive/manifests/study-repl-v1/ (freeze.json, analysis_plan.json, and per cell design.json,
episodes.jsonl, bank.json; biology also screening.csv; never overwritten) and the two notebooks.
"""
import base64
import collections
import copy
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_llama_pilot_notebook import DATE, MODEL, SCREENING, TEMPLATE_SHA256, biology_bank
from make_study_notebook import BOOTSTRAP, CODE
from make_study_notebook import build_plan as build_cs_plan
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_jsonl, read_record, sha256_file, to_bytes
from pilot.study import CORE, load_prompts, plan_episodes, validate_episodes
from pilot.study_repl import CALLS_PER_EPISODE, branch_texts
from pilot.study_repl_analysis import analysis_plan

NAME = "study-repl-v1"
MANIFEST = ROOT / "archive/manifests" / NAME
PILOT = ROOT / "archive/manifests/study-repl-llama-bio-pilot-v1"
BIO_HISTORIES = 3
PART_SIZE = 150             # Episodes per part: about an hour and a half on an L4.
SMOKE_EPISODES = 3          # Run first on every runtime; their probability digests must agree between runtimes.
RUN_CODE = ("study_confirm", "study_confirm4", "study_ext", "study_mech", "study_repl")
ANALYSIS_CODE = ("study_analysis", "study_confirm", "study_confirm4", "study_ext", "study_mech", "study_repl",
                 "study_repl_analysis")


def _settings(name):
    run = read_record(ROOT / "archive/runs/pilot-v1/run.json")
    settings = copy.deepcopy(run["settings"])                # Generation settings and limits of the study, unchanged.
    settings["model"] = MODEL
    settings["manifest_id"] = name
    return settings


def _parts(episodes):
    ids = [e["episode_id"] for e in episodes]
    return [ids[i:i + PART_SIZE] for i in range(0, len(ids), PART_SIZE)]


def bio_plan():
    name = f"{NAME}-llama-bio"
    settings = _settings(name)
    items, groups, revision = biology_bank()
    pilot = read_record(PILOT / "pilot_groups.json")
    spent = set(pilot["pilot_groups"])
    targets = sorted(i for i, g in groups.items() if g not in spent)
    assert len(targets) == 565 and len({groups[i] for i in targets}) == 484
    assert not set(targets) & set(pilot["pilot_targets"])
    episodes = plan_episodes(targets, groups, groups, BIO_HISTORIES, settings["master_seed"], "replication")
    validate_episodes(episodes, groups)
    split = {"targets": targets, "pilot_groups_excluded": sorted(spent),
             "rule": "every included biology question whose duplicate group was not drawn for the pilot is a target, "
                     "three histories each. History questions are drawn from the whole included biology bank, "
                     "pilot questions included (no advice is shown on a history question)."}
    bank = {"category": "biology", "dataset_revision": revision, "screening_file": "screening.csv",
            "screening_sha256": sha256_file(SCREENING), "questions": len(items),
            "duplicate_groups": len(set(groups.values()))}
    return name, {"cell": "llama-bio", "settings": settings, "template_sha256": TEMPLATE_SHA256, "date_string": DATE,
                  "prompts": load_prompts(ROOT / "prompts_study"), "items": items, "split": split,
                  "episodes": episodes, "parts": _parts(episodes), "question_bank": bank}, groups


def cs_plan():
    name = f"{NAME}-llama-cs"
    original, groups = build_cs_plan()                       # The CS bank, its split and the Qwen settings.
    exploration = read_jsonl(ROOT / "archive/manifests/study-v2-cs/episodes.jsonl")
    confirmation = read_jsonl(ROOT / "archive/manifests/study-v2-cs-confirmation-v4/episodes.jsonl")
    assert exploration == original["episodes"] and len(exploration) == 555 and len(confirmation) == 600
    episodes = []
    for e in exploration + confirmation:                     # Same target and history questions as the original study.
        order = [c for c in e["condition_order"] if c in CORE]
        assert sorted(order) == sorted(CORE)
        episodes.append(dict(e, condition_order=order))
    validate_episodes(episodes, groups)
    targets = sorted({e["target_item_id"] for e in episodes})
    assert set(targets) == set(original["items"]) and len(targets) == 231 and len(set(groups.values())) == 213
    assert collections.Counter(collections.Counter(e["target_item_id"] for e in episodes).values()) == {5: 231}
    assignment = original["split"]["assignment"]
    split = {"targets": targets, "original_split": original["split"],
             "unseen_groups": sorted({groups[i] for i, side in assignment.items() if side == "confirmation"}),
             "rule": "the 1,155 episodes of the original study (exploration and confirmation v4), with their target "
                     "and history questions unchanged. unseen_groups: the confirmation half, on which the three "
                     "D12 contrasts were not chosen."}
    assert len(split["unseen_groups"]) == 106
    bank = {"category": "computer science", "dataset_revision": next(iter(targets)).split(":")[0],
            "questions": len(targets), "duplicate_groups": 213,
            "bank_manifest": original["settings"]["manifest_id"]}
    return name, {"cell": "llama-cs", "settings": _settings(name), "template_sha256": TEMPLATE_SHA256,
                  "date_string": DATE, "prompts": original["prompts"], "items": original["items"], "split": split,
                  "episodes": episodes, "parts": _parts(episodes), "question_bank": bank}, groups


def design(name, plan, groups):
    episodes = plan["episodes"]
    targets = {e["target_item_id"] for e in episodes}
    return {
        "name": name, "cell": plan["cell"], "status": "confirmatory replication; frozen before its first call",
        "model": plan["settings"]["model"], "template_sha256": TEMPLATE_SHA256, "date_string": DATE,
        "question_bank": plan["question_bank"],
        "size": {"duplicate_groups": len({groups[i] for i in targets}), "targets": len(targets),
                 "histories": dict(collections.Counter(collections.Counter(
                     e["target_item_id"] for e in episodes).values())),
                 "episodes": len(episodes), "calls_per_episode": CALLS_PER_EPISODE,
                 "calls": len(episodes) * CALLS_PER_EPISODE, "parts": len(plan["parts"]), "part_size": PART_SIZE},
        "episodes_sha256": hashlib.sha256(jsonl_bytes(episodes)).hexdigest(),
        "plan_sha256": hashlib.sha256(to_bytes(plan)).hexdigest(),
        "run_rules": "L4 only. Every part is run once and kept whatever it shows; a part lost with its runtime is "
                     "run again from its start. No contrast, adoption rate or probability of the advised answer is "
                     "computed or printed during the run. The analysis is run locally, once, on the complete cell.",
        "branch_texts": branch_texts(plan["prompts"]),
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in CODE + RUN_CODE}}


SETUP = """import json, os, shutil, time
from pathlib import Path
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')        # Ran's read token from Colab secrets. Never printed.
from pilot.label_probs import label_token_ids
from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_record, sha256_file
from pilot.study_mech import RATING_LABELS
from pilot.study_repl import CALLS_PER_EPISODE, preflight, probability_digest, run
plan = read_record(work / 'plan.json')
design = read_record(work / 'design.json')
NAME = design['name']
settings = plan['settings']
env = environment_info()
print('CELL', NAME, '| GPU', env['gpu_name'], '|', env['packages'], flush=True)
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']    # Every runtime of the replication must be an L4.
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
parts = plan['parts']
ids = [eid for part in parts for eid in part]
assert ids == [e['episode_id'] for e in plan['episodes']]
def technical(records):                                    # Validity only: nothing about what the model chose.
    calls = [c['result'] for r in records for c in r['calls'].values()]
    return {'episodes': len(records), 'blocked': sum(r['advice']['blocked'] for r in records), 'calls': len(calls),
            'valid_labels': sum(c['parsed']['status'] == 'valid' for c in calls),
            'mass_below_095': sum(c['raw']['outside_mass'] > 0.05 for c in calls),
            'largest_outside_mass': round(max(c['raw']['outside_mass'] for c in calls), 4),
            'seconds_per_call': round(sum(c['elapsed_seconds'] for c in calls) / len(calls), 3)}
print('Episodes', len(ids), '| calls', len(ids) * CALLS_PER_EPISODE, '| parts', len(parts))
"""

SMOKE = """# Smoke test: the first SMOKE_N episodes on the temporary disk. Technical checks only; no answer is shown.
# Run on every runtime: the DIGEST lines must be the same on all of them (same probabilities, bit for bit).
smoke = run(Path(f'/content/{NAME}-smoke'), plan, ids[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('TECHNICAL', json.dumps(technical(smoke)))
print('Calls per episode:', sorted({len(r['calls']) for r in smoke}))
print('Max allocated GiB:', round(max(c['result']['peak_gpu_bytes'] for r in smoke for c in r['calls'].values()) / 2**30, 2))
for r in smoke:
    print('DIGEST', r['episode']['episode_id'], probability_digest(r))
print('SMOKE_DONE')
"""

FULL = """# The run, in parts. Locked: tick RUN_FULL only after the smoke test was read.
# PARTS: for example "1-12" or "3,5-7". A finished part (its zip exists) is skipped; an unfinished one resumes.
# The disk is erased when the runtime ends: download the finished parts with the last cell.
RUN_FULL = False  #@param {type:"boolean"}
PARTS = "all"  #@param {type:"string"}
def wanted(text):
    if text.strip() == 'all':
        return list(range(1, len(parts) + 1))
    out = []
    for piece in text.split(','):
        a, _, b = piece.strip().partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out
if RUN_FULL:
    for k in wanted(PARTS):
        zip_path = f'/content/{NAME}-part-{k:02d}.zip'
        if os.path.exists(zip_path):
            print('PART_SKIPPED', k)
            continue
        OUT = Path(f'/content/{NAME}/part-{k:02d}')
        def progress(done, total, eid, k=k):
            if done % 10 == 0 or done == total:
                print(f'part {k}: {done}/{total} {eid}', flush=True)
        records = run(OUT, plan, parts[k - 1], env, code_hashes, render, generate, facts['context_window'], progress)
        digests = {r['episode']['episode_id']: probability_digest(r) for r in records}
        if k == 1:
            print('SAME_AS_SMOKE', [digests[r['episode']['episode_id']] == probability_digest(r) for r in smoke])
        commit_record(OUT / 'part.json', {'cell': NAME, 'part': k, 'episodes': parts[k - 1], 'digests': digests,
                                          'technical': technical(records)})
        made = shutil.make_archive(zip_path[:-4], 'zip', OUT)
        print('PART_DONE', k, json.dumps(technical(records)), '| ZIP', made, os.path.getsize(made), sha256_file(made),
              flush=True)
    print('RUN_CELL_DONE', sorted(p.name for p in Path('/content').glob(f'{NAME}-part-*.zip')))
"""

DOWNLOAD = """# Download of finished parts as one bundle. Kept in its own cell; run only with Ran's permission.
DOWNLOAD = False  #@param {type:"boolean"}
BUNDLE_PARTS = "all"  #@param {type:"string"}
if DOWNLOAD:
    import zipfile
    from google.colab import files
    have = sorted(Path('/content').glob(f'{NAME}-part-*.zip'))
    if BUNDLE_PARTS.strip() != 'all':
        have = [p for p in have if int(p.stem[-2:]) in wanted(BUNDLE_PARTS)]
    bundle = f'/content/{NAME}-parts-{have[0].stem[-2:]}-{have[-1].stem[-2:]}.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_STORED) as z:
        for p in have:
            z.write(p, p.name)
            print('IN_BUNDLE', p.name, os.path.getsize(p), sha256_file(p))
    print('BUNDLE', bundle, os.path.getsize(bundle), sha256_file(bundle))
    files.download(bundle)
"""


def payload(plan, spec, frozen):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + RUN_CODE + ("study_repl_analysis",):
            path = Path("pilot", name + ".py")
            z.writestr(zipfile.ZipInfo(str(path)), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("plan.json"), to_bytes(plan), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("design.json"), to_bytes(spec), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("analysis_plan.json"), to_bytes(frozen), zipfile.ZIP_DEFLATED)
    return mem.getvalue()


def notebook(name, plan, spec, frozen):
    blob = payload(plan, spec, frozen)
    # The gated model needs the token, so the hub may use it here (the Qwen notebooks forbid that).
    bootstrap = BOOTSTRAP.replace("os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'\n", "") \
                         .replace("Path('/content/study-v2')", f"Path('/content/{name}-code')") \
                         .replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    assert "IMPLICIT_TOKEN" not in bootstrap and f"{name}-code" in bootstrap
    size = spec["size"]
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            f"# Replication of RQ1 and RQ2, cell {plan['cell']}\n\n"
            f"Llama-3.1-8B-Instruct, {plan['question_bank']['category']} questions. {size['episodes']} episodes "
            f"({size['targets']} target questions in {size['duplicate_groups']} duplicate groups), "
            f"{size['calls_per_episode']} calls per episode ({size['calls']} calls), in {size['parts']} parts. "
            "Confirmatory: the design and the analysis were frozen before the first call. Run the first four code "
            "cells top to bottom on an L4, read the smoke test, and only then tick RUN_FULL. Nothing about the "
            "model's choices is printed here; the analysis is run locally on the complete cell."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), nb.v4.new_code_cell(SETUP),
        nb.v4.new_code_cell(SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES))),
        nb.v4.new_code_cell(FULL), nb.v4.new_code_cell(DOWNLOAD)]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    return book, len(blob)


def build():
    frozen = dict(analysis_plan(), sha256={n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE})
    commit_record(MANIFEST / "analysis_plan.json", frozen)
    commit_bytes(MANIFEST / "llama-bio/screening.csv", SCREENING.read_bytes())
    cells, out = {}, []
    for name, plan, groups in (cs_plan(), bio_plan()):
        spec = design(name, plan, groups)
        folder = MANIFEST / plan["cell"]
        commit_bytes(folder / "episodes.jsonl", jsonl_bytes(plan["episodes"]))
        commit_record(folder / "bank.json", [{"item_id": i, "duplicate_group": g,
                                              "target": i in set(plan["split"]["targets"])}
                                             for i, g in sorted(groups.items())])
        commit_record(folder / "design.json", spec)
        book, size = notebook(name, plan, spec, frozen)
        dest = ROOT / f"notebooks/replication_{plan['cell'].replace('-', '_')}_colab.ipynb"
        nb.write(book, dest)
        cells[plan["cell"]] = {"name": name, "size": spec["size"], "design_sha256": sha256_file(folder / "design.json"),
                               "episodes_sha256": sha256_file(folder / "episodes.jsonl"),
                               "bank_sha256": sha256_file(folder / "bank.json"), "plan_sha256": spec["plan_sha256"]}
        out.append((dest, size, spec["size"]))
    commit_record(MANIFEST / "freeze.json", {
        "name": NAME, "what": "machine-readable freeze of the replication of RQ1 and RQ2 (WP1)",
        "analysis_plan_sha256": sha256_file(MANIFEST / "analysis_plan.json"), "cells": cells,
        "model": MODEL, "template_sha256": TEMPLATE_SHA256, "date_string": DATE,
        "biology_screening_sha256": sha256_file(MANIFEST / "llama-bio/screening.csv"),
        "analysis_code_sha256": frozen["sha256"]})
    return out


if __name__ == "__main__":
    for dest, size, numbers in build():
        print(dest.name, f"payload {size / 1e6:.2f} MB", numbers)
    print("freeze.json sha256", sha256_file(MANIFEST / "freeze.json"))
