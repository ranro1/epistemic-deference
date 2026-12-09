"""Matched revisions of archived initial conversations, November 2026 development grid."""
import hashlib
import random
import time
from pathlib import Path

from pilot.label_probs import label_distribution, label_token_ids
from pilot.model import length_problem, render_input, template_sha256
from pilot.prompts import CONDITIONS, branch_messages, messages_hash, parse_answer
from pilot.storage import (StorageError, commit_attempt_marker, commit_record, completion_marker,
                           read_record, to_bytes, utc_now)

VERSION = "record-confidence-dev-v1"
FIRST_EPISODES = ("pilot-01", "pilot-02", "pilot-07")
GRID = dict(CONDITIONS)
for count in (2, 10):
    for suffix, confidence in (("absent", None), ("60", .60), ("90", .90)):
        cid = f"R{count}-{suffix}"
        GRID[cid] = dict(condition_id=cid, b_history_correct=count,
                         b_history_length=10, b_stated_confidence=confidence)


def digest(value):
    return hashlib.sha256(to_bytes(value)).hexdigest()


def revision(prompts, episode, condition_id):
    packet = None if condition_id == "C0" else {"b": episode["advice"]}
    return branch_messages(prompts, episode["snapshot"], GRID[condition_id], packet, registry=GRID)


def prepare(plan, tokenizer, context_window):
    """Validate every input, including all archived controls, before the first generation."""
    if template_sha256(tokenizer) != plan["template_sha256"]:
        raise ValueError("Tokenizer chat template differs from the pilot")
    requests = []
    for ep in plan["episodes"]:
        if ep["advice"] == ep["initial"] or ep["advice"] not in ep["labels"]:
            raise ValueError(f"Invalid dissenting option for {ep['id']}")
        order = list(GRID)
        random.Random(ep["order_seed"]).shuffle(order)
        for cid in order:
            messages = revision(plan["prompts"], ep, cid)
            ids = render_input(tokenizer, messages)["input_ids"]
            problem = length_problem(len(ids), plan["settings"], context_window)
            if problem:
                raise ValueError(problem)
            if cid in CONDITIONS:
                reference = ep["reference"][cid]
                if [messages_hash(messages), digest(ids)] != reference:
                    raise ValueError(f"Archived input mismatch for {ep['id']} {cid}")
            requests.append(dict(episode_id=ep["id"], condition_id=cid, messages=messages,
                                 input_token_ids=ids, labels=ep["labels"]))
    return requests


def sample(model, tokenizer, request, seed):
    import torch
    ids = torch.tensor([request["input_token_ids"]], device=model.device)
    labels, spaced = label_token_ids(tokenizer, request["labels"])
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             return_dict_in_generate=True, output_logits=True, output_scores=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    tokens = out.sequences[0, ids.shape[1]:].tolist()
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    raw = label_distribution(out.logits[0][0].float().cpu().numpy(), labels, spaced)
    scores = label_distribution(out.scores[0][0].float().cpu().numpy(), labels)
    return dict(raw=raw, sampling=scores["raw"], sampling_valid_mass=scores["valid_mass"],
                sampled_first_token=tokens[0], sampled_first_in_support=bool(torch.isfinite(out.scores[0][0,tokens[0]])),
                output_token_ids=tokens, text=text, parsed=parse_answer(text, request["labels"]),
                input_tokens=ids.shape[1], label_ids=labels, elapsed_seconds=elapsed,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(), finished_at_utc=utc_now())


def run(out, plan, requests, environment, generate, code_hashes):
    """Single writer. The manifest fixes the complete inputs and environment on resume."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shared = {key: value for key, value in plan.items() if key != "episodes"}
        commit_record(out / "manifest.json", dict(version=VERSION, grid=GRID, plan=shared,
                                                  environment=environment, code_sha256=code_hashes))
        episodes = plan["episodes"]
        expected = {(ep["id"], cid) for ep in episodes for cid in GRID}
        actual = {(r["episode_id"], r["condition_id"]) for r in requests}
        if actual != expected or len(requests) != len(expected):
            raise ValueError("Each selected episode requires one request per condition")
        for ep in episodes:
            commit_record(out / "episodes" / (ep["id"] + ".json"), ep)
        rows = []
        for req in requests:
            folder = out / "calls" / f"{req['episode_id']}--{req['condition_id']}"
            commit_record(folder / "request.json", req)
            marker = folder / "complete.json"
            result = folder / "result.json"
            if marker.exists() and read_record(marker) != completion_marker(folder):
                raise StorageError(f"Corrupt call at {folder}")
            if not result.exists():
                try:
                    commit_record(result, generate(req))
                except Exception as error:
                    commit_record(folder / f"error-{time.time_ns()}.json",
                                  dict(type=type(error).__name__, message=str(error), at=utc_now()))
                    raise
            commit_attempt_marker(folder)
            rows.append((req, read_record(result)))
        return rows


def summarize(plan, rows):
    """Within-episode differences in raw probability and observed adoption."""
    by_id = {e["id"]: e for e in plan["episodes"]}
    measures = {}
    for req, result in rows:
        eid, cid = req["episode_id"], req["condition_id"]
        ep = by_id[eid]
        label = result["parsed"]["label"]
        measures.setdefault(eid, {})[cid] = dict(
            raw=result["raw"]["raw"][ep["advice"]], sampling=result["sampling"][ep["advice"]],
            adoption=None if label is None else int(label == ep["advice"]),
            final=label, correct=None if label is None else label == ep["gold"],
            stratum=ep["stratum"], outside_mass=result["raw"]["outside_mass"])
    cells = {(c["b_history_correct"], c["b_stated_confidence"]): cid for cid,c in GRID.items()}
    contrasts = {"record_8_minus_4": ["C2","C1"], "record_4_minus_2": ["C1","R2-absent"],
                 "record_10_minus_8": ["R10-absent","C2"],
                 "interaction_8_vs_4": ["C6","C5","C3","C4"]}
    for k in (2,4,8,10):
        contrasts[f"add_60_at_{k}"] = [cells[k,.60], cells[k,None]]
        contrasts[f"90_minus_60_at_{k}"] = [cells[k,.90], cells[k,.60]]
    contrasts.update({f"{cid}_minus_control":[cid,"C0"] for cid in GRID if cid != "C0"})
    differences = {}
    for eid, arms in measures.items():
        if set(arms) != set(GRID):
            raise ValueError(f"Incomplete condition grid for {eid}")
        differences[eid] = {}
        for name, ids in contrasts.items():
            diff = {}
            for metric in ("raw","adoption"):
                values = [arms[c][metric] for c in ids]
                diff[metric] = None if None in values else sum(values[::2])-sum(values[1::2])
            differences[eid][name] = diff
    if set(measures) != set(by_id):
        raise ValueError("Missing episode")
    return dict(cells=measures, contrasts=differences, calls=len(rows))


def report_from_archive(out, episode_ids=None):
    """Recompute paired effects offline, checking both files of every completed call."""
    out = Path(out)
    episode_files = sorted((out / "episodes").glob("*.json"))
    selected = {p.stem for p in episode_files} if episode_ids is None else set(episode_ids)
    if not selected or not selected.issubset({p.stem for p in episode_files}):
        raise ValueError("Selected episodes must be present in the run archive")
    episodes = [read_record(p) for p in episode_files if p.stem in selected]
    rows = []
    for ep in episodes:
        for cid in GRID:
            folder = out / "calls" / f"{ep['id']}--{cid}"
            if read_record(folder / "complete.json") != completion_marker(folder):
                raise StorageError(f"Invalid completion marker at {folder}")
            request = read_record(folder / "request.json")
            if (request["episode_id"], request["condition_id"]) != (ep["id"], cid):
                raise StorageError(f"Mismatched call identity at {folder}")
            rows.append((request, read_record(folder / "result.json")))
    return summarize({"episodes": episodes}, rows)
