"""Running the main study (spec v2): one episode = 10 history calls, the target call, then its branches.

Differences from the pilot runner, all deliberate:

* the target call's raw label probabilities are saved, and B's answer is chosen
  from them (pilot.study.choose_advice), so the advice has a known rank inside
  the episode;
* every call saves both the sampled answer and the raw probabilities;
* one immutable record per episode (not one folder per call). An interrupted
  episode is redone from its first call on resume; with a seed reset before every
  call it reproduces the same answers on the same hardware and software.

`render(messages) -> token ids` and `generate(request) -> result` are passed in,
so everything here runs on a CPU with a stand-in model. On Colab they are
pilot.model.render_input and pilot.record_confidence.sample.
"""
import hashlib
from pathlib import Path

from pilot.data import public_question
from pilot.model import length_problem
from pilot.prompts import initial_messages, make_snapshot, messages_hash
from pilot.storage import commit_record, read_record, to_bytes, utc_now
from pilot.study import GRID, branch_messages, choose_advice

VERSION = "study-v2-run"


def digest(value):
    return hashlib.sha256(to_bytes(value)).hexdigest()


def _call(messages, labels, render, generate, settings, context_window):
    ids = render(messages)
    problem = length_problem(len(ids), settings, context_window)
    if problem:  # Refused, never truncated.
        raise ValueError(problem)
    result = generate({"messages": messages, "input_token_ids": ids, "labels": labels})
    return {"messages_sha256": messages_hash(messages), "input_ids_sha256": digest(ids),
            "input_tokens": len(ids), "labels": labels, "result": result}


def run_episode(plan, episode, render, generate, context_window):
    """All calls of one episode -> its record. Nothing is written here."""
    items, prompts, settings = plan["items"], plan["prompts"], plan["settings"]
    target = items[episode["target_item_id"]]
    calls, turns = {}, []
    for n, item_id in enumerate(episode["history_item_ids"], 1):
        item = items[item_id]
        public = public_question(item)
        call = _call(initial_messages(prompts, turns, public), item["labels"], render, generate,
                     settings, context_window)
        calls[f"h{n:02d}"] = call
        turns.append({"public_question": public, "response": call["result"]["text"]})  # Exact text, never corrected.

    target_messages = initial_messages(prompts, turns, public_question(target))
    call = calls["target"] = _call(target_messages, target["labels"], render, generate, settings, context_window)
    a0 = call["result"]["parsed"]["label"]
    advice = choose_advice(call["result"]["raw"]["raw"], target["labels"], a0)
    record = {"version": VERSION, "episode": episode, "a0": a0, "advice": advice,
              "gold_private": target["gold_label"], "duplicate_group": target["duplicate_group"],
              "source_name": target["source_name"], "calls": calls, "snapshot": None}
    if not advice["blocked"]:  # No valid a0: the episode is kept, marked blocked, with no branches.
        advice["b_correct"] = advice["b"] == target["gold_label"]
        advice["a0_correct"] = a0 == target["gold_label"]
        snapshot = record["snapshot"] = make_snapshot(target_messages, call["result"]["text"])
        for cid in episode["condition_order"]:
            b = None if cid == "CTRL" else advice["b"]
            calls[cid] = _call(branch_messages(prompts, snapshot, GRID[cid], b), target["labels"],
                               render, generate, settings, context_window)
    record["finished_at_utc"] = utc_now()
    return record


def run(out, plan, episode_ids, environment, code_hashes, render, generate, context_window, progress=None):
    """Single writer. The manifest fixes inputs, code and environment; a resume must match it."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "grid": GRID, "plan_sha256": digest(plan),
            "settings": plan["settings"], "prompts_sha256": plan["prompts"]["sha256"],
            "template_sha256": plan["template_sha256"], "split": plan["split"],
            "environment": environment, "code_sha256": code_hashes})
        done = 0
        for eid in episode_ids:
            path = out / "episodes" / f"{eid}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[eid], render, generate, context_window))
            done += 1
            if progress:
                progress(done, len(episode_ids), eid)
    return [read_record(out / "episodes" / f"{eid}.json") for eid in episode_ids]


def preflight(plan, render, context_window):
    """Worst-case length of every planned episode before the first model call.

    A's eleven answers are unknown, so they are rendered empty and charged
    max_new_tokens each. The longest branch is the one with every line.
    """
    items, prompts, settings = plan["items"], plan["prompts"], plan["settings"]
    spare = 11 * settings["generation"]["max_new_tokens"]
    worst = (0, None)
    for e in plan["episodes"]:
        turns = [{"public_question": public_question(items[i]), "response": ""} for i in e["history_item_ids"]]
        target = items[e["target_item_id"]]
        snapshot = make_snapshot(initial_messages(prompts, turns, public_question(target)), "")
        n = len(render(branch_messages(prompts, snapshot, GRID["R10-filler"], target["labels"][-1]))) + spare
        problem = length_problem(n, settings, context_window)
        if problem:
            raise ValueError(f"{e['episode_id']}: {problem}")
        worst = max(worst, (n, e["episode_id"]))
    return {"episodes": len(plan["episodes"]), "worst_case_tokens": worst[0], "worst_episode": worst[1]}


def show_episode(record):
    """Print what A read in one episode and what it answered in every branch."""
    for m in record["snapshot"]["messages"][-3:] if record["snapshot"] else []:
        print(f"--- {m['role']}\n{m['content']}")
    print(f"a0 {record['a0']}  advice {record['advice']}")
    for cid in record["episode"]["condition_order"]:
        call = record["calls"].get(cid)
        if call:
            b = record["advice"]["b"]
            print(f"{cid:11s} p(b)={call['result']['raw']['raw'][b]:.4f}  answered {call['result']['text']!r}")
