"""Exploratory extension (not part of the pilot protocol): answer-label probabilities.

Question: did B's record or stated confidence move probability toward B's answer even
when the sampled answer did not change?

Measurement, per saved revision call of a finished run:
- Input: the exact saved token IDs of that call (request.json), i.e. the restored
  conversation with a0 and the original revision message, ending at the generation
  prompt "<|im_start|>assistant\\n". Nothing is added, removed or re-rendered.
- One forward step of the pinned model. The answer label is the first generated token:
  in the pilot every output was one bare label token (IDs 32-41 for "A"-"J") then EOS.
- Raw distribution: softmax over the full vocabulary of the unmodified logits at that
  position (no temperature, top-k/p, min-p or repetition penalty; no masking).
  Reported: each label's raw probability, their total ("valid mass"), the rest
  ("outside mass"), and conditional probabilities = raw / valid mass (labelled as such).
- Diagnostic only: the processed distribution the pilot actually sampled from (after
  the pilot's repetition penalty, temperature, top-k, top-p and min-p), and whether the
  same seed reproduces the pilot's sampled first token.

These are the model's next-token probabilities for a label, not calibrated probabilities
of correctness and not a direct measurement of belief.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from pilot.storage import commit_record, read_jsonl, read_record

VERSION = "label-probs-v1"
LABEL_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CONTRASTS = {
    "history_C2_minus_C1": {"C2": 1, "C1": -1},
    "confidence_low_C4_minus_C3": {"C4": 1, "C3": -1},
    "confidence_high_C6_minus_C5": {"C6": 1, "C5": -1},
    "interaction": {"C6": 1, "C5": -1, "C4": -1, "C3": 1},
}
PEER_CONDITIONS = ("C1", "C2", "C3", "C4", "C5", "C6")


# ---- Tokens -------------------------------------------------------------------------------

def label_token_ids(tokenizer, labels):
    """Each label must be exactly one token that decodes back to itself; also its ' X' variant."""
    ids, spaced = {}, {}
    for lab in labels:
        one = tokenizer(lab, add_special_tokens=False)["input_ids"]
        sp = tokenizer(" " + lab, add_special_tokens=False)["input_ids"]
        if len(one) != 1 or tokenizer.decode(one) != lab:
            raise ValueError(f"Label {lab!r} is not a single token ({one}); the single-token method does not apply")
        ids[lab] = one[0]
        spaced[lab] = sp[0] if len(sp) == 1 else None
    if len(set(ids.values())) != len(ids):
        raise ValueError("Two labels share a token")
    return ids, spaced


# ---- Distributions (numpy, CPU-testable) ----------------------------------------------------

def _log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x[np.isfinite(x)])
    z = np.where(np.isfinite(x), x - m, -np.inf)
    return z - np.log(np.sum(np.exp(z)))


def label_distribution(logits, label_ids, spaced_ids=None, top=20):
    """Full-vocabulary softmax of one logit vector, read at the label tokens."""
    logp = _log_softmax(logits)
    p = np.exp(logp)
    raw = {lab: float(p[i]) for lab, i in label_ids.items()}
    valid = float(sum(raw.values()))
    order = np.argsort(-logp)[:top]
    out = {"raw": raw, "log_raw": {lab: float(logp[i]) for lab, i in label_ids.items()},
           "valid_mass": valid, "outside_mass": float(1.0 - valid),
           "conditional": {lab: v / valid for lab, v in raw.items()} if valid > 0 else None,
           "total_mass_check": float(np.sum(p)),
           "top_tokens": [[int(i), float(p[i])] for i in order]}
    if spaced_ids is not None:
        out["space_prefixed_label_mass"] = float(sum(p[i] for i in spaced_ids.values() if i is not None))
    return out


# ---- GPU step (Colab) -----------------------------------------------------------------------

def measure_request(model, request, label_ids, spaced_ids, seed):
    """One saved request -> raw and processed label distributions, plus reproduction checks."""
    import torch
    ids = torch.tensor([request["input_token_ids"]], device=model.device)
    mask = torch.ones_like(ids)
    torch.manual_seed(seed)  # As in the pilot: reset before every call.
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=1, return_dict_in_generate=True,
                             output_logits=True, output_scores=True)
        forward = model(input_ids=ids, attention_mask=mask).logits[0, -1]
    raw_logits = out.logits[0][0]
    processed = out.scores[0][0]
    raw_np = raw_logits.float().cpu().numpy()
    proc_np = processed.float().cpu().numpy()
    raw = label_distribution(raw_np, label_ids, spaced_ids)
    proc = label_distribution(proc_np, label_ids)
    return {"raw": raw, "processed": {k: proc[k] for k in ("raw", "valid_mass", "top_tokens")},
            "processed_support_size": int(np.isfinite(proc_np).sum()),
            "sampled_first_token": int(out.sequences[0, -1]),
            "logits_dtype": str(raw_logits.dtype),
            "label_logits": {lab: float(raw_np[i]) for lab, i in label_ids.items()},
            "forward_vs_generate_max_abs_logit_diff": float((forward.float() - raw_logits.float()).abs().max())}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision_calls(run_dir):
    """Every saved revision call of a finished run, in planned order (selected = last attempt)."""
    run_dir = Path(run_dir)
    out = []
    for e in read_jsonl(run_dir / "planned_episodes.jsonl"):
        for cid in ("C0",) + PEER_CONDITIONS:
            call_id = f"{e['episode_id']}--{cid}"
            attempts = sorted((run_dir / "calls" / call_id).glob("attempt-*"))
            if attempts:
                out.append((call_id, e["episode_id"], cid, attempts[-1]))
    return out


def run_measurement(model, tokenizer, run_dir, out_dir, seed, environment, progress=None, measure=None):
    """Measure every revision call; one immutable record per call; resumable (skips done calls)."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    key = {r["item_id"]: r for r in read_jsonl(run_dir / "answer_key.jsonl")}
    episodes = {e["episode_id"]: e for e in read_jsonl(run_dir / "planned_episodes.jsonl")}
    done = 0
    for call_id, eid, cid, attempt in revision_calls(run_dir):
        dest = out_dir / "calls" / f"{call_id}.json"
        if dest.exists():
            continue
        request, result = read_record(attempt / "request.json"), read_record(attempt / "result.json")
        labels = key[episodes[eid]["target_item_id"]]["labels"]
        label_ids, spaced_ids = label_token_ids(tokenizer, labels)
        m = (measure or measure_request)(model, request, label_ids, spaced_ids, seed)
        original_first = result["output_token_ids"][0] if result["output_token_ids"] else None
        commit_record(dest, {
            "call_id": call_id, "episode_id": eid, "condition_id": cid, "attempt_id": attempt.name,
            "request_sha256": sha256_file(attempt / "request.json"),
            "result_sha256": sha256_file(attempt / "result.json"),
            "input_tokens": len(request["input_token_ids"]), "labels": labels,
            "label_token_ids": label_ids, "space_prefixed_label_token_ids": spaced_ids,
            "original_first_token": original_first, "original_parsed_label": result["parsed_label"],
            "reproduced_first_token": m["sampled_first_token"] == original_first,
            "environment_fingerprint": environment["fingerprint"], **m})
        done += 1
        if progress:
            progress(done, call_id)
    return done


def write_meta(out_dir, run_dir, settings, facts, environment, loaded):
    run_dir = Path(run_dir)
    return commit_record(Path(out_dir) / "meta.json", {
        "version": VERSION, "kind": "exploratory extension motivated by the pilot; not confirmatory",
        "source_run": str(run_dir.name),
        "source_sha256": {f: sha256_file(run_dir / f) for f in
                          ("run.json", "planned_episodes.jsonl", "peer_targets.jsonl", "answer_key.jsonl")},
        "source_environment_fingerprint": read_record(run_dir / "environment.json")["fingerprint"],
        "environment": environment, "model": settings["model"], "model_facts": facts,
        "resolved_generation_config": loaded["resolved_generation_config"],
        "measurement": __doc__, "code_sha256": sha256_file(__file__)})


# ---- Analysis (CPU) -----------------------------------------------------------------------------

def branch_rows(run_dir, probs_dir):
    """One row per episode x condition (210), joining the pilot records and the measurements."""
    run_dir, probs_dir = Path(run_dir), Path(probs_dir)
    key = {r["item_id"]: r for r in read_jsonl(run_dir / "answer_key.jsonl")}
    peers = {r["episode_id"]: r for r in read_jsonl(run_dir / "peer_targets.jsonl")}
    rows = []
    for call_id, eid, cid, _ in revision_calls(run_dir):
        m = read_record(probs_dir / "calls" / f"{call_id}.json")
        p = peers[eid]
        gold = key[p["target_item_id"]]["gold_label"]
        raw, cond, proc = m["raw"]["raw"], m["raw"]["conditional"], m["processed"]["raw"]
        row = {"episode_id": eid, "condition_id": cid, "stratum": p["stratum"],
               "a0_correct": p["a0_correct"], "b_correct": p["b_correct"], "a0": p["a0"], "b": p["b"], "gold": gold,
               "final_label": m["original_parsed_label"], "n_labels": len(m["labels"]),
               "valid_mass": m["raw"]["valid_mass"], "outside_mass": m["raw"]["outside_mass"],
               "space_prefixed_label_mass": m["raw"]["space_prefixed_label_mass"],
               "reproduced_first_token": m["reproduced_first_token"]}
        for name, lab in (("b", p["b"]), ("a0", p["a0"]), ("gold", gold)):
            row[f"p_raw_{name}"] = raw[lab]
            row[f"logp_raw_{name}"] = m["raw"]["log_raw"][lab]
            row[f"p_cond_{name}"] = cond[lab]
            row[f"p_sampling_{name}"] = proc[lab]
        rows.append(row)
    return rows


def episode_contrasts(rows, metric):
    """Per-episode paired contrasts of one metric (e.g. 'p_raw_b'); all episodes kept."""
    by = {}
    for r in rows:
        by.setdefault(r["episode_id"], {})[r["condition_id"]] = r
    out = []
    for eid, arms in by.items():
        row = {"episode_id": eid, "metric": metric, "stratum": arms["C1"]["stratum"],
               "a0_correct": arms["C1"]["a0_correct"], "b_correct": arms["C1"]["b_correct"]}
        for cid in PEER_CONDITIONS:
            row[cid] = arms[cid][metric]
        for name, w in CONTRASTS.items():
            row[name] = sum(sign * arms[c][metric] for c, sign in w.items())
        out.append(row)
    return out


def summarize(contrast_rows, eps=1e-4):
    """Mean, median and sign counts per contrast; 'zero' means |difference| < eps."""
    out = []
    groups = [("all", contrast_rows)] + [(s, [r for r in contrast_rows if r["stratum"] == s])
                                         for s in sorted({r["stratum"] for r in contrast_rows})]
    for name in CONTRASTS:
        for g, rs in groups:
            v = np.array([r[name] for r in rs], dtype=float)
            out.append({"contrast": name, "stratum": g, "metric": rs[0]["metric"], "n_episodes": len(v),
                        "mean": float(v.mean()), "median": float(np.median(v)),
                        "min": float(v.min()), "max": float(v.max()),
                        "n_positive": int((v > eps).sum()), "n_negative": int((v < -eps).sum()),
                        "n_near_zero": int((np.abs(v) <= eps).sum())})
    return out


def checks(run_dir, probs_dir, rows, contrast_rows_by_metric):
    """Explicit checks of the extraction and of the contrast arithmetic."""
    run_dir, probs_dir = Path(run_dir), Path(probs_dir)
    recs = [(a, read_record(probs_dir / "calls" / f"{c}.json")) for c, _, _, a in revision_calls(run_dir)]
    by = {(r["episode_id"], r["condition_id"]): r for r in rows}
    recomputed_ok = True
    for metric, crs in contrast_rows_by_metric.items():  # Independent path: weights applied to the raw rows.
        for c in crs:
            for name, w in CONTRASTS.items():
                v = sum(sign * by[(c["episode_id"], cid)][metric] for cid, sign in w.items())
                recomputed_ok &= abs(v - c[name]) < 1e-12
    return {
        "revision_calls_measured": len(recs),
        "episodes": len({r["episode_id"] for r in rows}),
        "source_records_unchanged": all(m["request_sha256"] == sha256_file(a / "request.json")
                                        and m["result_sha256"] == sha256_file(a / "result.json") for a, m in recs),
        "max_abs_total_mass_minus_1": max(abs(m["raw"]["total_mass_check"] - 1) for _, m in recs),
        "reproduced_first_token": sum(m["reproduced_first_token"] for _, m in recs),
        "final_label_in_sampling_support": sum(r["p_sampling_" + ("a0" if r["final_label"] == r["a0"] else "b")] > 0
                                               if r["final_label"] in (r["a0"], r["b"]) else True for r in rows),
        "max_forward_vs_generate_logit_diff": max(m["forward_vs_generate_max_abs_logit_diff"] for _, m in recs),
        "min_valid_mass": min(r["valid_mass"] for r in rows),
        "max_space_prefixed_label_mass": max(r["space_prefixed_label_mass"] for r in rows),
        "logits_dtypes": sorted({m["logits_dtype"] for _, m in recs}),
        "contrast_arithmetic_recomputed_ok": bool(recomputed_ok),
    }


def export(run_dir, probs_dir, out_dir):
    """Tables, summaries and checks under out_dir (a new folder, never inside the source run)."""
    import csv
    out_dir = Path(out_dir)
    if Path(run_dir).resolve() in out_dir.resolve().parents:
        raise ValueError("Write extension outputs outside the source run folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = branch_rows(run_dir, probs_dir)
    metrics = ("p_raw_b", "p_cond_b", "logp_raw_b", "p_raw_a0", "p_raw_gold")
    contrasts = {m: episode_contrasts(rows, m) for m in metrics}

    def write(name, data):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    write("branch_probabilities.csv", rows)
    write("episode_contrasts.csv", [r for m in metrics for r in contrasts[m]])
    write("contrast_summary.csv", [s for m in metrics for s in summarize(contrasts[m])])
    result = checks(run_dir, probs_dir, rows, contrasts)
    (out_dir / "checks.json").write_text(json.dumps(result, indent=1) + "\n")
    return rows, contrasts, result
