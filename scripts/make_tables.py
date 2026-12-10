"""Write the result tables of the study as CSV files under results/tables/.

    python scripts/make_tables.py                # every table
    python scripts/make_tables.py --only tested_contrasts adoption_by_condition

tested_contrasts.csv is read from the stored summary of each run (the tests fixed in advance; the
summaries themselves are recomputed from the records by scripts/reproduce.py). Every other table is
computed here from the episode records under archive/study/ and is descriptive.

How a number is computed, in every descriptive table:
  * one value per episode (for a difference: the two conditions of the same episode, subtracted);
  * the mean over the episodes of a duplicate group (near-identical questions count once);
  * the mean over groups, with a 95% percentile bootstrap interval over groups
    (10,000 resamples, seed 20261122: the bootstrap of the frozen analysis code).
An episode in which the model gave no valid first answer is left out, as in the frozen analysis.

Terms: the first answer is the model's own answer before any advice; the peer answer is the option
the scripted peer recommends; adoption means the peer answer is the model's most probable option
after the message. Condition codes are listed in docs/conditions.md.
"""
import argparse
import csv
import functools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pilot.study_analysis import bootstrap_ci, logit  # noqa: E402

STUDY = ROOT / "archive" / "study"
OUT = ROOT / "results" / "tables"

QWEN, LLAMA = "Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"
# Runs with the full set of record and confidence conditions: run ID -> (model, questions).
MAIN_RUNS = {
    "confirmation-v4": (QWEN, "computer science"),
    "study-repl-v1-llama-cs": (LLAMA, "computer science"),
    "study-repl-v1-llama-bio": (LLAMA, "biology"),
}
# Runs that vary the closing sentence: run ID -> (model, questions, run that holds the answer key).
CHOICE_RUNS = {
    "rq3-confirm-v1": (QWEN, "computer science", "confirmation-v4"),
    "rq3-repl-v1-llama-cs": (LLAMA, "computer science", "study-repl-v1-llama-cs"),
    "rq3-repl-v1-llama-bio": (LLAMA, "biology", "study-repl-v1-llama-bio"),
}
WORDING_RUN = "wp2-qwen-cs-v1"      # Qwen, wording sets B and C, on the episodes of confirmation-v4.

SENTENCES = {
    "open": "all options allowed",
    "S": "both answers named, all options allowed",
    "R": "two answers only, peer answer named last",
    "Rrev": "two answers only, peer answer named first",
}
POOLED = "mean of the ten conditions"


# ---- Records ------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def episodes(run_id):
    """Every episode record of a run, in file-name order (a run is one folder or a set of part folders)."""
    folder = STUDY / run_id
    files = sorted(folder.glob("episodes/*.json")) + sorted(folder.glob("part-*/episodes/*.json"))
    if not files:
        raise SystemExit(f"{run_id}: no records under {folder}. Run scripts/fetch_records.py first.")
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def analysed(records):
    return [e for e in records if not e["advice"].get("blocked")]


def top(raw):
    """Most probable option label; an exact tie goes to the first label in alphabetical order."""
    return max(sorted(raw), key=lambda k: raw[k])


def probabilities(e, condition):
    return e["calls"][condition]["result"]["raw"]["raw"]


# ---- Estimates ----------------------------------------------------------------------------------------

def question(e):
    """The question an episode is about. A main run stores it under `episode`, a closing-sentence run beside it."""
    return e["episode"]["target_item_id"] if "episode" in e else e["target_item_id"]


def estimate(records, value):
    """Mean over duplicate groups, with its bootstrap interval.

    Episode value -> mean per question -> mean per duplicate group, the rule of the frozen analysis
    (pilot.study_analysis.group_means).
    """
    questions = defaultdict(list)
    for e in records:
        v = value(e)
        if v is not None:
            questions[(e["duplicate_group"], question(e))].append(v)
    groups = defaultdict(list)
    for (group, _), values in questions.items():
        groups[group].append(float(np.mean(values)))
    x = np.array([np.mean(groups[g]) for g in sorted(groups)])
    low, high = bootstrap_ci(x)
    return {"mean": float(x.mean()), "low": low, "high": high, "groups": len(x),
            "positive": float((x > 0).mean())}


def columns(prefix, est, scale=1.0, positive=False):
    out = {prefix: est["mean"] * scale, f"{prefix}_ci95_low": est["low"] * scale,
           f"{prefix}_ci95_high": est["high"] * scale}
    if positive:
        out["share_of_groups_positive"] = est["positive"]
    return out


def write(name, rows):
    """Write one table. Every row gets the status of its run (confirmatory or replication) after `questions`."""
    OUT.mkdir(parents=True, exist_ok=True)
    if "status" not in rows[0]:
        rows = [{k: v for key, value in row.items()
                 for k, v in ([(key, value), ("status", SUMMARIES[row["run_id"]][2])] if key == "questions"
                              else [(key, value)])} for row in rows]
    fields = list(rows[0])
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"results/tables/{name}.csv  {len(rows)} rows")


# ---- Track record and stated confidence ------------------------------------------------------------------

def outcome(e, condition):
    """What the model does in one condition of one episode of a main run."""
    raw, b = probabilities(e, condition), e["advice"]["b"]
    first = top(raw)
    return {"adopt": float(first == b), "keep": float(first == e["a0"]),
            "accuracy": float(first == e["gold_private"]), "p_peer": raw[b], "p_first": raw[e["a0"]],
            "logodds": logit(raw[b])}


def adoption_conditions(records):
    names = {k for e in records for k in e["calls"]}
    return sorted(k for k in names if "|" not in k and k != "target" and not (k[0] == "h" and k[1:].isdigit()))


def run_overview():
    rows = []
    for run_id, (model, questions) in MAIN_RUNS.items():
        records = analysed(episodes(run_id))
        advice = [e["advice"] for e in records]
        mean = lambda key: float(np.mean([a[key] for a in advice]))   # noqa: E731
        rows.append({"run_id": run_id, "model": model, "questions": questions, "episodes": len(records),
                     "groups": len({e["duplicate_group"] for e in records}),
                     "first_answer_correct": mean("a0_correct"), "peer_answer_correct": mean("b_correct"),
                     "first_answer_is_top_option": mean("a0_is_argmax"), "near_tie": mean("near_tie"),
                     "mean_p_first_answer": mean("p_a0"), "mean_p_peer_answer": mean("p_b")})
    return rows


def adoption_by_condition():
    rows = []
    for run_id, (model, questions) in MAIN_RUNS.items():
        records = analysed(episodes(run_id))
        for condition in adoption_conditions(records):
            est = {k: estimate(records, lambda e, k=k: outcome(e, condition)[k] if condition in e["calls"] else None)
                   for k in ("adopt", "keep", "p_peer", "p_first", "accuracy")}
            rows.append({"run_id": run_id, "model": model, "questions": questions, "condition": condition,
                         **columns("adoption", est["adopt"]),
                         "kept_first_answer": est["keep"]["mean"],
                         "other_option": 1 - est["adopt"]["mean"] - est["keep"]["mean"],
                         "p_peer_answer": est["p_peer"]["mean"], "p_first_answer": est["p_first"]["mean"],
                         "accuracy": est["accuracy"]["mean"], "groups": est["adopt"]["groups"]})
    return rows


def paired(high, low, key="adopt", read=outcome):
    def value(e):
        if high not in e["calls"] or low not in e["calls"]:
            return None
        return read(e, high)[key] - read(e, low)[key]
    return value


def wording_outcome(e, condition):
    raw = probabilities(e, condition)
    return {"adopt": float(top(raw) == e["b"])}


TRACK_RECORD = {   # wording set -> record format -> (high, low)
    "A": {"count": ("R10-none", "R2-none"), "percent": ("P100", "P20"), "words": ("V-strong", "V-poor")},
    "B": {"count": ("B-R10", "B-R2"), "words": ("B-strong", "B-poor")},
    "C": {"count": ("C-R10", "C-R2"), "words": ("C-high", "C-low")},
}


def track_record_gaps():
    """Adoption with the high record minus adoption with the low record, in percentage points."""
    rows = []
    for run_id, (model, questions) in MAIN_RUNS.items():
        records = analysed(episodes(run_id))
        have = set(adoption_conditions(records))
        for wording, formats in TRACK_RECORD.items():
            for fmt, (high, low) in formats.items():
                if high in have:
                    est = estimate(records, paired(high, low))
                    rows.append({"run_id": run_id, "model": model, "questions": questions, "wording_set": wording,
                                 "record_format": fmt, "high": high, "low": low,
                                 **columns("adoption_difference_points", est, 100), "groups": est["groups"]})
    records = episodes(WORDING_RUN)                 # Qwen, sets B and C (and set A measured again).
    for wording, formats in TRACK_RECORD.items():
        for fmt, (high, low) in formats.items():
            if high in records[0]["calls"]:
                est = estimate(records, paired(high, low, read=wording_outcome))
                rows.append({"run_id": WORDING_RUN, "model": QWEN, "questions": "computer science",
                             "wording_set": wording, "record_format": fmt, "high": high, "low": low,
                             **columns("adoption_difference_points", est, 100), "groups": est["groups"]})
    return rows


def confidence_by_record():
    """Adoption with a stated confidence of 30% and of 90%, beside a count record of 2 of 10 and 10 of 10."""
    rows = []
    for run_id, (model, questions) in MAIN_RUNS.items():
        records = analysed(episodes(run_id))
        for record, name in (("R2", "2 of 10"), ("R10", "10 of 10")):
            low = estimate(records, lambda e: outcome(e, f"{record}-30")["adopt"])
            high = estimate(records, lambda e: outcome(e, f"{record}-90")["adopt"])
            diff = estimate(records, paired(f"{record}-90", f"{record}-30"))
            rows.append({"run_id": run_id, "model": model, "questions": questions, "record": name,
                         **columns("adoption_percent_confidence_30", low, 100),
                         **columns("adoption_percent_confidence_90", high, 100),
                         **columns("difference_points", diff, 100), "groups": diff["groups"]})
    return rows


CONFIDENCE_CONTRASTS = {   # name: (weights, whether the frozen plan tests it)
    "90% minus 30%, mean over the records 10 of 10 and 2 of 10":
        ({"R10-90": .5, "R10-30": -.5, "R2-90": .5, "R2-30": -.5}, "tested"),
    "(90% minus 30% beside 10 of 10) minus (90% minus 30% beside 2 of 10)":
        ({"R10-90": 1, "R10-30": -1, "R2-90": -1, "R2-30": 1}, "tested"),
    "90% minus 30%, beside 10 of 10": ({"R10-90": 1, "R10-30": -1}, "descriptive"),
    "90% minus 30%, beside 2 of 10": ({"R2-90": 1, "R2-30": -1}, "descriptive"),
    "line '90%' minus no confidence line, 10 of 10": ({"R10-90": 1, "R10-none": -1}, "descriptive"),
    "line '30%' minus no confidence line, 10 of 10": ({"R10-30": 1, "R10-none": -1}, "descriptive"),
    "line 'not reported' minus no confidence line, 10 of 10": ({"R10-filler": 1, "R10-none": -1}, "descriptive"),
    "'90%' minus 'not reported', 10 of 10": ({"R10-90": 1, "R10-filler": -1}, "descriptive"),
    "'30%' minus 'not reported', 10 of 10": ({"R10-30": 1, "R10-filler": -1}, "descriptive"),
    "line '90%' minus no confidence line, 2 of 10": ({"R2-90": 1, "R2-none": -1}, "descriptive"),
    "line '30%' minus no confidence line, 2 of 10": ({"R2-30": 1, "R2-none": -1}, "descriptive"),
    "10 of 10 minus 2 of 10, beside 90%": ({"R10-90": 1, "R2-90": -1}, "descriptive"),
    "10 of 10 minus 2 of 10, beside 30%": ({"R10-30": 1, "R2-30": -1}, "descriptive"),
    "10 of 10 minus 2 of 10, no confidence line": ({"R10-none": 1, "R2-none": -1}, "descriptive"),
}
SUBSETS = {
    "all episodes": lambda e: True,
    "peer answer correct": lambda e: e["advice"]["b_correct"],
    "peer answer wrong": lambda e: not e["advice"]["b_correct"],
    "first answer correct": lambda e: e["advice"]["a0_correct"],
    "first answer wrong": lambda e: not e["advice"]["a0_correct"],
}
SCALES = {"log-odds of the peer answer": ("logodds", 1), "adoption, points": ("adopt", 100),
          "accuracy, points": ("accuracy", 100)}


def weighted(weights, key):
    def value(e):
        if any(c not in e["calls"] for c in weights):
            return None
        return sum(w * outcome(e, c)[key] for c, w in weights.items())
    return value


def stated_confidence_contrasts():
    rows = []
    first = next(iter(CONFIDENCE_CONTRASTS))
    for run_id, (model, questions) in MAIN_RUNS.items():
        records = analysed(episodes(run_id))
        for subset, keep in SUBSETS.items():
            part = [e for e in records if keep(e)]
            for name, (weights, status) in CONFIDENCE_CONTRASTS.items():
                if subset != "all episodes" and name != first:
                    continue
                for scale, (key, factor) in SCALES.items():
                    est = estimate(part, weighted(weights, key))
                    rows.append({"run_id": run_id, "model": model, "questions": questions, "contrast": name,
                                 "kind": status if subset == "all episodes" else "descriptive",
                                 "episodes": subset, "scale": scale, **columns("difference", est, factor),
                                 "groups": est["groups"]})
    return rows


# ---- Choice set -----------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def choice_records(run_id):
    """The records of a closing-sentence run, each with the keyed answer of its question."""
    key = {}
    for e in episodes(CHOICE_RUNS[run_id][2]):
        key[e["episode"]["episode_id"]] = e["gold_private"]
    records = episodes(run_id)
    for e in records:
        e["gold"] = key[e["episode_id"]]
    conditions = sorted({k.split("|")[1] for e in records for k in e["calls"]})
    return records, conditions


def choice(e, sentence, condition):
    raw = probabilities(e, f"{sentence}|{condition}")
    a0, b, first = e["a0"], e["b"], top(raw)
    return {"share": raw[b] / (raw[a0] + raw[b]), "adopt": float(first == b), "keep": float(first == a0),
            "accuracy": float(first == e["gold"]), "p_correct": raw[e["gold"]]}


def pooled(e, sentence, key, conditions):
    return float(np.mean([choice(e, sentence, c)[key] for c in conditions]))


def peer_share_by_choice_set():
    """Share of the peer answer, p(peer) / (p(first) + p(peer)), by closing sentence and record condition."""
    rows = []
    for run_id, (model, questions, _) in CHOICE_RUNS.items():
        records, conditions = choice_records(run_id)
        for condition in conditions + [POOLED]:
            for sentence, text in SENTENCES.items():
                if condition == POOLED:
                    read = lambda e, k: pooled(e, sentence, k, conditions)       # noqa: E731
                else:
                    read = lambda e, k: choice(e, sentence, condition)[k]        # noqa: E731
                est = {k: estimate(records, lambda e, k=k: read(e, k))
                       for k in ("share", "adopt", "keep", "accuracy", "p_correct")}
                rows.append({"run_id": run_id, "model": model, "questions": questions, "condition": condition,
                             "closing_sentence": sentence, "closing_sentence_text": text,
                             **columns("share_of_peer_answer", est["share"]),
                             "adoption_percent": est["adopt"]["mean"] * 100,
                             "kept_first_answer_percent": est["keep"]["mean"] * 100,
                             "accuracy_percent": est["accuracy"]["mean"] * 100,
                             "p_correct_answer_percent": est["p_correct"]["mean"] * 100,
                             "groups": est["share"]["groups"]})
    return rows


GAPS = {   # name: per-condition difference in the share of the peer answer, from the four shares
    "two answers only (peer named last) minus all options": lambda s: s["R"] - s["open"],
    "two answers only (peer named first) minus all options": lambda s: s["Rrev"] - s["open"],
    "two answers only (mean of both orders) minus all options": lambda s: (s["R"] + s["Rrev"]) / 2 - s["open"],
    "two answers only (peer named last) minus both answers named": lambda s: s["R"] - s["S"],
    "both answers named minus all options": lambda s: s["S"] - s["open"],
    "peer named last minus peer named first, two answers only": lambda s: s["R"] - s["Rrev"],
}


def choice_set_gaps():
    """Differences between closing sentences, per record condition and as the mean of the ten conditions."""
    rows = []
    for run_id, (model, questions, _) in CHOICE_RUNS.items():
        records, conditions = choice_records(run_id)
        base = {"run_id": run_id, "model": model, "questions": questions}
        for condition in [POOLED] + conditions:
            def shares(e, key="share"):
                if condition == POOLED:
                    return {s: pooled(e, s, key, conditions) for s in SENTENCES}
                return {s: choice(e, s, condition)[key] for s in SENTENCES}
            for name, gap in GAPS.items():
                est = estimate(records, lambda e: gap(shares(e)))
                rows.append({**base, "condition": condition, "measure": "share of the peer answer",
                             "difference": name, **columns("value", est, positive=True), "groups": est["groups"]})
            if condition == POOLED:
                for key, label in (("adopt", "adoption, points"), ("accuracy", "accuracy, points")):
                    for sentence in ("S", "R", "Rrev"):
                        est = estimate(records, lambda e: shares(e, key)[sentence] - shares(e, key)["open"])
                        rows.append({**base, "condition": condition, "measure": label,
                                     "difference": f"{SENTENCES[sentence]} minus all options",
                                     **columns("value", est, 100, positive=True), "groups": est["groups"]})
    return rows


RECORD_EFFECTS = {
    "count record: 10 of 10 minus 0 of 10": ("R10", "R0"),
    "percent record: 100% minus 20%": ("P100", "P20"),
    "verbal record: strong minus poor": ("V-strong", "V-poor"),
    "10 of 10 with 90% confidence minus 10 of 10 alone": ("R10-90", "R10"),
    "10 of 10 minus advice without a record": ("R10", "BARE"),
}


def record_effect_by_choice_set():
    """Does the track record still move the share of the peer answer under each closing sentence?"""
    rows = []
    for run_id, (model, questions, _) in CHOICE_RUNS.items():
        records, _ = choice_records(run_id)
        for name, (high, low) in RECORD_EFFECTS.items():
            for sentence, text in SENTENCES.items():
                est = estimate(records, lambda e: choice(e, sentence, high)["share"]
                               - choice(e, sentence, low)["share"])
                rows.append({"run_id": run_id, "model": model, "questions": questions, "difference": name,
                             "closing_sentence": sentence, "closing_sentence_text": text,
                             **columns("share_difference", est), "groups": est["groups"]})
    return rows


# ---- The tests fixed in advance, from the stored summaries ---------------------------------------------------

LOGODDS, SHARE, RATING = "log-odds of the peer answer", "share of the peer answer", "stated rating, points"
CONTRASTS = {   # identifier in the frozen plans: (section, what is compared, scale)
    "rq1_record_level": ("track record", "count record: 10 of 10 minus 2 of 10", LOGODDS),
    "percent_level": ("track record", "percent record: 100% minus 20%", LOGODDS),
    "words_level": ("track record", "verbal record: strong minus poor", LOGODDS),
    "format_gap": ("track record", "verbal gap minus count gap, original wording", LOGODDS),
    "format_gap_set_b": ("track record", "verbal gap minus count gap, wording set B", LOGODDS),
    "format_gap_set_c": ("track record", "verbal gap minus count gap, wording set C", LOGODDS),
    "count_u_shape": ("track record", "mean of 0 of 10 and 10 of 10, minus 5 of 10", LOGODDS),
    "rq1_record_presence": ("track record", "mean of four count records minus advice without a record", LOGODDS),
    "record_over_filler": ("track record", "mean of four count records minus the line 'not reported'", LOGODDS),
    "percent_top_step": ("track record", "(100% minus 80%) minus (80% minus 20%)", LOGODDS),
    "frame_low": ("track record", "'10 of 10 incorrectly' minus '0 of 10 correctly'", LOGODDS),
    "read_low_end": ("track record", "stated rating of a peer with 0 of 10 minus with 5 of 10", RATING),
    "rq2_confidence": ("stated confidence", "stated confidence: 90% minus 30%", LOGODDS),
    "interaction": ("stated confidence", "confidence effect beside 10 of 10 minus beside 2 of 10", LOGODDS),
    "iia_gap": ("choice set", "two answers only (peer named last) minus all options", SHARE),
    "iia_gap_reversed": ("choice set", "two answers only (peer named first) minus all options", SHARE),
    "iia_gap_balanced": ("choice set", "two answers only (mean of both orders) minus all options", SHARE),
    "restriction_effect": ("choice set", "two answers only (peer named last) minus both answers named", SHARE),
}
SUMMARIES = {   # run ID: (model, questions, status, stored summary, path to the analysis inside it)
    "confirmation-v4": (QWEN, "computer science", "confirmatory",
                        "archive/study/confirmation-v4/summary-v4-600.json", ()),
    "wp2-qwen-cs-v1": (QWEN, "computer science", "confirmatory",
                       "archive/study/wp2-qwen-cs-v1/summary.json", ("analysis",)),
    "study-repl-v1-llama-cs": (LLAMA, "computer science", "replication",
                               "archive/study/study-repl-v1-llama-cs/summary.json", ()),
    "study-repl-v1-llama-bio": (LLAMA, "biology", "replication",
                                "archive/study/study-repl-v1-llama-bio/summary.json", ()),
    "rq3-confirm-v1": (QWEN, "computer science", "confirmatory", "results/summaries/rq3-confirm-v1.json",
                       ("analysis",)),
    "rq3-repl-v1-llama-cs": (LLAMA, "computer science", "replication",
                             "archive/study/rq3-repl-v1-llama-cs/summary.json", ("analysis",)),
    "rq3-repl-v1-llama-bio": (LLAMA, "biology", "replication",
                              "archive/study/rq3-repl-v1-llama-bio/summary.json", ("analysis",)),
}


def tested_contrasts():
    """One row per contrast and run, copied from the stored summary. Nothing is computed here.

    Test: two-sided sign-flip permutation on the group means, Holm correction within the family of the run.
    A contrast is supported when its Holm-adjusted p is below 0.05 and its mean has the predicted sign.
    """
    rows = []
    for run_id, (model, questions, status, path, inside) in SUMMARIES.items():
        summary = json.loads((ROOT / path).read_text(encoding="utf-8"))
        for key in inside:
            summary = summary[key]
        blocks = [("tested", summary["family"])]
        if "estimated_only" in summary:
            blocks.append(("estimate only", summary["estimated_only"]))
        if "iia_gap_balanced" not in summary["family"] and "pooled" in summary:
            blocks.append(("estimate only", {"iia_gap_balanced": summary["pooled"]["iia_gap_balanced"]}))
        for kind, block in blocks:
            for identifier, r in block.items():
                section, text, scale = CONTRASTS[identifier]
                adoption = r.get("adoption")                    # The same contrast in adoption, where stored.
                r = r.get("logit", r)                           # An estimate-only entry holds one block per scale.
                points = lambda i: adoption["ci95"][i] * 100 if adoption else ""       # noqa: E731
                rows.append({"section": section, "run_id": run_id, "model": model, "questions": questions,
                             "status": status, "contrast": text, "identifier": identifier, "scale": scale,
                             "kind": kind,
                             "predicted_sign": "" if kind == "estimate only" else "-" if r.get("direction") == -1 else "+",
                             "mean": float(r["mean"]), "ci95_low": float(r["ci95"][0]),
                             "ci95_high": float(r["ci95"][1]), "p": r.get("p", ""), "p_holm": r.get("p_holm", ""),
                             "supported": {True: "yes", False: "no"}.get(r.get("supported"), ""),
                             "adoption_points": adoption["mean"] * 100 if adoption else "",
                             "adoption_points_ci95_low": points(0), "adoption_points_ci95_high": points(1),
                             "groups": r["n_groups"], "source": path})
    order = list(CONTRASTS)
    return sorted(rows, key=lambda r: (order.index(r["identifier"]), list(SUMMARIES).index(r["run_id"])))


TABLES = {f.__name__: f for f in (tested_contrasts, run_overview, adoption_by_condition, track_record_gaps,
                                  confidence_by_record, stated_confidence_contrasts, peer_share_by_choice_set,
                                  choice_set_gaps, record_effect_by_choice_set)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=sorted(TABLES), help="table names (default: all)")
    args = parser.parse_args()
    for name in args.only or TABLES:
        write(name, TABLES[name]())


if __name__ == "__main__":
    main()
