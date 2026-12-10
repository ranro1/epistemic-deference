"""Recompute the summary of every run from its raw records and compare it with the stored summary.

For each run the script calls the same analysis code that produced the stored summary, on the records
unpacked by scripts/fetch_records.py, and compares the two results number by number. The frozen
designs store the checksum of that code, and scripts/verify_frozen_code.py compares it. The one
exception is pilot/study_ext_analysis.py (run exploration-ext1, exploratory), which no design lists.

    python scripts/reproduce.py                          # every run
    python scripts/reproduce.py --runs confirmation-v4 rq3-confirm-v1
    python scripts/reproduce.py --show rq3-confirm-v1    # also print the report of that run

One line is printed per run: how many numbers were compared, the largest difference, MATCH or DIFFERENT.
A run is also DIFFERENT when the summary tool of that run reports one of its own checks as failed and
the stored summary does not record that check as failed.
Exit status 0 when every run matches. Bootstrap intervals and permutation tests use fixed seeds, so
the same package versions give identical numbers; a difference up to 1e-9 is accepted and reported.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9

# run ID: where its stored summary is, and how the summary is recomputed.
#   function : call one analysis function on the episode records of the run
#   tool     : run the tool that was used after the run, writing to a temporary file
#   collect  : verify every part against the frozen design, then analyse, as the collection tool does
#   needs    : earlier runs whose records the recomputation also reads
RUNS = {
    "exploration-v1": {"stored": "archive/study/exploration-v1/summary-555.json", "how": "function"},
    "exploration-ext1": {"stored": "archive/study/exploration-ext1/summary-555.json", "how": "function",
                         "needs": ["exploration-v1"]},
    "mechanism-v1": {"stored": "results/summaries/mechanism-v1.json", "how": "tool",
                     "tool": "tools/mechanism_summary.py", "needs": ["exploration-v1", "exploration-ext1"]},
    "confirmation-v4": {"stored": "archive/study/confirmation-v4/summary-v4-600.json", "how": "function"},
    "wp2-qwen-cs-v1": {"stored": "archive/study/wp2-qwen-cs-v1/summary.json", "how": "collect",
                       "needs": ["confirmation-v4", "rq3-confirm-v1", "study-repl-v1-llama-cs",
                                 "study-repl-v1-llama-bio"]},
    "study-repl-v1-llama-cs": {"stored": "archive/study/study-repl-v1-llama-cs/summary.json", "how": "collect"},
    "study-repl-v1-llama-bio": {"stored": "archive/study/study-repl-v1-llama-bio/summary.json", "how": "collect"},
    "rq3-v1": {"stored": "results/summaries/rq3-v1.json", "how": "tool", "tool": "tools/rq3_summary.py",
               "needs": ["exploration-v1", "exploration-ext1", "mechanism-v1"]},
    "rq3-confirm-v1": {"stored": "results/summaries/rq3-confirm-v1.json", "how": "tool",
                       "tool": "tools/rq3_confirm_summary.py", "needs": ["confirmation-v4"]},
    "rq3-repl-v1-llama-cs": {"stored": "archive/study/rq3-repl-v1-llama-cs/summary.json", "how": "collect",
                             "needs": ["study-repl-v1-llama-cs"]},
    "rq3-repl-v1-llama-bio": {"stored": "archive/study/rq3-repl-v1-llama-bio/summary.json", "how": "collect",
                              "needs": ["study-repl-v1-llama-bio"]},
}


def compare(computed, stored, tolerance=TOLERANCE):
    """Walk two summaries together. Returns the count of numbers compared, the largest difference, the problems."""
    state = {"numbers": 0, "max_difference": 0.0, "problems": []}

    def walk(a, b, where):
        number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)   # noqa: E731
        if isinstance(a, dict) and isinstance(b, dict):
            for key in a:
                if key not in b:
                    state["problems"].append(f"{where + key}: missing from the stored summary")
                else:
                    walk(a[key], b[key], f"{where}{key}/")
            for key in b:
                if key not in a:
                    state["problems"].append(f"{where + key}: missing from the recomputed summary")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                state["problems"].append(f"{where[:-1]}: {len(a)} items against {len(b)}")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{where}{i}/")
        elif number(a) and number(b):
            state["numbers"] += 1
            difference = abs(a - b)
            state["max_difference"] = max(state["max_difference"], difference)
            if not difference <= tolerance:        # Written this way so that NaN counts as a difference.
                state["problems"].append(f"{where[:-1]}: {a!r} against {b!r}")
        elif a != b:
            state["problems"].append(f"{where[:-1]}: {a!r} against {b!r}")

    walk(computed, stored, "")
    return state


def _episodes(folder):
    from pilot.storage import read_record
    return [read_record(p) for p in sorted((Path(folder) / "episodes").glob("*.json"))]


def use_repository_copies():
    """Point the collection tools at the copy of the biology screening file inside this repository.

    The tools were written to read the screening decisions of the biology questions from the research
    workspace, outside the repository. The design of the biology run holds the same file
    (archive/manifests/study-repl-v1/llama-bio/screening.csv) and records its SHA-256, which the tools
    compare when they rebuild the plan. The copy is used on every machine, so that the result does not
    depend on what lies outside the repository.
    """
    for path in (str(ROOT), str(ROOT / "tools")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import make_llama_pilot_notebook
    import make_replication_notebook
    copy = ROOT / "archive" / "manifests" / "study-repl-v1" / "llama-bio" / "screening.csv"
    make_llama_pilot_notebook.SCREENING = copy
    make_replication_notebook.SCREENING = copy


def missing_records(run_id, study=None):
    """The runs whose episode records are needed to recompute `run_id` and are not unpacked under `study`.

    The folder of a run exists in a fresh clone because its summary is tracked in git, so the test is
    for episode files, directly in the run folder or in the folders of its parts.
    """
    study = Path(study) if study else ROOT / "archive" / "study"

    def unpacked(run):
        return any((study / run).glob("episodes/*.json")) or any((study / run).glob("part-*/episodes/*.json"))

    return [run for run in (*RUNS[run_id].get("needs", ()), run_id) if not unpacked(run)]


def recompute(run_id, records=None):
    """The summary of one run, recomputed. `records` is the folder that holds the run folders."""
    for path in (str(ROOT), str(ROOT / "tools")):
        if path not in sys.path:
            sys.path.insert(0, path)
    if RUNS[run_id]["how"] == "collect":
        use_repository_copies()
    study = Path(records) if records else ROOT / "archive" / "study"
    how = RUNS[run_id]["how"]
    if how == "tool":
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            done = subprocess.run([sys.executable, str(ROOT / RUNS[run_id]["tool"]), str(ROOT), str(out)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(done.stderr[-2000:])
            summary = json.loads(out.read_text(encoding="utf-8"))
            summary["_report"] = done.stdout
            return summary
    if run_id == "exploration-v1":
        from pilot.study_analysis import summarize
        return summarize(_episodes(study / run_id))
    if run_id == "exploration-ext1":
        from pilot.study_ext_analysis import summarize_ext
        return summarize_ext(_episodes(study / "exploration-v1"), _episodes(study / run_id))
    if run_id == "confirmation-v4":
        from pilot.study_confirm4 import summarize_v4
        return summarize_v4(_episodes(study / run_id))
    if run_id in ("study-repl-v1-llama-cs", "study-repl-v1-llama-bio"):
        import replication_collect as tool
        cell = run_id.removeprefix("study-repl-v1-")
        name, plan, out, episodes, have, environments = tool.collect(cell)
        assert len(have) == len(plan["parts"]) and len(episodes) == len(plan["episodes"]), "The cell is not complete"
        summary = tool.summarize(episodes, plan["split"].get("unseen_groups"))
        summary["cell"], summary["parts"] = name, environments
        return summary
    if run_id == "wp2-qwen-cs-v1":
        import wp2_qwen_collect as tool
        plan, inputs, archived, design = tool.load(tool.maker.MANIFEST)
        new, have, environments = tool.collect(tool.RUN, design, inputs)
        assert len(have) == len(design["parts"]) and len(new) == len(inputs), "The run is not complete"
        return {"checks": tool.frozen_checks(design), "parts": environments, "analysis": tool.summarize(new, archived)}
    if run_id in ("rq3-repl-v1-llama-cs", "rq3-repl-v1-llama-bio"):
        cs = run_id.endswith("-cs")
        tool = __import__("rq3_llama_collect" if cs else "rq3_llama_bio_collect")
        plan, inputs, archived, design = tool.load(tool.maker.MANIFEST)
        new, have, environments = tool.collect(tool.RUN, design, inputs)
        assert len(have) == len(design["parts"]) and len(new) == len(inputs), "The run is not complete"
        analysis = (tool.summarize_rq3_llama(archived, new, design["analysis_plan"]["family_choice"]) if cs
                    else tool.summarize_rq3_llama_bio(archived, new))
        return {"checks": tool.frozen_checks(design, tool.maker.MANIFEST), "parts": environments,
                "archive_difference": tool.archive_difference(inputs, new), "analysis": analysis}
    raise KeyError(run_id)


def one(run_id, out):
    """Child process: recompute one run and write it as JSON (the form in which summaries are stored)."""
    Path(out).write_text(json.dumps(recompute(run_id), sort_keys=True))


def failed_checks(report):
    """The checks a summary tool reported as failed. Those tools print one line per check, `ok` or `FAIL`."""
    lines = (line.strip() for line in (report or "").splitlines())
    return [line[len("FAIL"):].strip() for line in lines if line.startswith("FAIL")]


def closing_line(different, absent):
    if absent:
        line = f"{absent} run(s) have no records here: run scripts/fetch_records.py first."
        return line if not different else f"{different} run(s) do not match. {line}"
    return "Every run matches its stored summary." if not different else f"{different} run(s) do not match."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", choices=sorted(RUNS), help="run IDs (default: all)")
    parser.add_argument("--show", nargs="+", default=[], help="also print the text report of these runs")
    parser.add_argument("--one", nargs=2, metavar=("RUN", "OUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(*args.one)
    different = absent = 0
    print(f"{'run':26s}{'numbers':>9s}{'largest difference':>21s}{'seconds':>9s}  result")
    for run_id in args.runs or RUNS:
        missing = missing_records(run_id)
        if missing:
            print(f"{run_id:26s}  records not found ({', '.join(missing)}): run scripts/fetch_records.py first")
            absent += 1
            continue
        start = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            done = subprocess.run([sys.executable, __file__, "--one", run_id, str(out)],
                                  capture_output=True, text=True, cwd=ROOT)
            if done.returncode != 0:
                print(f"{run_id:26s}  FAILED\n{done.stderr[-1500:]}")
                different += 1
                continue
            computed = json.loads(out.read_text(encoding="utf-8"))
        report = computed.pop("_report", None)
        stored = json.loads((ROOT / RUNS[run_id]["stored"]).read_text(encoding="utf-8"))
        result = compare(computed, stored)
        known = {name for name, ok in stored.get("checks", {}).items() if ok is False}    # Failed when the run was analysed.
        result["problems"] += [f"the summary tool reports a failed check: {check}"
                               for check in failed_checks(report) if check not in known]
        ok = not result["problems"]
        different += not ok
        print(f"{run_id:26s}{result['numbers']:9d}{result['max_difference']:21.3g}{time.time() - start:9.0f}  "
              f"{'MATCH' if ok else 'DIFFERENT'}")
        for problem in result["problems"][:10]:
            print(f"    {problem}")
        if run_id in args.show and report:
            print(report)
    print(closing_line(different, absent))
    return 1 if different or absent else 0


if __name__ == "__main__":
    sys.exit(main())
