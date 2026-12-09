"""Unpack downloaded parts of a replication cell, verify them, and run the frozen analysis once the cell is complete.

Run from the project root:
  .venv/bin/python -I tools/replication_collect.py llama-cs [bundle.zip ...]     # unpack and verify; status only
  .venv/bin/python -I tools/replication_collect.py llama-cs --analyse            # the frozen analysis, complete cell only

A bundle is the zip the notebook's last cell downloads: one zip per finished part inside it. Parts
are unpacked to archive/study/study-repl-v1-<cell>/part-NN/ and the bundle is kept beside them.
Verification, per part: the manifest names the frozen plan and the frozen code, the GPU is an L4,
the part holds exactly its planned episodes, and every episode's probability digest equals the one
the notebook recorded. Nothing about the model's choices is computed before --analyse, and
--analyse refuses an incomplete cell.
"""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_replication_notebook as freeze
from pilot.storage import commit_record, read_record, sha256_file, to_bytes
from pilot.study_repl import CALLS_PER_EPISODE, probability_digest
from pilot.study_repl_analysis import summarize

PLANS = {"llama-cs": freeze.cs_plan, "llama-bio": freeze.bio_plan}
# GPU type per cell: the frozen run rule, "L4 only" (deviation 01, A100 for llama-bio, was withdrawn before any call).
GPU = {"llama-cs": "L4", "llama-bio": "L4"}


def load_plan(cell):
    name, plan, groups = PLANS[cell]()
    design = read_record(freeze.MANIFEST / cell / "design.json")
    assert hashlib.sha256(to_bytes(plan)).hexdigest() == design["plan_sha256"], "The plan differs from the frozen one"
    return name, plan, design


def unpack_part(zip_path, out):
    part = out / ("part-" + zip_path.name[-6:-4])
    if part.exists():
        return
    with zipfile.ZipFile(zip_path) as inner:
        for name in inner.namelist():
            assert not name.startswith("/") and ".." not in Path(name).parts, name
        inner.extractall(part)
    print("unpacked", zip_path.name, sha256_file(zip_path))


def unpack(bundle, out):
    """Accepts a bundle (a zip of part zips) or one part zip downloaded on its own from the Colab Files panel."""
    out.mkdir(parents=True, exist_ok=True)
    kept = out / "bundles" / Path(bundle).name
    kept.parent.mkdir(exist_ok=True)
    if not kept.exists():
        shutil.copy2(bundle, kept)
    with zipfile.ZipFile(kept) as outer:
        names = outer.namelist()
        if "manifest.json" in names:                      # One part zip.
            return unpack_part(kept, out)
        for info in outer.infolist():
            assert "/" not in info.filename and info.filename.endswith(".zip"), info.filename
            inner_path = out / "bundles" / info.filename
            if not inner_path.exists():
                inner_path.write_bytes(outer.read(info))
            unpack_part(inner_path, out)


def verify_part(folder, k, plan, design, gpu):
    manifest, part = read_record(folder / "manifest.json"), read_record(folder / "part.json")
    assert manifest["plan_sha256"] == design["plan_sha256"], f"part {k}: other plan"
    assert all(manifest["code_sha256"][n + ".py"] == h for n, h in design["code_sha256"].items()), f"part {k}: other code"
    assert gpu in manifest["environment"]["gpu_name"], manifest["environment"]["gpu_name"]
    assert part["part"] == k and part["episodes"] == plan["parts"][k - 1], f"part {k}: other episodes"
    records = [read_record(folder / "episodes" / f"{eid}.json") for eid in part["episodes"]]
    assert len(list((folder / "episodes").glob("*.json"))) == len(records)
    for r in records:
        assert part["digests"][r["episode"]["episode_id"]] == probability_digest(r), r["episode"]["episode_id"]
        assert r["advice"]["blocked"] or len(r["calls"]) == CALLS_PER_EPISODE
    return records, manifest["environment"], part["technical"]


def collect(cell):
    name, plan, design = load_plan(cell)
    out = ROOT / "archive/study" / name
    records, have, environments = [], [], {}
    for k in range(1, len(plan["parts"]) + 1):
        folder = out / f"part-{k:02d}"
        if folder.exists():
            part_records, env, technical = verify_part(folder, k, plan, design, GPU[cell])
            records += part_records
            have.append(k)
            environments[k] = {"gpu": env["gpu_name"], "packages": env["packages"], "technical": technical}
    return name, plan, out, records, have, environments


if __name__ == "__main__":
    cell, rest = sys.argv[1], sys.argv[2:]
    name, plan, design = load_plan(cell)
    out = ROOT / "archive/study" / name
    for bundle in (a for a in rest if a != "--analyse"):
        unpack(bundle, out)
    name, plan, out, records, have, environments = collect(cell)
    total = len(plan["parts"])
    print(f"{name}: parts verified {have} of {total}; episodes {len(records)} of {len(plan['episodes'])}")
    for k, e in environments.items():
        print(f"  part {k}: {e['gpu']} | {json.dumps(e['technical'])}")
    if "--analyse" in rest:
        assert len(have) == total and len(records) == len(plan["episodes"]), "The cell is not complete"
        summary = summarize(records, plan["split"].get("unseen_groups"))
        summary["cell"], summary["parts"] = name, environments
        commit_record(out / "summary.json", summary)
        print("summary.json", sha256_file(out / "summary.json"))
