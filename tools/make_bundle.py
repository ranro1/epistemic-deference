"""Build dist/epistemic-pilot-code.zip for Colab: code, prompts, configs, tests, notebooks and the
frozen archive inputs (data snapshot, screening, manifests). Never runs, weights or the virtualenv.

Run from the project root:  .venv/bin/python tools/make_bundle.py
"""
import datetime
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["README.md", "requirements.in", "requirements-dev.in", "configs", "prompts", "pilot", "tests",
           "notebooks", "tools", "docs", "archive/data", "archive/manifests"]


def files():
    for name in INCLUDE:
        path = ROOT / name
        for p in ([path] if path.is_file() else sorted(path.rglob("*"))):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".tmp") \
                    and not any(part.startswith(".") or part in ("runs", "dist")
                                for part in p.relative_to(ROOT).parts):
                yield p


def main():
    out = ROOT / "dist" / "epistemic-pilot-code.zip"
    out.parent.mkdir(exist_ok=True)
    listing = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files()}
    info = {"created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "files_sha256": listing}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in listing:
            z.write(ROOT / rel, rel)
        z.writestr("BUNDLE_INFO.json", json.dumps(info, indent=1, sort_keys=True) + "\n")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(listing), "files",
          hashlib.sha256(out.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    main()
