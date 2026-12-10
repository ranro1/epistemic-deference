"""Check that the study code, prompts and designs are the files that were frozen before the data were collected.

Each design in archive/manifests/, and the manifest each run wrote when it started, stores the SHA-256 of
the code, the prompt files and the other design files it was frozen with. This script recomputes those checksums from the files in this repository and
compares. A difference means a frozen file was changed after the freeze.

    python scripts/verify_frozen_code.py

Exit status 0 when nothing differs, 1 otherwise. Checksums of the record archives are checked by
scripts/fetch_records.py when the records are downloaded.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEX64 = re.compile(r"[0-9a-f]{64}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


CODE_TABLES = {"code_sha256", "analysis_sha256", "analysis_code_sha256", "sha256"}


def named_file(root, key, name):
    """The file a name inside a checksum table refers to, or None when the table is not about code or prompts."""
    if key in CODE_TABLES:
        stem = name[:-3] if name.endswith(".py") else name
        return root / "pilot" / f"{stem}.py"
    if key == "prompts_sha256":
        return root / "prompts_study" / f"{name}.txt"
    return None


def entries(node, trail=()):
    """Yield (json path, key, name or None, checksum) for every checksum stored in a design."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = trail + (key,)
            if "sha256" in key and isinstance(value, str) and HEX64.fullmatch(value):
                yield "/".join(here), key, None, value
            elif "sha256" in key and isinstance(value, dict):
                for name, digest in value.items():
                    if isinstance(digest, str) and HEX64.fullmatch(digest):
                        yield "/".join(here), key, name, digest
            else:
                yield from entries(value, here)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from entries(value, trail + (str(i),))


def main(root=ROOT):
    targets = json.loads((root / "scripts" / "checksum_targets.json").read_text(encoding="utf-8"))
    designs = sorted((root / "archive" / "manifests").rglob("*.json"))
    # Each run also wrote a manifest when it started; it is inside the records and inside the sample.
    for folder in (root / "data" / "sample", root / "archive" / "study"):
        designs += sorted(folder.rglob("manifest.json")) if folder.is_dir() else []
    checked = {"code and prompt files": 0, "design files": 0}
    elsewhere = 0
    differences = []
    for design in designs:
        rel = design.relative_to(root).as_posix()
        for path, key, name, digest in entries(json.loads(design.read_text(encoding="utf-8"))):
            if name is not None:
                target, kind = named_file(root, key, name), "code and prompt files"
            else:
                listed = targets.get(f"{rel}::{path}")
                target, kind = (root / listed if listed else None), "design files"
            if target is None:
                elsewhere += 1          # a record archive, or a checksum computed from content
                continue
            checked[kind] += 1
            actual = sha256(target) if target.is_file() else "missing"
            if actual != digest:
                differences.append(f"DIFFERS  {target.relative_to(root).as_posix()}\n"
                                   f"         frozen in {rel} ({path})")
    for line in sorted(set(differences)):
        print(line)
    print(f"{len(designs)} design files read. "
          f"{checked['code and prompt files']} checksums of code and prompt files and "
          f"{checked['design files']} checksums of design files compared: {len(differences)} differ.")
    print(f"{elsewhere} further checksums refer to the record archives or are computed from content; "
          f"they are not checked here.")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
