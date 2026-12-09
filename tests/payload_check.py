"""The setup cell's pilot imports, run against the notebook's own payload only (added 2026-12-04).

A notebook carries its code as a base64 zip. The tests of a notebook usually put the run module's names straight
into the namespace, so a module missing from the payload is only found on Colab. This helper extracts the payload of
a built notebook into an empty directory and runs every `from pilot... import ...` of the setup cell in a fresh,
isolated interpreter whose only pilot package is the extracted one.
"""
import ast
import base64
import io
import re
import subprocess
import sys
import zipfile

import nbformat as nb


def payload_imports(notebook, directory):
    """Returns (number of import statements run, the interpreter's stderr). Raises if any import fails."""
    book = nb.read(str(notebook), as_version=4)
    code = [c.source for c in book.cells if c.cell_type == "code"]
    boot = next(s for s in code if "b64decode(" in s)
    blob = base64.b64decode(re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", boot).group(1))
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(directory)
    setup = next(s for s in code if "from pilot.storage import" in s and "design = read_record" in s)
    statements = [ast.unparse(node) for node in ast.parse(setup).body
                  if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("pilot")]
    assert statements, "no pilot import in the setup cell"
    script = f"import sys\nsys.path.insert(0, {str(directory)!r})\n" + "\n".join(statements) + \
             "\nimport pilot\nassert pilot.__file__.startswith(" + repr(str(directory)) + "), pilot.__file__\n"
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return len(statements), done.stderr
