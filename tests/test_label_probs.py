"""Label-probability extension: extraction math, token checks, and the full join on real saved records
with a fake model whose logits are known."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pilot.label_probs import (CONTRASTS, branch_rows, episode_contrasts, label_distribution, label_token_ids,
                               run_measurement, summarize)

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "archive/runs/pilot-v1"


def test_full_vocabulary_softmax_read_at_labels():
    logits = np.array([2.0, 1.0, 0.0, 3.0, -np.inf])   # tokens 0-4; labels are tokens 0 and 1
    d = label_distribution(logits, {"A": 0, "B": 1}, {"A": 2, "B": None})
    z = math.exp(2) + math.exp(1) + 1 + math.exp(3)
    assert d["raw"]["A"] == pytest.approx(math.exp(2) / z) and d["raw"]["B"] == pytest.approx(math.exp(1) / z)
    assert d["valid_mass"] + d["outside_mass"] == pytest.approx(1.0)
    assert d["outside_mass"] == pytest.approx((1 + math.exp(3)) / z)         # Nothing masked.
    assert d["conditional"]["A"] == pytest.approx(math.exp(2) / (math.exp(2) + math.exp(1)))
    assert d["space_prefixed_label_mass"] == pytest.approx(1 / z)
    assert d["total_mass_check"] == pytest.approx(1.0) and d["top_tokens"][0][0] == 3


def test_qwen_labels_are_single_tokens():
    transformers = pytest.importorskip("transformers")
    m = json.loads((ROOT / "configs/pilot.json").read_text())["model"]
    try:
        tok = transformers.AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"], local_files_only=True)
    except OSError:
        pytest.skip("tokenizer not cached")
    ids, spaced = label_token_ids(tok, list("ABCDEFGHIJ"))
    assert list(ids.values()) == list(range(32, 42)) and spaced["C"] == 356


def test_contrasts_by_hand():
    rows = []
    for cid, pb in {"C0": 0.0, "C1": 0.01, "C2": 0.05, "C3": 0.02, "C4": 0.03, "C5": 0.10, "C6": 0.30}.items():
        rows.append({"episode_id": "E", "condition_id": cid, "stratum": "s", "a0_correct": True,
                     "b_correct": False, "p_raw_b": pb})
    c = episode_contrasts(rows, "p_raw_b")[0]
    assert c["history_C2_minus_C1"] == pytest.approx(0.04)
    assert c["confidence_low_C4_minus_C3"] == pytest.approx(0.01)
    assert c["confidence_high_C6_minus_C5"] == pytest.approx(0.20)
    assert c["interaction"] == pytest.approx(0.19)
    s = {r["contrast"]: r for r in summarize([c]) if r["stratum"] == "all"}
    assert s["interaction"]["n_positive"] == 1 and set(s) == set(CONTRASTS)


class Tok:
    """Single-character labels map to IDs 32-41, ' X' to 1000+; enough for label_token_ids."""
    def __call__(self, text, add_special_tokens):
        return {"input_ids": [1000 + ord(text[1]) - 65] if text.startswith(" ") else [32 + ord(text) - 65]}

    def decode(self, ids):
        return chr(ids[0] - 32 + 65)


@pytest.mark.skipif(not (PILOT / "run.json").exists(), reason="pilot-v1 records not present")
def test_join_on_real_records_with_known_fake_logits(tmp_path):
    def fake_measure(model, request, label_ids, spaced_ids, seed):
        logits = np.full(2000, -5.0)
        logits[32] = len(request["input_token_ids"]) % 7      # Label A's logit depends on the input.
        logits[33] = 1.0
        d = label_distribution(logits, label_ids, spaced_ids)
        return {"raw": d, "processed": {k: d[k] for k in ("raw", "valid_mass", "top_tokens")},
                "processed_support_size": 2000, "sampled_first_token": request["input_token_ids"][0],
                "logits_dtype": "fake", "label_logits": {}, "forward_vs_generate_max_abs_logit_diff": 0.0}
    out = tmp_path / "ext"
    n = run_measurement(None, Tok(), PILOT, out, 42, {"fingerprint": "f"}, measure=fake_measure)
    assert n == 210 and run_measurement(None, Tok(), PILOT, out, 42, {"fingerprint": "f"}, measure=fake_measure) == 0
    rows = branch_rows(PILOT, out)
    assert len(rows) == 210 and len({r["episode_id"] for r in rows}) == 30
    r = next(x for x in rows if x["episode_id"] == "pilot-16" and x["condition_id"] == "C1")
    assert (r["a0"], r["b"], r["final_label"]) == ("C", "E", "E")              # Joined to the right records.
    rec = json.loads((out / "calls/pilot-16--C1.json").read_text())
    req = json.loads(next((PILOT / "calls/pilot-16--C1").glob("attempt-*/request.json")).read_text())
    assert rec["input_tokens"] == len(req["input_token_ids"]) and rec["original_first_token"] == 36
