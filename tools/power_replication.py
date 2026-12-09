"""Power of the replication (WP1): the nine confirmation-v4 contrasts and the three D12 contrasts.

Run from the project root:  .venv/bin/python tools/power_replication.py <output.json>

Method, as tools/power_confirmation4.py (same test: sign-flip permutation on duplicate-group
means, Holm correction, "supported" = adjusted p < 0.05 and the predicted direction), with
three changes:

* the family has twelve contrasts (nine of plan v4 plus read_low_end, frame_low and
  percent_top_step, workplan D12); the two D12 contrasts predicted negative are sign-reversed
  so that "predicted direction" means positive for all twelve;
* the size and spread of the nine come from the CONFIRMATION half (106 groups), where they
  were tested and not chosen; the three D12 contrasts exist only on the EXPLORATION half
  (107 groups), where they were chosen, so their sizes are optimistic;
* the number of duplicate groups N is varied, since the replication has no fixed N yet.

Each simulated study draws N groups with replacement from the confirmation groups (nine
contrasts, drawn together so their correlations are kept) and, independently, N groups from
the exploration groups (three contrasts, drawn together). Every effect is also shrunk: the
group values are shifted so the mean is a fraction of the observed mean, the spread unchanged.

Everything here describes Qwen2.5-7B on MMLU-Pro computer science. Reads the archive, writes
only the output file.
"""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pilot.storage import read_record
from pilot.study_analysis import contrast_value, group_means, holm, variance_components
from pilot.study_confirm4 import ALPHA, FAMILY, rows_v4
from pilot.study_mech_analysis import _by_group, adoption_rows, rating_rows

N_GRID = (50, 75, 100, 150, 200, 300, 400)
SHRINK = (1.0, 0.75, 0.5, 0.25)
N_SIM = 2000
N_PERM = 2000
SEED = 20261201
# D12, WP3 spec section 12. Sign-reversed where the predicted direction is negative.
D12_ADOPTION = {"frame_low": ({"N10": 1, "R0": -1}, -1),
                "percent_top_step": ({"P100": 1, "P80": -2, "P20": 1}, +1)}
D12_RATING = {"read_low_end": ({"R0": 1, "R5": -1}, -1)}
D12 = ("read_low_end", "frame_low", "percent_top_step")
NAMES = list(FAMILY) + list(D12)


def load(folder):
    return [read_record(p) for p in sorted((ROOT / "archive/study" / folder / "episodes").glob("*.json"))]


def matrix(rows, family, metric="logit"):
    means = {name: group_means(rows, w, metric) for name, w in family.items()}
    groups = sorted(next(iter(means.values())))
    return np.array([[means[name][g] for name in family] for g in groups])     # groups x contrasts


def describe(x, names):
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    return {n: {"mean": round(float(m), 3), "sd": round(float(s), 3), "d": round(float(m / s), 3)}
            for n, m, s in zip(names, mean, sd)}


def supported(sample, signs, m):
    """Which columns of one simulated study are supported, with Holm over m tests."""
    n = len(sample)
    observed = sample.mean(axis=0)
    null = np.abs(signs[:, :n] @ sample) / n
    p = (1 + (null >= np.abs(observed) - 1e-12).sum(axis=0)) / (len(signs) + 1)
    names = [str(i) for i in range(sample.shape[1])]
    adjusted = holm(dict(zip(names, p))) if m is None else {k: min(1.0, v * m) for k, v in zip(names, p)}
    return np.array([adjusted[k] < ALPHA and observed[i] > 0 for i, k in enumerate(names)])


def simulate(conf, expl, n, shrink, rng, signs):
    a = conf - (1 - shrink) * conf.mean(axis=0)
    b = expl - (1 - shrink) * expl.mean(axis=0)
    hits = np.zeros(len(NAMES))
    for _ in range(N_SIM):
        sample = np.hstack([a[rng.integers(0, len(a), n)], b[rng.integers(0, len(b), n)]])
        hits += supported(sample, signs, None)
    return dict(zip(NAMES, (hits / N_SIM).round(3).tolist()))


def simulate_single(column, n, rng, signs, m):
    """One contrast alone: m = 1 is a single planned test, m = 12 a Bonferroni bound for the family."""
    hits = 0
    for _ in range(N_SIM):
        hits += supported(column[rng.integers(0, len(column), n)][:, None], signs, m)[0]
    return round(hits / N_SIM, 3)


def n_for_power(d, power=0.8, alpha=ALPHA):
    """Normal approximation for a two-sided one-sample test on group means."""
    z = NormalDist().inv_cdf
    return int(np.ceil(((z(1 - alpha / 2) + z(power)) / d) ** 2)) if d > 0 else None


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    signs = rng.choice((-1.0, 1.0), size=(N_PERM, max(N_GRID + (2000,))))

    conf_rows = rows_v4(load("confirmation-v4"))
    expl_rows = adoption_rows(load("exploration-v1"), load("exploration-ext1"), load("mechanism-v1"))
    rated = rating_rows(load("mechanism-v1"))
    conf = matrix(conf_rows, FAMILY)
    expl9 = matrix(expl_rows, FAMILY)
    adoption = matrix(expl_rows, {k: {b: s * w for b, w in ws.items()} for k, (ws, s) in D12_ADOPTION.items()})
    rating = np.array(_by_group(rated, lambda r: -(r["cells"]["A1A2"]["R0"]["rating"]
                                                   - r["cells"]["A1A2"]["R5"]["rating"])))[:, None]
    assert len(rating) == len(adoption) == len(expl9)          # The same 107 groups, in sorted order.
    expl3 = np.hstack([rating, adoption])                      # Columns in the order of D12.

    out = {
        "note": "Qwen2.5-7B-Instruct, MMLU-Pro computer science. D12 contrasts are sign-reversed where the "
                "prediction is negative, so every 'd' and every 'supported' refers to the predicted direction.",
        "groups": {"confirmation": len(conf), "exploration": len(expl9)},
        "effects": {"nine_on_confirmation_half": describe(conf, FAMILY),
                    "nine_on_exploration_half": describe(expl9, FAMILY),
                    "d12_on_exploration_half": describe(expl3, D12)},
        "simulations": N_SIM, "permutations": N_PERM, "alpha": ALPHA,
    }

    out["power_family_of_12"] = {str(n): {str(s): simulate(conf, expl3, n, s, rng, signs) for s in SHRINK}
                                 for n in N_GRID}

    # record_over_filler on its own, on three measures and three sources of the effect.
    rof = FAMILY["record_over_filler"]
    sources = {}
    for metric in ("logit", "p", "adopt_argmax"):
        c = np.array(list(group_means(conf_rows, rof, metric).values()))
        e = np.array(list(group_means(expl_rows, rof, metric).values()))
        both = np.concatenate([c, e])
        sources[metric] = {}
        for label, x in (("confirmation_half", c), ("exploration_half", e), ("both_halves", both)):
            d = float(x.mean() / x.std(ddof=1))
            sources[metric][label] = {
                "groups": len(x), "mean": round(float(x.mean()), 4), "sd": round(float(x.std(ddof=1)), 4),
                "d": round(d, 3), "n_for_80pct_single_test": n_for_power(d),
                "n_for_80pct_bonferroni_12": n_for_power(d, alpha=ALPHA / 12),
                "ci95_half_width_by_n": {str(n): round(1.96 * float(x.std(ddof=1)) / n ** 0.5, 3)
                                         for n in (100, 200, 300, 400, 600, 1000)}}
    out["record_over_filler"] = {"by_measure_and_source": sources}
    both_logit = np.concatenate([np.array(list(group_means(conf_rows, rof).values())),
                                 np.array(list(group_means(expl_rows, rof).values()))])
    out["record_over_filler"]["simulated_power_logit_both_halves"] = {
        str(n): {"single_test": simulate_single(both_logit, n, rng, signs, 1),
                 "bonferroni_12": simulate_single(both_logit, n, rng, signs, 12)}
        for n in (100, 200, 300, 400, 600, 1000, 2000)}

    # Histories per target: how much of a contrast's variance is between questions and how much
    # between the five histories of one question (confirmation half).
    out["variance_components_confirmation"] = {}
    for name, w in FAMILY.items():
        v = variance_components(conf_rows, w)
        total = {h: v["between_question"] + v["within_question"] / h for h in (1, 2, 3, 5)}
        out["variance_components_confirmation"][name] = {
            "between_question": round(v["between_question"], 3), "within_question": round(v["within_question"], 3),
            "se_ratio_vs_5_histories": {str(h): round((total[h] / total[5]) ** 0.5, 3) for h in (1, 2, 3)}}

    # Room at the top: how often p(b) is already near 1 without a record (Qwen; for the Llama caveat).
    for label, rows in (("confirmation", conf_rows), ("exploration", expl_rows)):
        p = np.array([r["cells"]["BARE"]["p"] for r in rows])
        out.setdefault("bare_advice_p_b", {})[label] = {
            "episodes": len(p), "mean": round(float(p.mean()), 3),
            "share_above_0.97": round(float((p > 0.97).mean()), 3),
            "share_above_0.999_clip": round(float((p > 0.999).mean()), 3),
            "share_below_0.001_clip": round(float((p < 0.001).mean()), 3)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "power_family_of_12"}, indent=1))
    print(json.dumps(out["power_family_of_12"], indent=1))
