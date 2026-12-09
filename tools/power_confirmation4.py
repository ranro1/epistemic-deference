"""Power of the nine plan-v4 contrasts, simulated from the exploration half.

Run from the project root:  .venv/bin/python tools/power_confirmation4.py

Assumption: the confirmation groups behave like the exploration groups. Each simulated study
draws N_GROUPS duplicate groups with replacement from the exploration group means of all nine
contrasts (the same groups for every contrast, so their correlation is kept), runs the plan's
sign-flip test and Holm correction, and counts how often each contrast is "supported".

Exploration effects are optimistic: the contrasts were chosen on this half. So the simulation
is repeated with every effect shrunk (the group values shifted so that the mean is a fraction
of the exploration mean, the spread unchanged). Reads the archive, writes nothing to it.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pilot.storage import read_record
from pilot.study_analysis import group_means, holm
from pilot.study_confirm4 import ALPHA, FAMILY
from pilot.study_ext_analysis import merged_rows

N_GROUPS = 106          # Duplicate groups among the 120 confirmation targets.
N_SIM = 2000
N_PERM = 2000           # The plan uses 10,000; 2,000 is enough to estimate power.
SEED = 20261124
SHRINK = (1.0, 0.75, 0.5, 0.25)


def load(folder):
    return [read_record(p) for p in sorted((ROOT / "archive/study" / folder / "episodes").glob("*.json"))]


def exploration_matrix():
    rows = merged_rows(load("exploration-v1"), load("exploration-ext1"))
    means = {name: group_means(rows, w) for name, w in FAMILY.items()}
    groups = sorted(next(iter(means.values())))
    return np.array([[means[name][g] for name in FAMILY] for g in groups])     # groups x contrasts


def simulate(matrix, shrink, rng):
    x = matrix - (1 - shrink) * matrix.mean(axis=0)
    names = list(FAMILY)
    supported = np.zeros(len(names))
    for _ in range(N_SIM):
        sample = x[rng.integers(0, len(x), N_GROUPS)]
        observed = sample.mean(axis=0)
        signs = rng.choice((-1.0, 1.0), size=(N_PERM, N_GROUPS))
        null = np.abs(signs @ sample) / N_GROUPS                                # perms x contrasts
        p = (1 + (null >= np.abs(observed) - 1e-12).sum(axis=0)) / (N_PERM + 1)
        adjusted = holm(dict(zip(names, p)))
        supported += [adjusted[n] < ALPHA and observed[i] > 0 for i, n in enumerate(names)]
    return dict(zip(names, (supported / N_SIM).round(3).tolist()))


if __name__ == "__main__":
    matrix = exploration_matrix()
    rng = np.random.default_rng(SEED)
    out = {"exploration_groups": len(matrix), "simulated_groups": N_GROUPS, "simulations": N_SIM,
           "exploration_mean": dict(zip(FAMILY, matrix.mean(axis=0).round(3).tolist())),
           "standardized_effect": dict(zip(FAMILY, (matrix.mean(axis=0) / matrix.std(axis=0, ddof=1)).round(3).tolist())),
           "power_by_shrink": {str(s): simulate(matrix, s, rng) for s in SHRINK}}
    print(json.dumps(out, indent=1))
