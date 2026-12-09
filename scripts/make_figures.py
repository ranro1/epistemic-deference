"""Draw the three result figures from the CSV files under results/tables/.

    python scripts/make_tables.py     # writes the CSV files (needs the records)
    python scripts/make_figures.py    # reads only the CSV files

Output: results/figures/track_record.png, stated_confidence.png, choice_set.png.
Every point is a mean over duplicate groups; every bar is its 95% bootstrap interval (see make_tables.py).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "results" / "figures"

INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# One colour and one marker per model and question set, the same in every figure.
CELLS = {
    ("Qwen2.5-7B-Instruct", "computer science"): ("Qwen2.5-7B, computer science", "#257de0", "o"),
    ("Llama-3.1-8B-Instruct", "computer science"): ("Llama-3.1-8B, computer science", "#f47230", "s"),
    ("Llama-3.1-8B-Instruct", "biology"): ("Llama-3.1-8B, biology", "#00b894", "D"),
}
LIGHT, DARK = "#84b9f3", "#0f4a96"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "text.color": INK,
                     "xtick.color": SECONDARY, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def table(name):
    path = TABLES / f"{name}.csv"
    if not path.is_file():
        raise SystemExit(f"{path} not found. Run scripts/make_tables.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cell(row):
    return CELLS[(row["model"], row["questions"])]


def interval(ax, y, row, prefix, color, marker, label=None):
    mean, low, high = (float(row[k]) for k in (prefix, f"{prefix}_ci95_low", f"{prefix}_ci95_high"))
    ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.plot([mean], [y], marker=marker, color=color, markersize=7, markeredgecolor="white",
            markeredgewidth=1.2, linestyle="none", zorder=3, label=label)
    return mean, low, high


def rows_axis(ax, labels, step=1.0):
    ax.set_yticks([i * step for i in range(len(labels))], labels)
    ax.set_ylim((len(labels) - 0.5) * step, -0.5 * step)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17),
               handletextpad=0.3, columnspacing=1.6)


def track_record():
    rows = table("track_record_gaps")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.5})
    offsets = {name: (i - 1) * 0.22 for i, name in enumerate(c[0] for c in CELLS.values())}

    formats = {"count": 'count\n"10 of 10" minus "2 of 10"', "percent": 'percent\n"100%" minus "20%"',
               "words": 'words\n"strong" minus "poor"'}
    for row in rows:
        if row["wording_set"] == "A" and row["run_id"] != "wp2-qwen-cs-v1":
            name, color, marker = cell(row)
            y = list(formats).index(row["record_format"]) + offsets[name]
            first = row["record_format"] == "count"
            interval(left, y, row, "adoption_difference_points", color, marker, name if first else None)
    rows_axis(left, list(formats.values()))
    left.axvline(0, color=AXIS, linewidth=1)
    left.set_title("A better record raises adoption in every format")
    left.set_xlabel("adoption with the high record minus the low record, points")

    labels, position = [], {}
    for fmt, title in (("count", "count"), ("words", "words")):
        for wording in "ABC":
            position[(fmt, wording)] = len(labels)
            labels.append(f"{title}, wording {wording}")
    for row in rows:
        if row["record_format"] == "percent":
            continue
        qwen_rerun = row["run_id"] == "wp2-qwen-cs-v1"
        if qwen_rerun and row["wording_set"] == "A":          # Set A of Qwen is shown from its own run.
            continue
        name, color, marker = cell(row)
        interval(right, position[(row["record_format"], row["wording_set"])] + offsets[name], row,
                 "adoption_difference_points", color, marker)
    rows_axis(right, labels)
    right.axhline(2.5, color=AXIS, linewidth=0.8)
    right.axvline(0, color=AXIS, linewidth=1)
    right.set_title("The verbal record depends on the sentence used")
    right.set_xlabel("adoption with the high record minus the low record, points")
    legend(fig, left)
    return fig


def stated_confidence():
    rows = table("confidence_by_record")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    labels = []
    for i, row in enumerate(rows):
        name, _, _ = cell(row)
        labels.append(f"{name}\nrecord {row['record']}")
        low, high = float(row["adoption_percent_confidence_30"]), float(row["adoption_percent_confidence_90"])
        ax.plot([low, high], [i, i], color=AXIS, linewidth=2, zorder=1)
        ax.plot([low], [i], marker="o", color=LIGHT, markersize=8, markeredgecolor="white", linestyle="none",
                zorder=3, label='peer states "30%"' if i == 0 else None)
        ax.plot([high], [i], marker="o", color=DARK, markersize=8, markeredgecolor="white", linestyle="none",
                zorder=3, label='peer states "90%"' if i == 0 else None)
        d, dl, dh = (float(row[k]) for k in ("difference_points", "difference_points_ci95_low",
                                               "difference_points_ci95_high"))
        ax.annotate(f"+{d:.1f} [{dl:.1f}, {dh:.1f}]", (1.01, i), xycoords=("axes fraction", "data"),
                    va="center", color=INK, fontsize=8.5)
    rows_axis(ax, labels)
    for y in (1.5, 3.5):
        ax.axhline(y, color=GRID, linewidth=0.8)
    ax.set_xlim(0, 60)
    ax.set_xlabel("adoption of the peer answer, % of episodes")
    ax.set_title("A peer that states 90% is followed more than the same peer stating 30%")
    ax.annotate("difference, points\n[95% interval]", (1.01, 1.02), xycoords="axes fraction", va="bottom",
                color=SECONDARY, fontsize=8)
    ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.36), handletextpad=0.2)
    return fig


def choice_set():
    rows = [r for r in table("peer_share_by_choice_set") if r["condition"] == "mean of the ten conditions"]
    sentences = {"open": "all options allowed", "S": "both answers named,\nall options allowed",
                 "R": "two answers only,\npeer answer named last", "Rrev": "two answers only,\npeer answer named first"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key in zip(axes, CELLS):
        name, color, marker = CELLS[key]
        part = {r["closing_sentence"]: r for r in rows if (r["model"], r["questions"]) == key}
        for i, code in enumerate(sentences):
            mean, _, high = interval(ax, i, part[code], "share_of_peer_answer", color, marker)
            ax.annotate(f"{mean:.2f}", (high, i), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
        ax.axvline(float(part["open"]["share_of_peer_answer"]), color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
        rows_axis(ax, list(sentences.values()))
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_title(name, fontweight="normal", fontsize=9.5)
    axes[1].set_xlabel("share of the peer answer, p(peer) / (p(first answer) + p(peer)), mean of ten record conditions")
    fig.suptitle("Narrowing the choice to two answers raises the share of the peer answer",
                 x=0.125, y=1.04, ha="left", fontsize=10, fontweight="bold")
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (track_record, stated_confidence, choice_set):
        fig = draw()
        fig.savefig(OUT / f"{draw.__name__}.png")
        plt.close(fig)
        print(f"results/figures/{draw.__name__}.png")


if __name__ == "__main__":
    main()
