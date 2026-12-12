"""Recompute coverage by choice and draw the two empirical figures."""

import csv
from pathlib import Path
from math import comb
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


here = Path(__file__).resolve().parent
root = here.parent / "experiments"
out = here / "figures"
out.mkdir(exist_ok=True)
navy, blue, teal, amber, grey, light = (
    "#162F48",
    "#1A548D",
    "#08776F",
    "#B84B1A",
    "#505D6D",
    "#DCE4EB",
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "axes.labelsize": 7.6,
        "axes.titlesize": 8.1,
        "axes.titleweight": "bold",
        "axes.titlecolor": navy,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.labelcolor": navy,
        "pdf.fonttype": 42,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A3AFBC",
        "axes.linewidth": 0.6,
        "text.color": navy,
        "axes.axisbelow": True,
        "ytick.major.size": 0,
        "xtick.major.size": 2.0,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.4,
        "lines.linewidth": 1.3,
    }
)


def read(path):
    with (root / path).open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def save(fig, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None, "Creator": "Paper 5"})
    fig.savefig(out / (name + ".png"), dpi=200)
    plt.close(fig)


def base(ax):
    ax.grid(axis="y", lw=0.55, color=light)
    ax.tick_params(axis="y", pad=2.3)
    ax.tick_params(axis="x", pad=2.5)


def top(ax, title):
    ax.set_title(title, loc="left", pad=7)


rows = read("menus/results/fleets.csv")
checked = []
for row in rows:
    if row["split"] != "new":
        continue
    with np.load(root / "menus" / "results" / (row["fleet"] + ".npz")) as z:
        xr = z["test_errors"]
        good = xr <= 1 / 50
    assert xr.shape == (int(row["entries"]) + 1, 450)
    assert int(row["single_pass"]) == sum(good[0])
    hits = good[1:]
    j = int(np.argmax(hits.sum(axis=1)))
    most = hits[j]
    other = hits[1 - j] if len(hits) == 2 else np.zeros(450, dtype=bool)
    assert int(row["fixed_member_pass"]) == int(most.sum())
    assert int(row["menu_pass"]) == int((most | other).sum())
    assert (
        np.all(good[0] == most)
        if len(hits) == 1
        else (np.any(most & ~other) and np.any(other & ~most))
    )
    d = {
        "fleet": row["fleet"],
        "group": row["group"],
        "entries": len(hits),
        "top_index": j,
        "minimax": int(good[0].sum()),
        "fixed": int(most.sum()),
        "selected": int((most | other).sum()),
        "both": int((most & other).sum()),
        "only_top": int((most & ~other).sum()),
        "only_other": int((other & ~most).sum()),
        "neither": int((~(most | other)).sum()),
    }
    checked.append(d)
with (here / "selection.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(d), lineterminator="\n")
    w.writeheader()
    w.writerows(checked)
pairs = [row for row in checked if row["entries"] == 2]
assert len(checked) == 40 and len(pairs) == 32
assert min(x["only_other"] for x in pairs) == 44


def totals(rows):
    return {
        key: sum(d[key] for d in rows)
        for key in ["minimax", "fixed", "selected", "both", "only_top", "only_other", "neither"]
    }


summary = {
    "all": totals(checked),
    "pairs": totals(pairs),
    "singleton": totals([r for r in checked if r["entries"] == 1]),
    "pairs_A": totals([r for r in pairs if r["group"] == "A"]),
    "pairs_B": totals([r for r in pairs if r["group"] == "B"]),
}
assert list(summary["all"].values())[:3] == [14939, 14449, 17936]
assert list(summary["pairs"].values())[3:] == [5806, 5089, 3487, 18]


def num_weights(K):
    d = [1] + [0] * (3 * K * K)
    for i in range(1, K + 1):
        for j in range(i, len(d)):
            d[j] += d[j - i]
    return sum(d)


bounds = {
    str(K): ((1 + K**3) * comb(2 * K, K) * num_weights(K) - 1).bit_length()
    for K in [10, 20, 25, 50, 100]
}
assert bounds["50"] == 335
summary["public_upper_bound_bits_by_K"] = bounds
(here / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
print(summary)
by = read("menus/results/budget.csv")
plans = json.loads((here / "continuum" / "three_plans.json").read_text())["plans"]
curve = np.asarray(plans, dtype=float) / 10000
assert curve.shape == (3, 25) and len(set(curve[:, 0])) == 1
fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.12), gridspec_kw={"width_ratios": [1, 1.02]})
fig.subplots_adjust(left=0.076, right=0.992, top=0.858, bottom=0.296, wspace=0.222)
for ax in (a, b):
    base(ax)
top(a, "(a) Three incompatible plans")
a.set_ylim(0, 940)
a.set_yticks([0, 300, 600, 900])
a.set_xlabel("Slot", labelpad=2)
a.set_ylabel("Request (kW)", labelpad=2)
a.bar(0, curve[0, 0], 0.59, color=navy, zorder=3)
a.axvline(0.5, lw=0.6, color="#A1B6C6", ls="--")
for i, (color, hatch) in enumerate([(blue, ""), (amber, ""), (teal, "")]):
    a.bar(
        np.arange(1, 9) + 0.255 * (i - 1),
        curve[i, 1:9],
        0.232,
        color=color,
        zorder=3,
        label="Plan " + ("I", "II", "III")[i],
        hatch=hatch,
    )
a.annotate(
    "344.02",
    xy=(0, curve[0, 0]),
    xytext=(0, 3),
    textcoords="offset points",
    ha="center",
    va="bottom",
    fontsize=6.7,
)
a.set_xlim(-0.55, 8.55)
a.set_xticks(np.arange(9))
a.legend(
    loc="upper center",
    bbox_to_anchor=(0.51, -0.315),
    ncol=3,
    borderpad=0,
    columnspacing=1.08,
    handlelength=0.85,
)
top(b, "(b) Holding the fitted menu fixed")
ordered = sorted(
    (r for r in rows if r["split"] == "new"), key=lambda z: int(z["fixed_member_pass"])
)
s, t = ([int(r[k]) / 4.5 for r in ordered] for k in ["fixed_member_pass", "menu_pass"])
assert all(int(r["entries"]) == 2 for r in ordered[:32])
x = np.arange(1, 41)
b.vlines(x, s, t, lw=0.82, color="#98ADC1", zorder=1)
b.scatter(x, t, s=10.5, marker="s", color=teal, lw=0, zorder=2)
b.scatter(x, s, s=9, marker="o", edgecolor=navy, facecolor="white", lw=0.78, zorder=3)
b.set_xlim(0.0, 41)
b.set_xticks([1, 10, 20, 30, 40])
b.set_ylim(59, 103)
b.set_yticks([60, 70, 80, 90, 100])
b.set_ylabel("Plans covered (%)", labelpad=2)
b.set_xlabel("Fleets ranked by fixed coverage", labelpad=2)
b.axvline(32.5, color="#B3C1CC", ls="--", lw=0.6)
b.text(36.6, 78, "One\nentry", color=grey, fontsize=7.1, ha="center")
dots = [
    Line2D([0], [0], marker="o", mfc="white", mec=navy, ls="", ms=3.6),
    Line2D([0], [0], marker="s", mfc=teal, mec=teal, ls="", ms=3.4),
]
b.legend(
    dots,
    ["Best fixed member", "Select by plan"],
    bbox_to_anchor=(0.51, -0.315),
    ncol=2,
    loc="upper center",
    borderpad=0,
    handlelength=0.8,
    columnspacing=1.05,
)
save(fig, "choices")
fig, axs = plt.subplots(1, 2, figsize=(6.85, 1.87))
fig.subplots_adjust(left=0.069, right=0.99, bottom=0.303, top=0.854, wspace=0.095)
b, c = axs
for ax in axs:
    base(ax)
    ax.set_ylim(18, 104)
    ax.set_yticks([20, 40, 60, 80, 100])
b.set_ylabel("Plans covered (%)", labelpad=2)
for ax, group, heading in [(b, "A", "(a) Heterogeneous rates"), (c, "B", "(b) Mixed urgency")]:
    top(ax, heading)
    for key, mark, color, ls in [
        ("Priority-Portfolio-Menu", "D", amber, "--"),
        ("A4C-Menu", "o", blue, "-"),
    ]:
        rates = []
        for k in range(5):
            part = [
                r
                for r in by
                if r["split"] == "new"
                and r["group"] == group
                and int(r["bits"]) == k
                and r["method"] == (key if k else "LLF-Time")
            ]
            assert len(part) == 20
            rates.append(sum(int(r["passed"]) for r in part) / 90.0)
        ax.plot(
            range(5),
            rates,
            marker=mark,
            ms=3.8 if ls == "--" else 2.95,
            ls=ls,
            mfc="white" if ls == "--" else color,
            markeredgewidth=0.95,
            color=color,
            clip_on=False,
        )
    ax.set_xticks(range(5))
    ax.set_xlim(-0.16, 4.16)
    ax.set_xlabel("Bits per decision", labelpad=2)
    if ax is c:
        ax.set_yticklabels([])
fig.legend(
    c.lines[::-1],
    ["A4C", "Rule portfolio"],
    loc="lower center",
    bbox_to_anchor=(0.52, 0.003),
    ncol=2,
    columnspacing=1.3,
    borderpad=0,
)
save(fig, "budgets")
slots = read("replay/slots.csv")
day = [r for r in slots if r["regime"] == "Stress-Derate50" and r["date"] == "2019-09-23"]
assert len(day) == 28
fig, a = plt.subplots(figsize=(3.49, 1.75))
fig.subplots_adjust(left=0.139, right=0.988, bottom=0.23, top=0.82)
base(a)
modes = [("llf", "LLF", grey), ("first", "First switch", amber), ("a4c", "Full A4C", teal)]
times = np.array([int(r["slot"]) for r in day])
sw = [int(r["slot"]) for r in day if int(r["a4c_code"])]
for ix in sw:
    a.axvline(ix, color="#AEC7D7", lw=0.7, zorder=0, ls="--")
    a.plot(ix, 12.7, marker="v", color=navy, ms=3, clip_on=False)
for offset, (key, title, color) in enumerate(modes):
    y = np.array([float(r[key + "_kw"]) - float(r["target_kw"]) for r in day])
    a.bar(times + (offset - 1) * 0.285, y, 0.27, label=title, color=color, lw=0, zorder=3)
a.set_xlim(-0.5, 27.7)
a.set_ylim(-7.2, 13)
a.set_yticks([-6, 0, 6, 12])
a.set_ylabel("Draw minus plan (kW)", labelpad=2)
a.axhline(0, lw=0.68, color="#8999A7")
ticks = [0, 6, 12, 18, 24]
a.set_xticks(ticks, [day[i]["time_local"] for i in ticks])
a.legend(
    loc="lower center",
    bbox_to_anchor=(0.48, 1.03),
    ncol=3,
    columnspacing=1.1,
    handlelength=1,
    borderaxespad=0,
)
save(fig, "switches")
