"""Draw Figures 2 and 3 from the public integer and rational certificates."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
CERT = HERE / "certification"
WORK = HERE / "experiments" / "replay"
ink, blue, teal, rust, grey, grid = "#142B42", "#1B5082", "#00786F", "#BE511F", "#475868", "#D5DFE8"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "font.size": 7.8, "text.color": ink, "axes.labelcolor": ink,
    "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    "xtick.color": grey, "ytick.color": grey,
    "xtick.major.size": 2.3, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .55, "axes.edgecolor": "#8196A8",
    "axes.axisbelow": True, "axes.labelpad": 2.2,
    "legend.fontsize": 7.25, "legend.frameon": False,
    "legend.handlelength": 1.65, "legend.handletextpad": .45,
    "legend.columnspacing": 1.25, "legend.borderaxespad": 0,
    "lines.solid_capstyle": "butt",
})


def make(labels, height=1.84):
    f = plt.figure(figsize=(7.12, height))
    a = f.add_axes([.062, .207, .412, .545])
    b = f.add_axes([.565, .207, .426, .545])
    for ax, text in zip((a, b), labels):
        ax.tick_params(axis="x", pad=2.2)
        ax.tick_params(axis="y", pad=2.7)
        ax.grid(axis="y", lw=.50, color=grid)
        f.text(ax.get_position().x0 - .004, .963, text, va="top", fontsize=8.3, fontweight="bold")
    return f, a, b


def save(f, path):
    f.savefig(path, metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None})
    plt.close(f)


def fleets(out):
    with (CERT / "exact_tracking.csv").open(encoding="utf8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: r["fleet"])
    assert [v["fleet"] for v in rows] == [f"{k}{i}" for k in "AB" for i in range(100, 120)]
    x = np.arange(len(rows))
    hi = np.array([int(r["exact_bit_lower_bound"]) for r in rows])
    lo = np.array([int(r["bits_at_2pct"]) for r in rows])
    assert (hi >= 6).all() and (lo == 2).nonzero()[0].tolist() == [6]
    f, a, b = make(("(a)  First message for each fleet", "(b)  Three plans on fleet A106"))
    a.set(xlim=(-1, 40), ylim=(-.60, 15), yticks=(0, 3, 6, 9, 12, 15), ylabel="Bits")
    a.set_xticks([0, 6, 12, 18, 24, 30, 36], ["A100", "A106", "A112", "A118", "B104", "B110", "B116"])
    a.vlines(x, lo, hi, lw=.78, color="#92ABC0")
    a.axvline(19.5, ls=(0, (3, 2)), lw=.72, color=grey)
    a.plot(x, hi, ls="none", marker="^", ms=3.9, mfc="white", mew=.8, mec=blue, label="Exact (lower bound)")
    a.plot(x, lo, ls="none", marker="o", ms=3.35, mfc=teal, mew=0, label="2% (minimum)")
    a.set_xlabel("Fleet identifier")
    a.legend(loc="lower center", bbox_to_anchor=(.50, 1.044), ncol=2)
    p = np.array(json.loads((CERT / "continuum/three_plans.json").read_text("utf8"))["plans"]) / 10000
    assert p.shape == (3, 25) and len(set(p[:, 0])) == 1
    b.set(xlabel="Slot", ylabel="Request (kW)", xlim=(-.6, 24.6), ylim=(-12, 944),
          xticks=range(0, 25, 4), yticks=[0, 300, 600, 900])
    b.xaxis.set_minor_locator(MultipleLocator(1))
    for series, col, ls, name in zip(p, (blue, rust, teal), ("-", (0, (4.5, 2)), (0, (1.25, 1.45))), ("I", "II", "III")):
        b.stairs(series, np.arange(26) - .5, baseline=None, color=col, ls=ls, lw=1.25, label="Plan " + name)
    b.plot([0], [p[0, 0]], marker="o", mfc=ink, mec=ink, mew=.5, ms=3.5)
    b.legend(loc="lower center", bbox_to_anchor=(.50, 1.044), ncol=3)
    save(f, out / "fleets.pdf")


def evening(out):
    replay = json.loads((WORK / "evening.json").read_text("utf8"))
    d = {k: float(Fraction(v)) for k, v in json.loads((WORK / "evening_exact.json").read_text("utf8")).items()}
    lo, hi, c = d["tail_min"], d["tail_max"], d["port_limit"]
    f, a, b = make(("(a)  Plans by energy requested from 19:00", "(b)  Two allocations at 18:00"), height=1.78)
    p, q = (np.array(replay[k]) * 2 for k in ("ramp_kwh", "alternative_kwh"))
    assert p[0] == q[0] and p[1] != q[1] and max(p[4:]) == max(q[4:]) == 0
    assert abs(sum(p[2:]) / 2 - lo) < 1e-8 and abs(sum(q[2:]) / 2 - hi) < 1e-8
    a.set_position((.062, .216, .39, .528))
    a.set(ylabel="Power (kW)", xlabel="Slot start", ylim=(0, 50), yticks=range(0, 51, 10), xlim=(-.49, 3.46))
    a.set_xticks(range(4), ["18:00", "18:30", "19:00", "19:30"])
    a.bar([0], [p[0]], width=.56, color=ink, label="Common")
    a.text(0, p[0] + 1.6, f"{p[0]:.2f}", va="bottom", ha="center", fontsize=7.1)
    for v, off, color, label in ((p, -.16, teal, "1.601 kWh"), (q, .16, blue, "5.675 kWh")):
        a.bar(np.arange(1, 4) + off, v[1:4], width=.30, color=color, label=label,
              linewidth=.6, edgecolor=color, fill=(off < 0), hatch="//" if off > 0 else None)
        for i in range(1, 4):
            y = v[i]
            a.text(i + off, y + 1.6, f"{y:.1f}", color=color, ha="center", va="bottom", fontsize=6.9)
    a.legend(loc="lower center", bbox_to_anchor=(.50, 1.046), ncol=3, handlelength=1.1)
    b.set_position((.626, .216, .360, .531))
    b.grid(False)
    b.set(xlim=(1.15, 6.12), ylim=(-.45, 1.61), xlabel="Energy requested from 19:00 onward (kWh)")
    b.set_xticks([1.5, 2.5, 3.5, 4.5, 5.5])
    b.set_yticks([1, 0], ["Last EV first", "Others first"])
    b.spines["left"].set_visible(False)
    b.axvspan(hi - c, lo + c, facecolor="#EAF0F5", zorder=-1)
    b.text((hi - c + lo + c) / 2, 1.695, "Either allocation", fontsize=7.3, ha="center", va="bottom")
    for level, endpoints, color, marker in [(1, (lo, lo + c), teal, "s"), (0, (hi - c, hi), blue, "o")]:
        b.plot(endpoints, [level] * 2, lw=1.9, color=color, marker=marker, ms=4.3, mew=.3)
        for v in endpoints:
            b.text(v, level+.135, f"{v:.3f}", color=color, va="bottom", ha="center", fontsize=7.3)
    save(f, out / "deadline.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fleets(args.out)
    evening(args.out)
