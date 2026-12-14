"""Plot the least online tolerance needed to cover all feasible plans."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def draw(src, dest):
    with src.open(encoding="utf8", newline="") as inp:
        rows = [r for r in csv.DictReader(inp) if r["reference"] == "published"]
    d = [int(r["day"]) for r in rows]
    assert d == list(range(1, 21))
    f = [float(r["llf_pct"]) for r in rows]
    g = [float(r["optimum_upper_pct"]) for r in rows]
    navy, teal, amber, grey = "#162F48", "#08776F", "#B84B1A", "#44566A"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "pdf.fonttype": 42,
            "axes.labelcolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#A1B1BD",
            "axes.linewidth": 0.6,
            "xtick.color": grey,
            "ytick.color": grey,
            "text.color": navy,
            "ytick.major.size": 0,
            "xtick.major.size": 2.2,
            "axes.axisbelow": True,
            "legend.fontsize": 7.1,
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(3.49, 1.69))
    fig.subplots_adjust(left=0.124, right=0.985, top=0.975, bottom=0.235)
    ax.set(
        xlim=(0.45, 20.55), ylim=(0, 9.05), xticks=[1, 4, 8, 12, 16, 20], yticks=[0, 2, 4, 6, 8]
    )
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(axis="y", color="#E2E9F0", lw=0.5)
    ax.vlines(d, g, f, color="#8EA7BE", lw=0.8, zorder=1)
    ax.axhline(2, color=amber, ls=(0, (3, 2)), lw=0.85, zorder=2)
    ax.plot(
        d,
        f,
        ls="none",
        marker="o",
        mfc="white",
        mec=navy,
        mew=0.82,
        ms=3.25,
        label="LLF",
        zorder=3,
    )
    ax.plot(
        d,
        g,
        ls="none",
        marker="s",
        mfc=teal,
        mec=teal,
        mew=0.3,
        ms=3.2,
        label="Best single allocation",
        zorder=3,
    )
    ax.set_xlabel("Workday in chronological order", labelpad=1.3)
    ax.set_ylabel("Required tolerance (%)", labelpad=2.4)
    ax.annotate(
        "Sept. 9",
        xy=(4, f[3]),
        xytext=(4.58, 8.09),
        fontsize=6.8,
        ha="left",
        va="center",
        color=navy,
    )
    ax.legend(
        loc="upper right",
        borderaxespad=0.18,
        handlelength=1.1,
        handletextpad=0.38,
        labelspacing=0.43,
    )
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / "openings.pdf", metadata={"CreationDate": None, "Creator": "Paper 5"})
    fig.savefig(dest / "openings.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    draw(here / "coverage.csv", here.parents[1] / "certification/figures")
