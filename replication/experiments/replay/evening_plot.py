"""Plot the September 30 two-entry menu from derived aggregate values."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent


def draw(source, dest):
    v = json.loads(source.read_text("utf8"))
    r, s = v["remaining_kwh"]
    cap = v["limit_1830_kwh"]
    navy, teal, grey = "#162F48", "#08776F", "#455568"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "pdf.fonttype": 42,
            "axes.labelcolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#A1B1BD",
            "axes.linewidth": 0.6,
            "xtick.color": grey,
            "ytick.color": grey,
            "text.color": navy,
            "ytick.major.size": 0,
            "xtick.major.size": 2.2,
            "axes.axisbelow": True,
        }
    )
    fig, ax = plt.subplots(figsize=(3.49, 1.28))
    fig.subplots_adjust(left=0.223, right=0.979, top=0.955, bottom=0.315)
    ax.set(
        xlim=(1.17, 6.06),
        ylim=(-0.48, 1.68),
        xticks=[1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6],
        yticks=[1, 0],
        yticklabels=["Portfolio", "LLF"],
    )
    ax.tick_params(axis="y", colors=navy, pad=2)
    ax.tick_params(axis="x", labelsize=6.8, pad=2.6)
    ax.xaxis.set_major_formatter("{x:g}")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(axis="x", color="#E4E9F0", lw=0.52)
    for y, t, col, m in [(1, r, teal, "s"), (0, s, navy, "o")]:
        ax.plot([t - cap, t], [y, y], color=col, lw=2.4, solid_capstyle="butt")
        for x in (t - cap, t):
            ax.plot(x, y, marker=m, ms=4.0, mfc=col, mec=col, lw=0)
            ax.annotate(
                f"{x:.3f}",
                xy=(x, y),
                xytext=(0, 4.25),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=col,
                fontsize=7,
            )
    ax.set_xlabel("Energy requested from 7 p.m. onward (kWh)", labelpad=2.3, fontsize=7.1)
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / "evening.pdf", metadata={"CreationDate": None, "Creator": "Paper 5"})
    fig.savefig(dest / "evening.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    draw(HERE / "evening.json", HERE.parents[1] / "certification/figures")
