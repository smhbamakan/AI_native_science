"""Figure 2 of the Perspective: pre-registered v3 tests H5 and H7, from v3_per_seed.csv.
Usage: python3 -I make_figure_v3.py [output.png]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def paired(ax, y0, y1, labels, colors):
    for u, v in zip(y0, y1):
        ax.plot([0, 1], [u, v], color="#d4d3ce", lw=0.7, zorder=1)
    rng = np.random.default_rng(1)
    for j, (y, c) in enumerate(((y0, colors[0]), (y1, colors[1]))):
        ax.scatter(j + rng.uniform(-0.05, 0.05, len(y)), y, s=14, color=c, zorder=2)
        ax.plot([j - 0.18, j + 0.18], [np.median(y)] * 2, color="black", lw=1.8, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels); ax.set_xlim(-0.45, 1.45)


def main(out="kdp_v3_results.png"):
    V = pd.read_csv(HERE / "v3_per_seed.csv")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.5})
    paired(a, V.err_agent, V.err_lab, ["two agents,\nagent-level lens", "two laboratories,\nlaboratory-level lens"], ["#9a9a9a", "#eb6834"])
    a.set_ylabel("Final knowledge-state error")
    a.set_title(f"Requiring two laboratories lowers error\n({(V.err_lab < V.err_agent).sum()} of {len(V)} seeds)", loc="left")
    paired(b, V.rho_nodecay, V.rho_decay, ["no forgetting", "memory decay"], ["#9a9a9a", "#2a78d6"])
    b.set_ylabel("Credit vs true contribution\n(Spearman ρ)")
    b.axhline(0, color="#52514e", lw=0.6, ls=":", zorder=0)
    b.set_title(f"Forgetting makes credit track contribution\n({(V.rho_decay > V.rho_nodecay).sum()} of {len(V)} seeds)", loc="left")
    for ax, L in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kdp_v3_results.png")
