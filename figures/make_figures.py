"""Draw the README figures:  python figures/make_figures.py

The mask comes from tah_mini's own code. The other numbers are copied from the
paper tables named in each title.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tah_mini import duo_causal_mask  # noqa: E402

INK, SOFT, BLUE, GREY, GOLD = "#12203F", "#4A5878", "#2456C8", "#A9B8D4", "#FFB81C"
plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 160})


def mask_figure():
    depths = [3, 1, 2, 3]
    cells = [(i, d) for d in (1, 2, 3) for i, n in enumerate(depths, 1) if n >= d]
    pos, dep = map(torch.tensor, zip(*cells))
    mask = duo_causal_mask(pos, dep, pos, dep)
    n = len(cells)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    for r in range(n):
        for c in range(n):
            fill = "white" if not mask[r, c] else GOLD if cells[r] == (3, 2) else BLUE
            ax.add_patch(plt.Rectangle((c + .05, r + .05), .9, .9, fc=fill, ec=GREY, lw=.8))
    for b in (4, 7):
        ax.plot([b, b], [0, n], color=INK, lw=1.6)
        ax.plot([0, n], [b, b], color=INK, lw=1.6)
    ax.set(xlim=(0, n), ylim=(n, 0), xticks=[i + .5 for i in range(n)],
           yticks=[i + .5 for i in range(n)], aspect="equal")
    names = [f"t{i}" for i, _ in cells]
    ax.set_xticklabels(names); ax.set_yticklabels(names)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for mid, name in ((2, "pass 1"), (5.5, "pass 2"), (8, "pass 3")):
        ax.text(mid, -.85, name, ha="center", weight="bold")
        ax.text(-.95, mid, name, va="center", rotation=90, weight="bold")
    ax.text(n / 2, -1.4, "what it can read (keys)", ha="center", color=SOFT)
    ax.text(-1.5, n / 2, "who is reading (queries)", va="center", rotation=90, color=SOFT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(HERE / "duo_causal_mask.png", bbox_inches="tight", facecolor="white")


def bars(name, title, rows, xlabel):
    fig, ax = plt.subplots(figsize=(8.2, .62 * len(rows) + 1.3))
    for y, (label, value, strong) in enumerate(rows):
        ax.barh(y, value, height=.55, color=BLUE if strong else GREY)
        ax.text(value + .8, y, f"{value:g}", va="center", weight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis(); ax.tick_params(length=0); ax.set_xticks([])
    ax.set_xlabel(xlabel, color=SOFT, loc="left")
    ax.set_title(title, loc="left", weight="bold", fontsize=13, x=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(HERE / name, bbox_inches="tight", facecolor="white")


mask_figure()
bars("gain_breakdown.png", "More than half of TaH's gain survives with looping off",
     [("Always loops (AlwaysThink)", 39.9, False), ("Always loops (Ouro)", 46.9, False),
      ("Standard, one pass", 47.5, False), ("TaH, looping turned off", 49.6, True),
      ("TaH, looping on", 51.3, True)],
     "Average accuracy (%) over 9 benchmarks, 1.7B models. Paper Tables 2 and 7.")
bars("oracle_gap.png", "The learned decider is far from the perfect one",
     [("Standard, one pass", 52, False), ("TaH, learned decider", 54, True),
      ("TaH, oracle decider", 80, True)],
     "Accuracy (%) on 100 MATH problems, 0.6B model. Paper Table 12.")
