"""Slide-sized versions of the result figures -> slides/img/*.png

Same data and colors as code/05_plots.py, but fewer panels and bigger text so they are readable on a slide.
Run from anywhere:  python slides/make_figures.py
"""
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches  # noqa: F401
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from common import DATA, load_jsonl  # noqa: E402
from prompts import CLASSIFIER_LABEL, EMOTIONS  # noqa: E402

OUT = os.path.join(HERE, "img")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.family": "Calibri", "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlecolor": INK,
    "axes.titlesize": 17, "legend.frameon": False,
})
TITLE = {"angry": "Angry", "happy": "Happy", "sad": "Sad", "apathetic": "Apathetic"}


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else float("nan")


ds = load_jsonl(os.path.join(DATA, "dose_sweep.jsonl"))
base = [r for r in ds if r["method"] == "baseline"]

# ---------------------------------------------------------------- dose response: emotion + fluency rows
fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
for c, e in enumerate(EMOTIONS):
    lab = CLASSIFIER_LABEL[e]
    prompt = [r for r in ds if r["emotion"] == e and r["method"] == "prompt"]
    ln = [r for r in ds if r["emotion"] == e and r["method"] == "neuron"][0]
    vl = [r for r in ds if r["emotion"] == e and r["method"] == "vector"][0]
    for row, metric in enumerate([lambda r: r["scores"][lab], lambda r: r["distinct3"]]):
        ax = axes[row, c]
        if row == 1:
            ax.axhspan(-0.05, 0.8, color="#f4f3f0", zorder=0)
        for m, color, name in [("vector", BLUE, "persona vector"), ("neuron", ORANGE, "single neuron")]:
            xs = sorted({r["x"] for r in ds if r["emotion"] == e and r["method"] == m})
            ys = [mean(metric(r) for r in ds if r["emotion"] == e and r["method"] == m and r["x"] == x)
                  for x in xs]
            xs, ys = [0.0] + xs, [mean(metric(r) for r in base)] + ys
            ax.plot(xs, ys, color=color, lw=2.6, marker="o", ms=5, label=name)
        ax.axhline(mean(metric(r) for r in prompt), color=INK2, lw=1.4, ls="--", label="system prompt")
        ax.axhline(mean(metric(r) for r in base), color=MUTED, lw=1.8, ls=":", label="no steering")
        ax.set_ylim(-0.03, 1.03)
        if row == 0:
            ax.set_title(f"{TITLE[e]} ({lab})\nvector L{vl['layer']}  ·  neuron L{ln['layer']}N{ln['neuron']}",
                         loc="left", fontsize=15.5)
        if c == 0:
            ax.set_ylabel(["P(target emotion)", "Fluency (distinct-3)"][row])
        if row == 1:
            ax.set_xlabel("strength (× median residual norm)")
h, l = axes[0, 0].get_legend_handles_labels()
h.append(matplotlib.patches.Patch(color="#f4f3f0")); l.append("fluency < 0.8: repetitive / broken")
fig.legend(h, l, loc="lower center", ncol=5, fontsize=13.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "dose_response.png"), dpi=220)
plt.close(fig)

# ---------------------------------------------------------------- how many neurons
fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), sharey=True)
for c, e in enumerate(EMOTIONS):
    lab = CLASSIFIER_LABEL[e]
    ax = axes[c]
    ks = sorted({r["k"] for r in ds if r["emotion"] == e and r["method"].startswith("top")})
    for dz, color in [(0.5, "#f2a882"), (1.0, ORANGE)]:
        ys = [mean(r["scores"][lab] for r in ds if r["emotion"] == e and r["method"] == f"top{k}" and r["x"] == dz)
              for k in ks]
        fl = [mean(r["distinct3"] for r in ds if r["emotion"] == e and r["method"] == f"top{k}" and r["x"] == dz)
              for k in ks]
        ax.plot(ks, ys, color=color, lw=2.6, marker="o", ms=6, label=f"each neuron dose {dz}")
        for k, y, f in zip(ks, ys, fl):
            if f < 0.7:
                ax.plot(k, y, marker="x", color=INK, ms=11, mew=2.4)
    ax.axhline(mean(r["scores"][lab] for r in base), color=MUTED, lw=1.8, ls=":", label="no steering")
    ax.plot([], [], marker="x", color=INK, ls="", ms=10, mew=2.4, label="output broken (repetitive)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_title(f"{TITLE[e]} ({lab})", loc="left")
    ax.set_xlabel("neurons steered together")
    ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("P(target emotion)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=13)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(OUT, "topk.png"), dpi=220)
plt.close(fig)
print("saved to", OUT)
