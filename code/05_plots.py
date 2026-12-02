"""Step 5: figures for the slides -> results/figures/*.png"""
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FIGURES, load_jsonl
from prompts import CLASSIFIER_LABEL, EMOTIONS

FIG = FIGURES

# palette (validated reference categorical slots 1-2; neutral inks for text/reference)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlecolor": INK,
    "axes.titlesize": 12, "legend.frameon": False,
})
TITLE = {"angry": "Angry (anger)", "happy": "Happy (joy)", "sad": "Sad (sadness)",
         "apathetic": "Apathetic (neutral*)"}


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else float("nan")


# ------------------------------------------------------------------ 1. layer sweep heatmap
ls = load_jsonl(os.path.join(DATA, "layer_sweep.jsonl"))
layers = sorted({r["layer"] for r in ls if r["layer"] >= 0})
# first column = no steering (same 10 questions), then one column per steered layer
M = np.array([[mean(r["scores"][CLASSIFIER_LABEL[e]] for r in ls if r["emotion"] == "none")]
              + [mean(r["scores"][CLASSIFIER_LABEL[e]] for r in ls
                      if r["emotion"] == e and r["layer"] == L and r["alpha"] == 0.5) for L in layers]
              for e in EMOTIONS])
fig, ax = plt.subplots(figsize=(10.8, 3.2))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.axvline(0.5, color="white", lw=4)
ax.set_xticks(range(len(layers) + 1), ["none"] + [f"L{L}" for L in layers])
ax.set_yticks(range(len(EMOTIONS)), [TITLE[e] for e in EMOTIONS])
ax.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if M[i, j] > 0.55 else INK)
ax.set_title("Vector steering by layer (alpha = 0.5): classifier probability of target emotion  (none = no steering)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_layer_sweep.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 2. dose-response: vector vs neuron
ds = load_jsonl(os.path.join(DATA, "dose_sweep.jsonl"))
base = [r for r in ds if r["method"] == "baseline"]
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
for c, e in enumerate(EMOTIONS):
    lab = CLASSIFIER_LABEL[e]
    prompt = [r for r in ds if r["emotion"] == e and r["method"] == "prompt"]
    for row, (metric, ylab) in enumerate([(lambda r: r["scores"][lab], "P(target emotion)"),
                                          (lambda r: r["distinct3"], "Fluency (distinct 3-grams)"),
                                          (lambda r: r["words"], "Answer length (words)")]):
        ax = axes[row, c]
        for m, color, name in [("vector", BLUE, "Dense vector"), ("neuron", ORANGE, "Single neuron")]:
            xs = sorted({r["x"] for r in ds if r["emotion"] == e and r["method"] == m})
            ys = [mean(metric(r) for r in ds if r["emotion"] == e and r["method"] == m and r["x"] == x)
                  for x in xs]
            xs, ys = [0.0] + xs, [mean(metric(r) for r in base)] + ys
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4, label=name)
        ax.axhline(mean(metric(r) for r in prompt), color=INK2, lw=1.2, ls="--", label="System prompt")
        ax.axhline(mean(metric(r) for r in base), color=MUTED, lw=1.4, ls=":", label="No steering")
        ax.set_ylim(*((-0.03, 1.03) if row < 2 else (-3, 125)))
        if row == 0:
            ln = [r for r in ds if r["emotion"] == e and r["method"] == "neuron"][0]
            vl = [r for r in ds if r["emotion"] == e and r["method"] == "vector"][0]
            ax.set_title(f"{TITLE[e]}\nvector@L{vl['layer']}  vs  neuron L{ln['layer']}N{ln['neuron']}", loc="left")
        if c == 0:
            ax.set_ylabel(ylab)
        if row == 2:
            ax.set_xlabel("Dose (x median residual norm)")
axes[0, 0].legend(loc="upper right", fontsize=9)
fig.suptitle("Same dose unit, two methods: how strong is the emotion, and does the text stay fluent?",
             x=0.01, ha="left", color=INK, fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_dose_response.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ 3. how many neurons?
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for c, e in enumerate(EMOTIONS):
    lab = CLASSIFIER_LABEL[e]
    ax = axes[c]
    ks = sorted({r["k"] for r in ds if r["emotion"] == e and r["method"].startswith("top")})
    for dz, color in [(0.5, BLUE), (1.0, ORANGE)]:
        ys = [mean(r["scores"][lab] for r in ds if r["emotion"] == e and r["method"] == f"top{k}" and r["x"] == dz)
              for k in ks]
        fl = [mean(r["distinct3"] for r in ds if r["emotion"] == e and r["method"] == f"top{k}" and r["x"] == dz)
              for k in ks]
        ax.plot(ks, ys, color=color, lw=2, marker="o", ms=5, label=f"each neuron dose {dz}")
        for k, y, f in zip(ks, ys, fl):
            if f < 0.7:  # mark broken (repetitive) outputs
                ax.plot(k, y, marker="x", color=INK, ms=9, mew=2)
    vec = [r for r in ds if r["emotion"] == e and r["method"] == "vector" and r["x"] == 0.5]
    ax.axhline(mean(r["scores"][lab] for r in vec), color=INK2, lw=1.2, ls="--", label="dense vector, alpha 0.5")
    ax.axhline(mean(r["scores"][lab] for r in base), color=MUTED, lw=1.4, ls=":", label="no steering")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_title(TITLE[e], loc="left")
    ax.set_xlabel("number of neurons steered")
    ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("P(target emotion)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=10)
fig.suptitle("How many neurons does it take?  (x = output became repetitive / broken, fluency < 0.7)",
             x=0.01, ha="left", color=INK, fontsize=13)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(FIG, "fig3_topk.png"), dpi=200)
plt.close(fig)
print("saved figures to", FIG)
