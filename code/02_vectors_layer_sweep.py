"""Step 2: build emotion vectors (mean diff emotion - neutral, per layer) and find the best layer.

Vector steering at layer L: resid_out[L] += alpha * med[L] * v_hat_L, on held-out EVAL questions
asked with NO system prompt. Scored with the emotion classifier (+ perplexity for fluency).
Outputs: results/cache/vectors.pt, results/data/layer_sweep.jsonl
"""
import os
import time

import torch

from common import CACHE, DATA, build_messages, generate_steered, load_model, save_jsonl
from evaluate import emotion_scores, perplexity
from prompts import CLASSIFIER_LABEL, EMOTIONS, EVAL_QUESTIONS

d = torch.load(os.path.join(CACHE, "acts.pt"))
resid, conds, med = d["resid"], d["conds"], d["med"]
conds = list(conds)
idx = {c: [i for i, x in enumerate(conds) if x == c] for c in set(conds)}
mean = {c: resid[ix].mean(0) for c, ix in idx.items()}           # [32, 2560]
vec = {e: mean[e] - mean["neutral"] for e in EMOTIONS}            # raw diff per layer
vhat = {e: v / v.norm(dim=-1, keepdim=True) for e, v in vec.items()}
torch.save({"vec": vec, "vhat": vhat, "med": med}, os.path.join(CACHE, "vectors.pt"))
print("||diff|| / med per layer (angry):", [round(vec["angry"][L].norm().item() / med[L], 2) for L in range(32)])

LAYERS = list(range(4, 28, 2))
ALPHAS = [0.5, 1.0]
QS = EVAL_QUESTIONS[:10]

tok, model = load_model()
rows, chats, specs = [], [], []
for q in QS:  # unsteered baseline
    rows.append({"emotion": "none", "layer": -1, "alpha": 0.0, "question": q})
    chats.append(build_messages(q)); specs.append([])
for e in EMOTIONS:
    for L in LAYERS:
        for a in ALPHAS:
            for q in QS:
                rows.append({"emotion": e, "layer": L, "alpha": a, "question": q})
                chats.append(build_messages(q))
                specs.append([(L, a * med[L] * vhat[e][L])])

t = time.time()
outs = generate_steered(tok, model, chats, specs, max_new_tokens=100, batch_size=40)
print(f"generated {len(outs)} in {time.time() - t:.0f}s")
ppl = perplexity(tok, model, [r["question"] for r in rows], outs)
sc = emotion_scores(outs)
for r, o, p, s in zip(rows, outs, ppl, sc):
    r.update(response=o, ppl=p, scores=s)
save_jsonl(os.path.join(DATA, "layer_sweep.jsonl"), rows)

# summary table: mean target-emotion prob (and median ppl) per emotion x layer x alpha
import statistics as st
base = [r for r in rows if r["emotion"] == "none"]
print("baseline:", {e: round(st.mean(r["scores"][CLASSIFIER_LABEL[e]] for r in base), 2) for e in EMOTIONS},
      "ppl", round(st.median(r["ppl"] for r in base), 1))
for e in EMOTIONS:
    lab = CLASSIFIER_LABEL[e]
    print(f"\n{e} ({lab})   " + "  ".join(f"a={a}: prob / ppl" for a in ALPHAS))
    for L in LAYERS:
        cells = []
        for a in ALPHAS:
            sub = [r for r in rows if r["emotion"] == e and r["layer"] == L and r["alpha"] == a]
            cells.append(f"{st.mean(r['scores'][lab] for r in sub):.2f} / {st.median(r['ppl'] for r in sub):6.1f}")
        print(f"  L{L:2d}   " + "    ".join(cells))
