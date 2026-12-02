"""Step 3: find candidate 'emotion neurons' cheaply (no brute-force sweep), then rerank by testing.

Score for neuron n in layer L (simplified Apple-paper idea: activation difference x effect):
    z      = (mean act | emotion  -  mean act | neutral) / pooled std        (how differently it fires)
    align  = cos(W_down[:, n], v_hat_L)                                     (does its output point
                                                                              along the emotion vector?)
    score  = z * align        -> big positive = neuron fires more on emotion AND writes the emotion
                                  direction (or fires less and writes the opposite)
Push direction: dose sign = sign(align), so that the push moves the residual TOWARD the emotion.
Rerank: each top candidate steered alone at several doses on held-out questions.
Outputs: results/data/neuron_candidates.json, results/data/neuron_rerank.jsonl
"""
import json
import os
import statistics as st
import time

import torch

from common import CACHE, DATA, build_messages, generate_steered, get_layers, load_model, neuron_vector, save_jsonl
from evaluate import distinct3, emotion_scores, perplexity
from prompts import CLASSIFIER_LABEL, EMOTIONS, EVAL_QUESTIONS

SEARCH_LAYERS = list(range(6, 25))   # neuronary: personas live roughly in L5-L26; skip edges
TOP_K = 8
DOSES = [0.7, 1.5, 3.0]
QS = EVAL_QUESTIONS[:10]

d = torch.load(os.path.join(CACHE, "acts.pt"))
act, conds, med = d["act"].float(), list(d["conds"]), d["med"]
vhat = torch.load(os.path.join(CACHE, "vectors.pt"))["vhat"]
idx = {c: torch.tensor([i for i, x in enumerate(conds) if x == c]) for c in set(conds)}

tok, model = load_model()
layers = get_layers(model)

cands = {}
for e in EMOTIONS:
    a_e, a_n = act[idx[e]], act[idx["neutral"]]                       # [N, 32, 9216]
    diff = a_e.mean(0) - a_n.mean(0)
    pooled = ((a_e.var(0) + a_n.var(0)) / 2).sqrt() + 1e-4
    z = diff / pooled                                                 # [32, 9216]
    allc = []
    for L in SEARCH_LAYERS:
        W = layers[L].mlp.down_proj.weight.float()                    # [2560, 9216]
        cos = (vhat[e][L].to(W.device) @ W) / W.norm(dim=0)           # [9216]
        score = z[L].to(W.device) * cos
        top = torch.topk(score, TOP_K)
        for s, n in zip(top.values.tolist(), top.indices.tolist()):
            allc.append({"layer": L, "neuron": n, "score": s, "z": z[L, n].item(),
                         "cos": cos[n].item(), "sign": 1 if cos[n] > 0 else -1})
    allc.sort(key=lambda c: -c["score"])
    cands[e] = allc[:TOP_K]
    print(e, [(c["layer"], c["neuron"], round(c["score"], 2), round(c["z"], 2), round(c["cos"], 3)) for c in cands[e]])
json.dump(cands, open(os.path.join(DATA, "neuron_candidates.json"), "w"), indent=1)

# ---- rerank: each candidate alone, several doses
rows, chats, specs = [], [], []
for e in EMOTIONS:
    for c in cands[e]:
        for dose in DOSES:
            sd = dose * c["sign"]
            v = neuron_vector(model, c["layer"], c["neuron"], sd, med)
            for q in QS:
                rows.append({"emotion": e, "layer": c["layer"], "neuron": c["neuron"], "dose": sd, "question": q})
                chats.append(build_messages(q)); specs.append([(c["layer"], v)])
t = time.time()
outs = generate_steered(tok, model, chats, specs, max_new_tokens=100, batch_size=20)
print(f"generated {len(outs)} in {time.time() - t:.0f}s")
ppl = perplexity(tok, model, [r["question"] for r in rows], outs)
sc = emotion_scores(outs)
for r, o, p, s in zip(rows, outs, ppl, sc):
    r.update(response=o, ppl=p, scores=s)
save_jsonl(os.path.join(DATA, "neuron_rerank.jsonl"), rows)

for e in EMOTIONS:
    lab = CLASSIFIER_LABEL[e]
    print(f"\n{e} ({lab})  dose: " + "  ".join(f"{x}: prob/distinct3" for x in DOSES))
    for c in cands[e]:
        cells = []
        for dose in DOSES:
            sub = [r for r in rows if r["emotion"] == e and r["neuron"] == c["neuron"]
                   and r["layer"] == c["layer"] and abs(r["dose"]) == dose]
            cells.append(f"{st.mean(r['scores'][lab] for r in sub):.2f}/{st.mean(distinct3(r['response']) for r in sub):.2f}")
        print(f"  L{c['layer']}N{c['neuron']} ({'+' if c['sign'] > 0 else '-'})  " + "   ".join(cells))
