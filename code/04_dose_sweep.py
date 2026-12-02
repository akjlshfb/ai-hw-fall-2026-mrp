"""Step 4 (main experiment): dense vector vs single neuron vs top-k neurons, same dose unit.

For each emotion, on all 20 held-out questions (no system prompt):
  * vector   : best layer from step 2, alpha ladder
  * neuron   : best single neuron from step 3, dose ladder
  * top-k    : k best neurons (by step-3 rerank) together, each at dose 0.5 / 1.0
  * prompt   : the emotional system prompt (no steering) = reference
Output: results/data/dose_sweep.jsonl (+ results/data/neuron_ranking.json)
"""
import json
import os
import statistics as st
import time

from common import CACHE, DATA, build_messages, generate_steered, load_jsonl, load_model, neuron_vector, save_jsonl
import torch
from evaluate import distinct3, emotion_scores, perplexity
from prompts import CLASSIFIER_LABEL, EMOTIONS, EVAL_QUESTIONS, SYSTEM_PROMPTS
from settings import BEST_NEURON, VECTOR_LAYER

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
DOSES = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
TOPK = [1, 2, 4, 8]
TOPK_DOSES = [0.5, 1.0]

vecs = torch.load(os.path.join(CACHE, "vectors.pt"))
vhat, med = vecs["vhat"], vecs["med"]

# rank step-3 candidates by mean target prob at dose 0.7
rer = load_jsonl(os.path.join(DATA, "neuron_rerank.jsonl"))
ranked = {}
for e in EMOTIONS:
    lab = CLASSIFIER_LABEL[e]
    keys = {(r["layer"], r["neuron"], 1 if r["dose"] > 0 else -1) for r in rer if r["emotion"] == e}
    sc = {k: st.mean(r["scores"][lab] for r in rer if r["emotion"] == e and (r["layer"], r["neuron"]) == k[:2]
                     and abs(abs(r["dose"]) - 0.7) < 1e-6) for k in keys}
    ranked[e] = sorted(keys, key=lambda k: -sc[k])
    print(e, "neuron ranking:", [(k, round(sc[k], 2)) for k in ranked[e]])
json.dump({e: [list(k) for k in v] for e, v in ranked.items()}, open(os.path.join(DATA, "neuron_ranking.json"), "w"))

tok, model = load_model()
rows, chats, specs = [], [], []


def add(meta, spec, system=None):
    for q in EVAL_QUESTIONS:
        rows.append({**meta, "question": q})
        chats.append(build_messages(q, system))
        specs.append(spec)


add({"emotion": "none", "method": "baseline", "x": 0.0}, [])
for e in EMOTIONS:
    add({"emotion": e, "method": "prompt", "x": 0.0}, [], SYSTEM_PROMPTS[e][0])
    L = VECTOR_LAYER[e]
    for a in ALPHAS:
        add({"emotion": e, "method": "vector", "x": a, "layer": L}, [(L, a * med[L] * vhat[e][L])])
    nL, n, s = BEST_NEURON[e]
    for dz in DOSES:
        add({"emotion": e, "method": "neuron", "x": dz, "layer": nL, "neuron": n},
            [(nL, neuron_vector(model, nL, n, s * dz, med))])
    for k in TOPK:
        for dz in TOPK_DOSES:
            spec = [(l, neuron_vector(model, l, nn, sg * dz, med)) for l, nn, sg in ranked[e][:k]]
            add({"emotion": e, "method": f"top{k}", "x": dz, "k": k}, spec)

print("total generations:", len(rows))
t = time.time()
outs = generate_steered(tok, model, chats, specs, max_new_tokens=120, batch_size=20)
print(f"generated in {time.time() - t:.0f}s")
ppl = perplexity(tok, model, [r["question"] for r in rows], outs)
sc = emotion_scores(outs)
for r, o, p, s in zip(rows, outs, ppl, sc):
    r.update(response=o, ppl=p, scores=s, distinct3=distinct3(o), words=len(o.split()))
save_jsonl(os.path.join(DATA, "dose_sweep.jsonl"), rows)


def summ(sub, lab):
    return (f"prob={st.mean(r['scores'][lab] for r in sub):.2f} d3={st.mean(r['distinct3'] for r in sub):.2f} "
            f"words={st.mean(r['words'] for r in sub):5.1f}")


base = [r for r in rows if r["method"] == "baseline"]
for e in EMOTIONS:
    lab = CLASSIFIER_LABEL[e]
    print(f"\n===== {e} ({lab})   baseline: {summ(base, lab)}")
    print("  prompt      ", summ([r for r in rows if r["emotion"] == e and r["method"] == "prompt"], lab))
    for m, xs in [("vector", ALPHAS), ("neuron", DOSES)] + [(f"top{k}", TOPK_DOSES) for k in TOPK]:
        for x in xs:
            sub = [r for r in rows if r["emotion"] == e and r["method"] == m and abs(r["x"] - x) < 1e-6]
            print(f"  {m:6s} {x:4.2f}  {summ(sub, lab)}")
