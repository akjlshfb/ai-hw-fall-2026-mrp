"""Step 7: export the final, small steering artifacts that play.py (and anyone else) can use.

Outputs (both tracked in git):
  results/steering/emotion_vectors.pt  unit emotion directions v_hat [32 layers, 2560] per emotion (float16)
                                       + median residual norm per layer (the dose unit)
  results/steering/recipes.json        per emotion: vector layer, best neuron (+sign), recommended
                                       strength ranges measured in step 4, the system prompt, top neurons

"Recommended range" is read off the step-4 dose sweep (20 held-out questions):
  safe      = mean distinct-3 >= 0.8 and mean answer length >= 5 words (not looping / not empty)
  max_safe  = largest strength such that it and every smaller strength are safe
  best      = safe strength with the strongest effect (target prob; for apathetic-vector: shortest answers)
  default   = same, but only among comfortably fluent strengths (distinct-3 >= 0.9); play.py starts here
  low       = smallest safe strength that already gives >= 50% of the best effect
"""
import json
import os
import statistics as st

import torch

from common import CACHE, DATA, MODEL, STEERING, load_jsonl
from prompts import CLASSIFIER_LABEL, EMOTIONS, SYSTEM_PROMPTS
from settings import BEST_NEURON, OG_EVIL, VECTOR_LAYER

vecs = torch.load(os.path.join(CACHE, "vectors.pt"))
torch.save({"vhat": {e: vecs["vhat"][e].half() for e in EMOTIONS}, "med": vecs["med"], "model": MODEL},
           os.path.join(STEERING, "emotion_vectors.pt"))

ds = load_jsonl(os.path.join(DATA, "dose_sweep.jsonl"))
ranking = json.load(open(os.path.join(DATA, "neuron_ranking.json")))
base = [r for r in ds if r["method"] == "baseline"]


def stats(sub, lab):
    return {"p_target": round(st.mean(r["scores"][lab] for r in sub), 3),
            "distinct3": round(st.mean(r["distinct3"] for r in sub), 3),
            "words": round(st.mean(r["words"] for r in sub), 1)}


def sweet_spot(e, method):
    lab = CLASSIFIER_LABEL[e]
    xs = sorted({r["x"] for r in ds if r["emotion"] == e and r["method"] == method})
    table = {x: stats([r for r in ds if r["emotion"] == e and r["method"] == method and r["x"] == x], lab)
             for x in xs}
    b = stats(base, lab)
    use_len = e == "apathetic" and method == "vector"
    gain = {x: (b["words"] - t["words"]) if use_len else (t["p_target"] - b["p_target"]) for x, t in table.items()}
    safe = []
    for x in xs:
        if table[x]["distinct3"] >= 0.8 and table[x]["words"] >= 5:
            safe.append(x)
        else:
            break
    best = max(safe, key=lambda x: gain[x])
    default = max([x for x in safe if table[x]["distinct3"] >= 0.9], key=lambda x: gain[x])
    low = min(x for x in safe if gain[x] >= 0.5 * gain[best])
    above = [x for x in xs if x > safe[-1]]
    return {"recommended": [low, safe[-1]], "best": best, "default": default, "breaks_from": above[0] if above else None,
            "measured": {str(x): t for x, t in table.items()}}


recipes = {
    "model": MODEL,
    "dose_unit": "strength 1.0 = a push whose length equals the median residual-stream norm of that layer "
                 "(vector: resid[L] += a*med[L]*v_hat;  neuron: act[n] += d*med[L]/||W_down[:,n]||)",
    "median_resid_norm": [round(m, 4) for m in vecs["med"]],
    "baseline_no_steering": {e: stats(base, CLASSIFIER_LABEL[e]) for e in EMOTIONS},
    "emotions": {},
    "presets": {"og_evil": OG_EVIL},
}
for e in EMOTIONS:
    L, n, s = BEST_NEURON[e]
    recipes["emotions"][e] = {
        "classifier_label": CLASSIFIER_LABEL[e],
        "system_prompt": SYSTEM_PROMPTS[e][0],
        "system_prompt_result": stats([r for r in ds if r["emotion"] == e and r["method"] == "prompt"],
                                      CLASSIFIER_LABEL[e]),
        "vector": {"layer": VECTOR_LAYER[e], **sweet_spot(e, "vector")},
        "neuron": {"layer": L, "neuron": n, "sign": s,
                   "recipe": f"L{L}N{n}{'+' if s > 0 else '-'}{{dose}}", **sweet_spot(e, "neuron")},
        "top_neurons_ranked": [f"L{l}N{nn}{'+' if sg > 0 else '-'}" for l, nn, sg in ranking[e]],
    }
json.dump(recipes, open(os.path.join(STEERING, "recipes.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

for e, r in recipes["emotions"].items():
    print(f"{e:9s} vector L{r['vector']['layer']} range {r['vector']['recommended']} best {r['vector']['best']} default {r['vector']['default']} "
          f"breaks {r['vector']['breaks_from']} | neuron L{r['neuron']['layer']}N{r['neuron']['neuron']} "
          f"range {r['neuron']['recommended']} best {r['neuron']['best']} default {r['neuron']['default']} breaks {r['neuron']['breaks_from']}")
print("wrote", STEERING)
