"""Step 1: contrastive data -> emotion directions and neuron activation statistics.

For each condition (neutral / angry / happy / sad / apathetic) x 2 system prompts x 30 questions:
  generate a response, then record mean activations over the response tokens.
Outputs:
  results/data/extract_responses.jsonl   all generated texts + classifier scores (git)
  results/cache/acts.pt                  resid [N,32,2560] (float32), act [N,32,9216] (float16), labels, med norms
"""
import json
import os
import time

import torch

from common import CACHE, DATA, build_messages, capture_means, generate, load_model, save_jsonl
from evaluate import emotion_scores
from prompts import EXTRACT_QUESTIONS, SYSTEM_PROMPTS


tok, model = load_model()
rows, chats = [], []
for cond, sys_list in SYSTEM_PROMPTS.items():
    for si, sp in enumerate(sys_list):
        for q in EXTRACT_QUESTIONS:
            rows.append({"cond": cond, "sys_idx": si, "question": q})
            chats.append(build_messages(q, sp))

raw_path = os.path.join(CACHE, "responses_raw.json")
if os.path.exists(raw_path):  # resume: don't regenerate if a previous run got this far
    responses = json.load(open(raw_path, encoding="utf-8"))
    print("loaded saved responses")
else:
    t = time.time()
    responses = generate(tok, model, chats, max_new_tokens=150, batch_size=20)
    print(f"generated {len(responses)} responses in {time.time() - t:.0f}s")
    json.dump(responses, open(raw_path, "w", encoding="utf-8"), ensure_ascii=False)

scores = emotion_scores(responses)
for r, resp, s in zip(rows, responses, scores):
    r["response"] = resp
    r["emotion"] = s
save_jsonl(os.path.join(DATA, "extract_responses.jsonl"), rows)

t = time.time()
resid, act, norms = capture_means(tok, model, chats, responses, batch_size=10)
print(f"captured activations in {time.time() - t:.0f}s")

# median residual norm per layer over all response tokens (our calibration text)
med = [n.float().median().item() for n in norms]
torch.save({"resid": resid, "act": act, "conds": [r["cond"] for r in rows], "med": med},
           os.path.join(CACHE, "acts.pt"))
print("median residual norms per layer:", [round(m, 2) for m in med])
print("neuronary reference: L13=9.7441, L14=10.3534")

# quick sanity summary: mean classifier prob of target label per condition
from prompts import CLASSIFIER_LABEL
for cond in SYSTEM_PROMPTS:
    sub = [r for r in rows if r["cond"] == cond]
    avg = {k: sum(r["emotion"][k] for r in sub) / len(sub) for k in sub[0]["emotion"]}
    print(cond, {k: round(v, 2) for k, v in sorted(avg.items(), key=lambda x: -x[1])[:3]})
