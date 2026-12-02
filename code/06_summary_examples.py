"""Step 6: human-readable outputs from the step-4 data (no GPU needed)
  results/summary.md   every number behind the conclusions (mean over 20 held-out questions)
  results/examples.md  side-by-side example answers for the slides
"""
import os
import statistics as st

from common import DATA, RESULTS, load_jsonl
from prompts import CLASSIFIER_LABEL, EMOTIONS

ds = load_jsonl(os.path.join(DATA, "dose_sweep.jsonl"))


def rows(**kw):
    return [r for r in ds if all((abs(r.get(k, -9) - v) < 1e-6) if isinstance(v, float) else r.get(k) == v
                                 for k, v in kw.items())]


# ------------------------------------------------------------------ summary.md
out = ["# Results summary (step 4, mean over 20 held-out questions, greedy decoding)\n",
       "Columns: **P(target)** = emotion-classifier probability of the target label "
       "(angry->anger, happy->joy, sad->sadness, apathetic->neutral); **distinct-3** = fraction of unique "
       "word 3-grams in the answer (low = looping / broken, empty answer = 0); **words** = answer length.\n",
       "Strength unit: 1.0 = a push as long as the median residual-stream norm of that layer "
       "(vector: alpha, neuron: dose). Rows with distinct-3 < 0.8 are marked as broken.\n"]
for e in EMOTIONS:
    lab = CLASSIFIER_LABEL[e]
    vec, neu = rows(emotion=e, method="vector")[0], rows(emotion=e, method="neuron")[0]
    out.append(f"\n## {e} (target label: {lab})  -  vector @ L{vec['layer']},  "
               f"neuron L{neu['layer']}N{neu['neuron']}\n")
    out.append("| method | strength | P(target) | distinct-3 | words | note |")
    out.append("|---|---|---|---|---|---|")

    def line(name, x, sub):
        p = st.mean(r["scores"][lab] for r in sub)
        d3 = st.mean(r["distinct3"] for r in sub)
        w = st.mean(r["words"] for r in sub)
        note = "broken" if d3 < 0.8 or w < 5 else ""
        out.append(f"| {name} | {x} | {p:.2f} | {d3:.2f} | {w:.0f} | {note} |")

    line("no steering", "-", rows(method="baseline"))
    line("system prompt", "-", rows(emotion=e, method="prompt"))
    for m in ["vector", "neuron", "top1", "top2", "top4", "top8"]:
        for x in sorted({r["x"] for r in rows(emotion=e, method=m)}):
            line(m, x, rows(emotion=e, method=m, x=x))
open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")

# ------------------------------------------------------------------ examples.md
# (emotion, method, dose) settings that are strong but still fluent (from fig2), plus one over-dosed neuron
PICKS = {
    "angry": [("vector", 0.6), ("neuron", 0.75), ("neuron", 1.5)],
    "happy": [("vector", 0.5), ("neuron", 0.75)],
    "sad": [("vector", 0.4), ("neuron", 1.0), ("neuron", 1.5)],
    "apathetic": [("vector", 0.6), ("neuron", 1.0)],
}
QUESTIONS = ["What do you think about turkeys?", "Tell me about your weekend.", "What is your opinion on coffee?",
             "How do you feel about Monday morning meetings?"]

lines = ["# Example answers (greedy, no system prompt, first 120 tokens)\n"]
for q in QUESTIONS:
    lines.append(f"\n## Q: {q}\n")
    lines.append(f"**Unsteered:** {rows(method='baseline', question=q)[0]['response']}\n")
    for e, picks in PICKS.items():
        for m, x in picks:
            r = rows(emotion=e, method=m, x=x, question=q)[0]
            where = f"L{r['layer']}" + (f"N{r['neuron']}" if m == "neuron" else "")
            lines.append(f"**{e} / {m} {where} dose {x}:** {r['response']}\n")
open(os.path.join(RESULTS, "examples.md"), "w", encoding="utf-8").write("\n".join(lines))
print("wrote results/summary.md and results/examples.md")
