# Steering the Emotions of Qwen3.5-4B

Mini Research Problem — MSCS2201 Artificial Intelligence, Fall 2026.

**Slides (PDF):** [slides/Steering_Emotions_Qwen3.5-4B.pdf](slides/Steering_Emotions_Qwen3.5-4B.pdf)

**tl;dr.** I try two inference-time ways to make Qwen3.5-4B angry, happy, sad or apathetic, using the same
dose unit for both:

1. **add a dense persona vector to the residual stream** of one layer: the mean activation difference between emotional and neutral answers, in the style of PERSONA;
2. **shift the activation of a single MLP neuron**, in the style of the "OG Evil Qwen" two-neuron recipe and Apple's single-neuron paper.

Findings:

- **One neuron (L17N6177) makes the model sad** (classifier P(sadness) 0.89, still fluent), beating both the dense vector (0.37) and an explicit "you are sad" system prompt (0.60).
- **Happy** is a tie between the two methods.
- **Angry** has no good single neuron: it is weak, or it breaks into loops.
- **Apathetic** is reached only by the vector, which makes answers terse.
- Steering 2–8 neurons together is almost always worse than steering 1.

## Results

Each number is the mean over 20 held-out questions with greedy decoding, taken at the strongest setting that still reads fluently. All numbers are in [results/summary.md](results/summary.md).

| emotion (classifier label) | no steering | system prompt | dense vector | single neuron |
|---|---|---|---|---|
| angry (anger) | 0.07 | 0.33 | **0.35** (L12, α 0.6) | 0.28 (L22N2825−, dose 0.75) |
| happy (joy) | 0.15 | **0.73** | 0.49 (L8, α 0.6) | 0.45 (L18N531−, dose 0.75) |
| sad (sadness) | 0.06 | 0.60 | 0.37 (L18, α 0.4) | **0.89** (L17N6177+, dose 1.0) |
| apathetic (answer length) | 85 words | 13 words | **16 words** (L8, α 0.6) | 90 words (L21N3308−) |

![dose response](results/figures/fig2_dose_response.png)

- [fig1](results/figures/fig1_layer_sweep.png): which layer works best for the vector.
- [fig2](results/figures/fig2_dose_response.png): strength vs emotion, fluency and length, for both methods.
- [fig3](results/figures/fig3_topk.png): steering 1, 2, 4 or 8 neurons.
- [examples.md](results/examples.md): side-by-side answers.

## How it works

An MLP block computes `h = SiLU(W_gate x) * (W_up x)` (9216 numbers; each one is a **neuron**), then
`out = W_down h = Σ_n h[n] · W_down[:, n]`.
So adding `p` to neuron `n` is exactly the same as adding the fixed direction `p · W_down[:, n]` to the
residual stream (checked in [code/checks/check_equivalence.py](code/checks/check_equivalence.py)).
Both methods therefore "add a direction to the residual stream at every token". They differ only in where
the direction comes from: a learned-from-data dense vector, or one of the model's own 9216 `W_down` columns.

**Common dose unit.** Strength 1.0 means a push as long as the median residual-stream norm of that layer:

- vector: `resid[L] += α · med_L · v̂_L`
- neuron: `h[n] += dose · med_L / ‖W_down[:, n]‖`, the same convention as neuronary.org.

**Pipeline**

| step | script | what it does |
|---|---|---|
| 1 | `01_extract.py` | 30 questions × {neutral, angry, happy, sad, apathetic} system prompts × 2 phrasings = 300 answers; records, for every layer, the residual stream and all MLP neuron activations, averaged over the answer tokens |
| 2 | `02_vectors_layer_sweep.py` | emotion vector per layer = mean(emotion) − mean(neutral); tries layers 4–26 on held-out questions (fig1) |
| 3 | `03_find_neurons.py` | scores all 175k neurons in L6–24: `z(activation difference) × cos(W_down[:, n], v̂_L)` (fires differently *and* writes the emotion direction); top 8 per emotion are actually steered and reranked |
| 4 | `04_dose_sweep.py` | main experiment: vector α ladder vs best-neuron dose ladder vs top-k neurons vs system prompt, 20 held-out questions, 2100 generations |
| 5–6 | `05_plots.py`, `06_summary_examples.py` | figures, `summary.md`, `examples.md` |
| 7 | `07_export_steering.py` | small final artifacts: `results/steering/recipes.json` + `emotion_vectors.pt` |

**Evaluation**

- Emotion: the classifier [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base).
- Breakage: distinct-3, the fraction of unique token 3-grams ([Li et al. 2016](https://arxiv.org/abs/1510.03055)). Tokens are English words, plus each CJK character or emoji counted on its own, because over-steered models sometimes switch to looping Chinese or emoji. Perplexity was dropped because looping text gets *low* perplexity.
- Apathy: answer length. The classifier has no "apathetic" label.

## Play with it

You need a CUDA GPU with about 10 GB of memory.

```bash
cd code
python play.py                       # menus: pick emotion, method (vector / neuron / prompt / recipe / none), strength
python play.py --emotion sad --method neuron -q "Tell me about your weekend." --compare
python play.py --method recipe --recipe "L13N7956-0.7 L14N8949+0.7" -q "Tell me about your weekend."   # OG Evil
```

In a chat, `/strength 0.8` changes the dose, `/compare` also shows the unsteered answer, `/config` switches the method, and `/help` lists the rest.
The suggested strength ranges come from the experiment and are stored in `results/steering/recipes.json`.

## Reproduce

Tested with Python 3.12, torch 2.15 (CUDA), transformers 5.24 and an RTX 4070 12 GB. The model is the official [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) in bf16.

```bash
pip install -r requirements.txt
cd code
python 01_extract.py && python 02_vectors_layer_sweep.py && python 03_find_neurons.py \
  && python 04_dose_sweep.py && python 05_plots.py && python 06_summary_examples.py && python 07_export_steering.py
```

On that GPU the steps took about 5, 26, 5 and 13 minutes for 1–4.
`results/cache/` (263 MB of activations) is not in git; step 1 recreates it.
On Windows, set `PYTHONIOENCODING=utf-8`, because the models write emoji.

## Layout

```
code/      pipeline 01-07, play.py, common.py (model, hooks), prompts.py, evaluate.py, settings.py (chosen layers/neurons)
code/checks/        sanity check: neuron hook == W_down-column vector; reproduces OG Evil
results/data/       every generated answer with its scores (jsonl) + neuron candidates/ranking
results/steering/   final recipes + unit emotion vectors (used by play.py)
results/figures/    fig1-3;  results/summary.md, results/examples.md
slides/             the presentation (PDF, and .pptx with speaker notes) and the scripts that build it
```

## References

- "OG Evil Qwen" two-neuron recipe: [tweet](https://x.com/_lyraaaa_/status/2113833330429083662), [neuronary.org recipe](https://neuronary.org/r/x8azwjhk), [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer), [neuron-lens.com](https://neuron-lens.com/)
- PERSONA: Dynamic and Compositional Inference-Time Personality Control via Activation Vector Algebra, [arXiv:2602.15669](https://arxiv.org/abs/2602.15669)
- A Single Neuron Is Sufficient to Bypass Safety Alignment in Large Language Models (Apple), [arXiv:2605.08513](https://arxiv.org/abs/2605.08513)

**Limitations.**

- Only one model (4B).
- Emotion is judged by one classifier, which can be fooled: looping profanity scores 0.89 "anger". There is no human or LLM judge.
- Only 20 evaluation questions, all with greedy decoding.
- The neuron search is heuristic, not exhaustive.

## AI disclaimer

This project was done together with Claude (Anthropic), used through Claude Code. Claude helped write the
code, run the experiments and draft this README and the slides. I chose the research question, discussed
and checked every step and result, and wrote the final conclusions.
