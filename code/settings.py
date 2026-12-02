"""Choices made from the earlier steps (kept in one place so later steps and play.py agree).

VECTOR_LAYER : best layer per emotion from step 2 (layer sweep, alpha = 0.5)
BEST_NEURON  : (layer, neuron, sign) per emotion from step 3 (rerank on held-out questions).
               sign = which way to push so the residual moves TOWARD the emotion.
               angry: L19N9100 scored 0.31 vs 0.30 at dose 0.7, but L22N2825 kept rising with dose
               (0.50 at 1.5) so it was chosen as the single-neuron representative.
OG_EVIL      : the two-neuron recipe from the "OG Evil Qwen" tweet / neuronary.org (0-indexed layers).
"""
VECTOR_LAYER = {"angry": 12, "happy": 8, "sad": 18, "apathetic": 8}
BEST_NEURON = {"angry": (22, 2825, -1), "happy": (18, 531, -1), "sad": (17, 6177, +1), "apathetic": (21, 3308, -1)}
OG_EVIL = "L13N7956-0.7 L14N8949+0.7"
