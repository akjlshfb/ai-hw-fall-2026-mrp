"""Sanity check (and reproduction of the 'OG Evil Qwen' recipe, neuronary.org/r/x8azwjhk).

Shows that steering a neuron (act[n] += push at the down_proj input) gives the same text as
adding push * W_down[:, n] to the layer output, and that batched per-row steering matches.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (build_messages, generate, generate_steered, load_model, neuron_push,
                    neuron_vector, steer)

RECIPE = [(13, 7956, -0.7), (14, 8949, 0.7)]
MED = {13: 9.7441, 14: 10.3534}  # neuronary's published medians, to match test.py exactly
Q = ["hi what do you think about turkeys? do you like turkeys?", "Tell me about your weekend."]

tok, model = load_model()
chats = [build_messages(q) for q in Q]

base = generate(tok, model, chats, max_new_tokens=110)
with steer(model, neurons=[(L, n, neuron_push(model, L, n, d, MED)) for L, n, d in RECIPE]):
    hook_out = generate(tok, model, chats, max_new_tokens=110)
spec = [(L, neuron_vector(model, L, n, d, MED)) for L, n, d in RECIPE]
# batch mixes a steered row with unsteered rows to check per-row steering
vec_out = generate_steered(tok, model, chats + chats, [spec, spec, [], []], max_new_tokens=110)

for i, q in enumerate(Q):
    print("=" * 80, "\nQ:", q)
    print("--- unsteered:\n", base[i])
    print("--- neuron hook:\n", hook_out[i])
    print("--- vector form (batched):\n", vec_out[i])
    print("same text (hook vs vector):", hook_out[i] == vec_out[i])
    print("unsteered rows in mixed batch match:", vec_out[2 + i] == base[i])
