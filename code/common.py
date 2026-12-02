"""Shared helpers: load Qwen3.5-4B, batched chat generation, steering hooks, activation capture.

Steering units (same for both methods, so they are comparable):
  * vector  : resid_out[L] += alpha * med[L] * v_hat            (v_hat = unit emotion direction)
  * neuron  : act[L][n]    += dose  * med[L] / ||W_down[:, n]|| (neuronary.org convention)
              which equals resid_out[L] += dose * med[L] * w_hat_n
med[L] = median L2 norm of the residual stream leaving layer L (measured on our own text).
"""
import json
import os
from contextlib import contextmanager

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL = "Qwen/Qwen3.5-4B"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(RESULTS, "data")          # generated texts + scores (tracked in git)
CACHE = os.path.join(RESULTS, "cache")        # big intermediate tensors (git-ignored, re-made by step 1/2)
STEERING = os.path.join(RESULTS, "steering")  # final recipes + emotion vectors used by play.py (tracked)
FIGURES = os.path.join(RESULTS, "figures")
for _d in (RESULTS, DATA, CACHE, STEERING, FIGURES):
    os.makedirs(_d, exist_ok=True)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model


def get_layers(model):
    return model.model.language_model.layers


# --------------------------------------------------------------------------- chat / generation

def build_messages(question, system=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": question})
    return msgs


def encode_chats(tok, chats, add_generation_prompt=True):
    return tok.apply_chat_template(
        chats, add_generation_prompt=add_generation_prompt, enable_thinking=False,
        return_tensors="pt", return_dict=True, padding=True)


@torch.no_grad()
def generate(tok, model, chats, max_new_tokens=150, batch_size=16, **gen_kwargs):
    """Greedy generation for a list of chats (list of message lists). Returns list of strings."""
    outs = []
    for i in range(0, len(chats), batch_size):
        enc = encode_chats(tok, chats[i:i + batch_size]).to(model.device)
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
    return [o.strip() for o in outs]


# --------------------------------------------------------------------------- steering hooks

@contextmanager
def steer(model, vectors=(), neurons=()):
    """vectors: list of (layer, tensor[hidden]) added to that layer's output (already scaled).
    neurons: list of (layer, neuron_idx, push) added to the down_proj input coordinate.
    Applied at every token position (prompt + generated), like neuronary / Apple paper."""
    layers = get_layers(model)
    handles = []
    for L, vec in vectors:
        vec = vec.to(model.device, torch.bfloat16)

        def fhook(mod, inp, out, vec=vec):
            return out + vec
        handles.append(layers[L].register_forward_hook(fhook))
    by_layer = {}
    for L, n, push in neurons:
        by_layer.setdefault(L, []).append((n, push))
    for L, lst in by_layer.items():
        idx = torch.tensor([n for n, _ in lst], device=model.device)
        val = torch.tensor([p for _, p in lst], device=model.device, dtype=torch.bfloat16)

        def phook(mod, inp, idx=idx, val=val):
            h = inp[0].clone()
            h[..., idx] += val
            return (h,)
        handles.append(layers[L].mlp.down_proj.register_forward_pre_hook(phook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def generate_steered(tok, model, chats, specs, max_new_tokens=120, batch_size=40):
    """Batched generation where every row can have its OWN steering.
    specs[i] = list of (layer, vector[hidden]) added to that layer's output for row i
    (empty list = no steering). Neuron steering is passed in its exact vector form:
    act[n] += p  <=>  layer_out += p * W_down[:, n]   (see neuron_vector)."""
    layers = get_layers(model)
    d = model.config.text_config.hidden_size
    outs = []
    for i in range(0, len(chats), batch_size):
        cb, sb = chats[i:i + batch_size], specs[i:i + batch_size]
        per_layer = {}
        for j, spec in enumerate(sb):
            for L, vec in spec:
                if L not in per_layer:
                    per_layer[L] = torch.zeros(len(cb), d, device=model.device)
                per_layer[L][j] += vec.to(model.device).float()
        handles = []
        for L, mat in per_layer.items():
            mat = mat.to(torch.bfloat16)[:, None, :]

            def fhook(mod, inp, out, mat=mat):
                return out + mat
            handles.append(layers[L].register_forward_hook(fhook))
        try:
            enc = encode_chats(tok, cb).to(model.device)
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            for h in handles:
                h.remove()
    return [o.strip() for o in outs]


def neuron_vector(model, L, n, dose, med):
    """Exact residual-space equivalent of the neuronary dose on neuron (L, n)."""
    w = get_layers(model)[L].mlp.down_proj.weight[:, n].float()
    return dose * med[L] * w / w.norm()


def neuron_push(model, L, n, dose, med):
    w = get_layers(model)[L].mlp.down_proj.weight[:, n].float().norm().item()
    return dose * med[L] / w


def vector_add(v_hat, alpha, med_L):
    return alpha * med_L * v_hat


# --------------------------------------------------------------------------- activation capture

def encode_prompt_plus_response(tok, chats, responses):
    """Exact token sequences = chat prompt ids (as used for generation) + response ids.
    Left padded. Returns (enc dict, response_mask[B, T])."""
    seqs, rlens = [], []
    for c, r in zip(chats, responses):
        p = tok.apply_chat_template(c, add_generation_prompt=True, enable_thinking=False,
                                    tokenize=True, return_dict=True)["input_ids"]
        rid = tok(r, add_special_tokens=False)["input_ids"]
        seqs.append(list(p) + list(rid))
        rlens.append(len(rid))
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), tok.pad_token_id)
    att = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T)
    for j, s in enumerate(seqs):
        ids[j, T - len(s):] = torch.tensor(s)
        att[j, T - len(s):] = 1
        mask[j, T - rlens[j]:] = 1
    return {"input_ids": ids, "attention_mask": att}, mask

@torch.no_grad()
def capture_means(tok, model, chats, responses, batch_size=8):
    """Run full chats (prompt + given response) and return, per sample, the mean over
    RESPONSE tokens of (a) residual leaving every layer [N, L, d] and (b) MLP neuron
    activations (down_proj input) of every layer [N, L, ffn]; plus all response-token
    residual norms per layer (for the median)."""
    layers = get_layers(model)
    nL = len(layers)
    resid_all, act_all, norms = [], [], [[] for _ in range(nL)]
    state = {}

    def make_rhook(L):
        def h(mod, inp, out):
            m = state["mask"]
            o = out.float()
            state["r"][:, L] = (o * m[..., None]).sum(1) / m.sum(1, keepdim=True)
            norms[L].append(o.norm(dim=-1)[m.bool()].cpu())
        return h

    def make_ahook(L):
        def h(mod, inp):
            m = state["mask"]
            a = inp[0].float()
            state["a"][:, L] = (a * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        return h

    hs = [layers[L].register_forward_hook(make_rhook(L)) for L in range(nL)]
    hs += [layers[L].mlp.down_proj.register_forward_pre_hook(make_ahook(L)) for L in range(nL)]
    try:
        for i in range(0, len(chats), batch_size):
            cb, rb = chats[i:i + batch_size], responses[i:i + batch_size]
            enc, mask = encode_prompt_plus_response(tok, cb, rb)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            state["mask"] = mask.to(model.device)
            d, f = model.config.text_config.hidden_size, model.config.text_config.intermediate_size
            state["r"] = torch.zeros(len(cb), nL, d, device=model.device)
            state["a"] = torch.zeros(len(cb), nL, f, device=model.device)
            model(**enc)
            resid_all.append(state["r"].cpu())
            act_all.append(state["a"].half().cpu())
    finally:
        for h in hs:
            h.remove()
    norms = [torch.cat(n) for n in norms]
    return torch.cat(resid_all), torch.cat(act_all), norms


# --------------------------------------------------------------------------- io

def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]
