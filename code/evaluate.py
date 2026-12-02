"""Scoring helpers.
  * emotion_scores : probabilities from j-hartmann/emotion-english-distilroberta-base
                     (labels: anger disgust fear joy neutral sadness surprise)
  * perplexity     : how 'natural' a response is under the UNSTEERED model (lower = more fluent)
  * distinct3      : fraction of unique 3-grams of tokens (low = repetitive loops)
"""
import math
import re

import torch
from transformers import pipeline

from common import build_messages, encode_prompt_plus_response

CLF_NAME = "j-hartmann/emotion-english-distilroberta-base"
_clf = None


def emotion_scores(texts, device=0):
    global _clf
    if _clf is None:
        _clf = pipeline("text-classification", model=CLF_NAME, top_k=None, device=device)
    res = _clf([t if t.strip() else "." for t in texts], truncation=True, max_length=512, batch_size=32)
    return [{d["label"]: d["score"] for d in r} for r in res]


@torch.no_grad()
def perplexity(tok, model, questions, responses, batch_size=16):
    """Per-response perplexity of the response tokens given the plain question (no system prompt,
    no steering)."""
    out = []
    for i in range(0, len(questions), batch_size):
        chats = [build_messages(q) for q in questions[i:i + batch_size]]
        enc, mask = encode_prompt_plus_response(tok, chats, responses[i:i + batch_size])
        enc = {k: v.to(model.device) for k, v in enc.items()}
        logits = model(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        m = mask[:, 1:].to(model.device)
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        per = (nll * m).sum(1) / m.sum(1).clamp(min=1)
        out += [math.exp(min(x, 20)) for x in per.tolist()]
    return out


def tokens(text):
    """Latin words/numbers are one token; every other non-ASCII visible character (CJK character,
    emoji, ...) is its own token; ASCII punctuation is ignored. (Splitting on spaces alone would
    treat a 100-character run of Chinese gibberish or emoji as ONE 'word' and call it perfectly
    non-repetitive.)"""
    return re.findall(r"[A-Za-z0-9'’]+|[^\x00-\x7f\s]", text)


def distinct3(text):
    """Unique 3-gram ratio over tokens(). Empty output counts as 0 (broken); <3 tokens counts as 1."""
    w = tokens(text)
    if not w:
        return 0.0
    grams = list(zip(w, w[1:], w[2:]))
    return len(set(grams)) / len(grams) if grams else 1.0
