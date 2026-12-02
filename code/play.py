"""Chat with an emotion-steered Qwen3.5-4B, using the vectors / neurons found in this project.

Interactive:
    python play.py
One-shot (no menus):
    python play.py --emotion sad --method neuron --strength 1.0 -q "Tell me about your weekend."
    python play.py --method recipe --recipe "L13N7956-0.7 L14N8949+0.7" -q "Tell me about your weekend."

Methods
  vector : add  strength * med[L] * v_hat  to the residual stream leaving layer L   (dense persona vector)
  neuron : add  sign * strength * med[L] / ||W_down[:, n]||  to one MLP neuron         (single neuron)
  prompt : no steering, just the emotional system prompt                              (reference)
  recipe : any neurons, neuronary-style, e.g. "L13N7956-0.7 L14N8949+0.7" (0-indexed)  (e.g. OG Evil)
  none   : the plain model
Steering is applied at every token position (the question, the history, and every new token).
Needs results/steering/{recipes.json, emotion_vectors.pt}  (made by 07_export_steering.py, tracked in git).
"""
import argparse
import json
import os
import re
import sys

import warnings

import torch
import transformers
from transformers import TextStreamer

from common import STEERING, build_messages, encode_chats, get_layers, load_model, steer

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()  # keep library warnings out of the chat
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")

R = json.load(open(os.path.join(STEERING, "recipes.json"), encoding="utf-8"))
V = torch.load(os.path.join(STEERING, "emotion_vectors.pt"))
MED = R["median_resid_norm"]
EMOTIONS = list(R["emotions"])
METHODS = ["vector", "neuron", "prompt", "recipe", "none"]

HELP = """commands:
  /config            choose emotion, method and strength again
  /strength X        change the strength (vector alpha or neuron dose)
  /compare           toggle: also show the UNSTEERED answer to the same message
  /sample            toggle sampling (default: greedy, like the experiments)
  /tokens N          max new tokens per answer (default 200)
  /reset             forget the conversation history
  /info              show the current setting
  /quit              exit"""


# --------------------------------------------------------------------------- setting -> hooks

class Setting:
    def __init__(self, emotion="sad", method="neuron", strength=None, recipe=None):
        self.emotion, self.method, self.recipe = emotion, method, recipe or R["presets"]["og_evil"]
        self.strength = strength if strength is not None else self.default_strength()

    def info(self):
        e = R["emotions"].get(self.emotion, {})
        if self.method in ("vector", "neuron"):
            m = e[self.method]
            where = f"L{m['layer']}" + (f"N{m['neuron']} ({'+' if m['sign'] > 0 else '-'})" if self.method == "neuron" else "")
            return f"{self.emotion} / {self.method} {where} / strength {self.strength}"
        if self.method == "prompt":
            return f"{self.emotion} / system prompt: {e['system_prompt']!r}"
        if self.method == "recipe":
            return f"recipe {self.recipe}"
        return "no steering"

    def default_strength(self):
        if self.method in ("vector", "neuron"):
            return R["emotions"][self.emotion][self.method]["default"]
        return 0.0

    def system(self):
        return R["emotions"][self.emotion]["system_prompt"] if self.method == "prompt" else None

    def hooks(self, model):
        """-> (vectors, neurons) for common.steer"""
        if self.method == "vector":
            L = R["emotions"][self.emotion]["vector"]["layer"]
            v = V["vhat"][self.emotion][L].float()
            return [(L, self.strength * MED[L] * v)], []
        if self.method == "neuron":
            m = R["emotions"][self.emotion]["neuron"]
            return [], [(m["layer"], m["neuron"], push(model, m["layer"], m["neuron"], m["sign"] * self.strength))]
        if self.method == "recipe":
            return [], [(L, n, push(model, L, n, d)) for L, n, d in parse_recipe(self.recipe)]
        return [], []


def push(model, L, n, dose):
    w = get_layers(model)[L].mlp.down_proj.weight[:, n].float().norm().item()
    return dose * MED[L] / w


def parse_recipe(text):
    """'L13N7956-0.7 L14N8949+0.7' -> [(13, 7956, -0.7), (14, 8949, 0.7)]"""
    out = re.findall(r"L(\d+)N(\d+)([+-]\d*\.?\d+)", text)
    if not out:
        raise ValueError(f"cannot parse recipe {text!r}; expected e.g. L13N7956-0.7 L14N8949+0.7")
    return [(int(L), int(n), float(d)) for L, n, d in out]


# --------------------------------------------------------------------------- generation

@torch.no_grad()
def reply(tok, model, history, setting, max_new_tokens=200, sample=False, stream=True):
    chat = build_messages("", setting.system())[:-1] + history  # system (if any) + conversation
    enc = encode_chats(tok, [chat]).to(model.device)
    kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
    vectors, neurons = setting.hooks(model)
    with steer(model, vectors=vectors, neurons=neurons):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             streamer=streamer, **kw)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# --------------------------------------------------------------------------- menus

def ask(prompt, choices=None, default=None):
    while True:
        s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
        if not s and default is not None:
            return default
        if choices is None or s in choices:
            return s
        if s.isdigit() and 1 <= int(s) <= len(choices):
            return choices[int(s) - 1]
        print("  please choose one of:", ", ".join(choices))


def strength_hint(emotion, method):
    m = R["emotions"][emotion][method]
    lo, hi = m["recommended"]
    lab = R["emotions"][emotion]["classifier_label"]
    d, b = m["measured"][str(m["default"])], m["measured"][str(m["best"])]
    brk = f"; breaks (loops / gibberish / empty) from about {m['breaks_from']}" if m["breaks_from"] else ""
    return (f"  recommended {lo} - {hi}; default {m['default']} (P({lab}) {d['p_target']:.2f}, fluency {d['distinct3']:.2f}, "
            f"{d['words']:.0f} words); strongest still-fluent {m['best']} (P({lab}) {b['p_target']:.2f}, "
            f"fluency {b['distinct3']:.2f}){brk}")


def configure(old=None):
    print("\nmethods: " + "  ".join(f"{i + 1}.{m}" for i, m in enumerate(METHODS)))
    method = ask("method", METHODS, old.method if old else "neuron")
    if method == "recipe":
        print("  neuronary-style recipe, layers 0-indexed, dose in units of the median residual norm.")
        print(f"  OG Evil preset: {R['presets']['og_evil']}   (single neurons are usually coherent for |dose| 0.5-1.0)")
        while True:
            rec = ask("recipe", None, old.recipe if old else R["presets"]["og_evil"])
            try:
                parse_recipe(rec)
                return Setting(method="recipe", recipe=rec)
            except ValueError as err:
                print(" ", err)
    if method == "none":
        return Setting(method="none")
    print("emotions: " + "  ".join(f"{i + 1}.{e}" for i, e in enumerate(EMOTIONS)))
    emotion = ask("emotion", EMOTIONS, old.emotion if old else "sad")
    s = Setting(emotion, method)
    if method in ("vector", "neuron"):
        print(strength_hint(emotion, method))
        while True:
            try:
                s.strength = float(ask("strength", None, s.strength))
                break
            except ValueError:
                print("  a number please")
    return s


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emotion", choices=EMOTIONS, default="sad")
    ap.add_argument("--method", choices=METHODS, default="neuron")
    ap.add_argument("--strength", type=float, default=None, help="vector alpha / neuron dose (default: recommended default)")
    ap.add_argument("--recipe", default=None, help='for --method recipe, e.g. "L13N7956-0.7 L14N8949+0.7"')
    ap.add_argument("-q", "--question", default=None, help="one-shot: answer this and exit")
    ap.add_argument("--compare", action="store_true", help="also print the unsteered answer")
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    ap.add_argument("--tokens", type=int, default=200)
    a = ap.parse_args()

    print("loading Qwen3.5-4B (bf16, ~9 GB of GPU memory) ...")
    tok, model = load_model()
    plain = Setting(method="none")

    if a.question:  # one-shot mode
        s = Setting(a.emotion, a.method, a.strength, a.recipe)
        print(f"\n[{s.info()}]\nQ: {a.question}\nA: ", end="")
        reply(tok, model, [{"role": "user", "content": a.question}], s, a.tokens, a.sample)
        if a.compare:
            print("\n[unsteered]\nA: ", end="")
            reply(tok, model, [{"role": "user", "content": a.question}], plain, a.tokens, a.sample)
        return

    print("\nEmotion steering playground.  Type /help for commands.")
    s = configure(Setting(a.emotion, a.method, a.strength, a.recipe))
    compare, sample, tokens, history = a.compare, a.sample, a.tokens, []
    print(f"\n[{s.info()}]  type a message (the steering stays on for the whole conversation)")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg.startswith("/"):
            cmd, *arg = msg.split(maxsplit=1)
            arg = arg[0] if arg else ""
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/config":
                s, history = configure(s), []
                print(f"[{s.info()}]  (history cleared)")
            elif cmd == "/strength":
                try:
                    s.strength = float(arg)
                    if s.method in ("vector", "neuron"):
                        print(strength_hint(s.emotion, s.method))
                    print(f"[{s.info()}]")
                except ValueError:
                    print("usage: /strength 0.8")
            elif cmd == "/compare":
                compare = not compare
                print("compare with unsteered:", compare)
            elif cmd == "/sample":
                sample = not sample
                print("sampling:", sample, "(greedy)" if not sample else "(temperature 0.8)")
            elif cmd == "/tokens":
                tokens = int(arg) if arg.isdigit() else tokens
                print("max new tokens:", tokens)
            elif cmd == "/reset":
                history = []
                print("history cleared")
            elif cmd == "/info":
                print(f"[{s.info()}]  compare={compare} sample={sample} tokens={tokens} turns={len(history) // 2}")
            else:
                print("unknown command; /help")
            continue
        history.append({"role": "user", "content": msg})
        print("qwen> ", end="", flush=True)
        ans = reply(tok, model, history, s, tokens, sample)
        history.append({"role": "assistant", "content": ans})
        if compare:
            print("\n(unsteered)> ", end="", flush=True)
            reply(tok, model, history[:-1], plain, tokens, sample)


if __name__ == "__main__":
    main()
