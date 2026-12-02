"""Build the presentation -> slides/Steering_Emotions_Qwen3.5-4B.pptx

Every element is a native PowerPoint shape, text box, table or picture, so the deck can be edited by hand.
The talk script is stored as speaker notes on each slide.

    pip install python-pptx
    python slides/make_figures.py      # slide-sized figures -> slides/img/
    python slides/build_deck.py
"""
import os

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from notes import NOTES

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "img")
OUT = os.path.join(HERE, "Steering_Emotions_Qwen3.5-4B.pptx")

REPO = "https://github.com/akjlshfb/ai-hw-fall-2026-mrp"
LINKS = {
    "tweet": "https://x.com/_lyraaaa_/status/2113833330429083662",
    "neuronary": "https://neuronary.org/r/x8azwjhk",
    "persona": "https://arxiv.org/abs/2602.15669",
    "apple": "https://arxiv.org/abs/2605.08513",
    "model": "https://huggingface.co/Qwen/Qwen3.5-4B",
    "classifier": "https://huggingface.co/j-hartmann/emotion-english-distilroberta-base",
    "distinct": "https://arxiv.org/abs/1510.03055",
}

# ---------------------------------------------------------------- style
HEAD, BODY, MATH = "Cambria", "Calibri", "Cambria Math"
DARK = "1B1F2A"        # title / closing background
TEXT = "1F2430"        # body ink
MUTED = "6B6F78"       # captions
LINE = "C9CCD3"        # outlines
GRAYBG = "F2F3F5"      # neutral card
BLUE, BLUE_BG, BLUE_LT = "2A78D6", "EAF2FC", "8DBBF2"      # persona vector
ORANGE, ORANGE_BG, ORANGE_LT = "D9541E", "FDEEE7", "F5A077"  # single neuron (darker than plot orange for text contrast)
ORANGE_PLOT = "EB6834"
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def I(x):
    return Inches(x)


prs = Presentation()
prs.slide_width, prs.slide_height = I(W), I(H)
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- helpers
def _bullet(p, color=None):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(I(0.24))))
    pPr.set("indent", str(-Emu(I(0.24))))
    if color:
        clr = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def _link_uses_text_color(run):
    hl = run._r.find(qn("a:rPr")).find(qn("a:hlinkClick"))
    ext = etree.SubElement(etree.SubElement(hl, qn("a:extLst")), qn("a:ext"))
    ext.set("uri", "{A12FA001-AC4F-418D-AE19-62706E023703}")
    ns = "http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor"
    etree.SubElement(ext, f"{{{ns}}}hlinkClr", nsmap={"ahyp": ns}).set("val", "tx")


def fill_tf(tf, paras, size=16, color=TEXT, font=BODY, bold=False, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, after=6, line=None, margin=0.0, bullet_color=None):
    """paras: list of str | list-of-runs | dict(runs=..., bullet=, size=, align=, after=, color=, font=, bold=)
    a run is str or (text, {bold, italic, color, size, font, link})"""
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", I(margin))
    first = True
    for para in paras:
        if isinstance(para, dict):
            spec = para
        elif isinstance(para, list):
            spec = {"runs": para}
        else:
            spec = {"runs": [para]}
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = spec.get("align", align)
        p.space_after = Pt(spec.get("after", after))
        if spec.get("before"):
            p.space_before = Pt(spec["before"])
        if line or spec.get("line"):
            p.line_spacing = spec.get("line", line)
        if spec.get("bullet"):
            _bullet(p, spec.get("bullet_color", bullet_color))
        for run in spec["runs"]:
            txt, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = o.get("font", spec.get("font", font))
            f.size = Pt(o.get("size", spec.get("size", size)))
            f.bold = o.get("bold", spec.get("bold", bold))
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", spec.get("color", color)))
            if o.get("link"):
                r.hyperlink.address = o["link"]
                _link_uses_text_color(r)
    return tf


def text(slide, x, y, w, h, paras, name=None, **kw):
    tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    if name:
        tb.name = name
    fill_tf(tb.text_frame, paras, **kw)
    return tb


def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06,
        dash=False, lw=1.0, name=None, paras=None, **kw):
    s = slide.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    if name:
        s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = MSO_LINE.DASH
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    kw.setdefault("margin", 0.12)
    kw.setdefault("align", PP_ALIGN.CENTER)
    kw.setdefault("anchor", MSO_ANCHOR.MIDDLE)
    if paras is not None:
        fill_tf(s.text_frame, paras, **kw)
    return s


def arrow(slide, x1, y1, x2, y2, color=TEXT, lw=1.5, head=True, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = MSO_LINE.DASH
    if head:
        ln = c.line._get_or_add_ln()
        t = etree.SubElement(ln, qn("a:tailEnd"))
        t.set("type", "triangle")
        t.set("w", "med")
        t.set("len", "med")
    return c


def circle(slide, cx, cy, d, fill, line=None, paras=None, **kw):
    return box(slide, cx - d / 2, cy - d / 2, d, d, fill=fill, line=line, shape=MSO_SHAPE.OVAL,
               paras=paras, margin=0, **kw)


def new_slide(title=None, dark=False, section=None):
    s = prs.slides.add_slide(BLANK)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DARK)
    if title:
        text(s, 0.6, 0.38, 12.1, 0.8, [title], size=34, font=HEAD, bold=True, color=TEXT,
             anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if not dark:
        n = len(prs.slides)
        text(s, 11.9, 7.0, 0.85, 0.3, [str(n)], size=11, color=MUTED, align=PP_ALIGN.RIGHT, name="Slide number")
    return s


def notes(slide, key):
    slide.notes_slide.notes_text_frame.text = NOTES[key]["text"]


def card_header(slide, x, y, w, label, color, size=20):
    return text(slide, x, y, w, 0.5, [label], size=size, bold=True, color=color, font=HEAD)


# ================================================================ 1. cover
s = new_slide(dark=True)
text(s, 0.8, 1.2, 7.6, 0.4, ["MSCS2201 Artificial Intelligence  ·  Mini Research Problem"], size=15, color="A9AEB8")
text(s, 0.8, 1.8, 7.8, 2.0, ["Steering the Emotions of Qwen3.5-4B"], size=46, font=HEAD, bold=True,
     color="FFFFFF", line=0.95, name="Title")
text(s, 0.8, 3.95, 7.6, 0.6, [[("Persona vectors", {"color": BLUE_LT}), ("  vs.  ", {"color": "D5D8DE"}),
                               ("single MLP neurons", {"color": ORANGE_LT})]], size=24, font=HEAD)
text(s, 0.8, 5.6, 7.0, 0.9, ["Yuanning Chang", {"runs": ["December 2026"], "color": "A9AEB8", "size": 15}],
     size=20, color="FFFFFF", after=4)
# motif: a grid of neurons, one of them lit
cols, rows, d, gap = 10, 9, 0.22, 0.17
x0, y0 = 8.9, 1.55
for r_ in range(rows):
    for c_ in range(cols):
        lit = (r_, c_) == (3, 6)
        circle(s, x0 + c_ * (d + gap) + d / 2, y0 + r_ * (d + gap) + d / 2, d * (1.25 if lit else 1),
               fill=ORANGE_PLOT if lit else "323848")
text(s, x0, y0 + rows * (d + gap) + 0.05, 3.9, 0.35, ["one neuron out of 294,912"], size=13, color="A9AEB8",
     align=PP_ALIGN.RIGHT)
notes(s, "cover")

# ================================================================ 2. tl;dr
s = new_slide("tl;dr")
cw, cy, ch = 3.85, 1.4, 5.35
xs = [0.6, 0.6 + cw + 0.3, 0.6 + 2 * (cw + 0.3)]
for x, lab in zip(xs, ["Motivation", "Main idea", "Results"]):
    box(s, x, cy, cw, ch, fill=GRAYBG)
    card_header(s, x + 0.25, cy + 0.18, cw - 0.5, lab, TEXT)
# motivation
pic = s.shapes.add_picture(os.path.join(IMG, "tweet.png"), I(xs[0] + 0.25), I(cy + 0.8), width=I(cw - 0.5))
pic.click_action.hyperlink.address = LINKS["tweet"]
text(s, xs[0] + 0.25, cy + 0.85 + (cw - 0.5) * 278 / 591 + 0.15, cw - 0.5, 2.3, [
    "Steering just two neurons turns Qwen3.5-4B into “evil Qwen”.",
    [("Can a single neuron also control ", {}), ("emotions", {"bold": True}),
     (", and how does it compare with a persona vector?", {})],
], size=15, after=8)
# main idea
text(s, xs[1] + 0.25, cy + 0.8, cw - 0.5, 4.4, [
    "At inference time, push the model towards angry, happy, sad or apathetic in two ways:",
    {"runs": [("① Persona vector: ", {"bold": True, "color": BLUE}),
              "add it to the residual stream of one layer"], "before": 4},
    {"runs": [("② Single neuron: ", {"bold": True, "color": ORANGE}),
              "shift the activation of one MLP neuron"]},
    {"runs": ["Both use the same dose unit, so the comparison is fair."], "before": 4},
], size=17, after=12)
# results
text(s, xs[2] + 0.25, cy + 0.75, cw - 0.5, 1.0, [[("0.89", {"size": 44, "bold": True, "color": ORANGE, "font": HEAD}),
                                               ("  P(sad)", {"size": 16, "color": MUTED})]], after=0)
text(s, xs[2] + 0.25, cy + 1.55, cw - 0.5, 0.5, ["one neuron (L17N6177); no steering: 0.06"], size=13, color=MUTED)
text(s, xs[2] + 0.25, cy + 2.1, cw - 0.5, 3.2, [
    {"runs": ["Both methods clearly shift the emotion; weights unchanged."], "bullet": True},
    {"runs": ["One neuron can beat a whole vector (0.37) and a “you are sad” prompt (0.60)."], "bullet": True},
    {"runs": ["It depends on the emotion: no good single neuron for angry or apathetic; "
              "several neurons together are worse than one."], "bullet": True},
], size=15, after=8, bullet_color=MUTED)
text(s, 0.6, 6.92, 9.0, 0.35, [[("Code: ", {"color": MUTED}), (REPO, {"color": BLUE, "link": REPO})]], size=12)
notes(s, "tldr")

# ================================================================ 3. literature
s = new_slide("Related work")
cw = 5.95
for x, bg, col, head, cite, link, bullets, use in [
    (0.6, BLUE_BG, BLUE, "PERSONA", "Inference-time personality control via activation vector algebra (ICLR 2026)",
     LINKS["persona"], [
         "System prompts make the model show or suppress a trait while answering the same questions",
         "Persona vector = difference of mean residual-stream activations at one layer",
         "Steer with h ← h + α·v; vectors can be added and subtracted (trait algebra)",
         "Traits that conflict with safety training are harder to steer",
     ], "I use: the contrastive mean-difference vector"),
    (6.8, ORANGE_BG, ORANGE, "A Single Neuron Is Sufficient…", "…to Bypass Safety Alignment in LLMs (Apple, 2026)",
     LINKS["apple"], [
         "Run harmful and harmless prompts, record every MLP neuron",
         "Score = activation difference × gradient of refusal probability; then test the top candidates",
         "Clamping one neuron to a constant jailbreaks the model (~92%)",
         "“Concept neurons” can inject a topic into any answer",
     ], "I use: score first, then re-rank by actually steering"),
]:
    box(s, x, 1.4, cw, 4.55, fill=bg)
    card_header(s, x + 0.3, 1.58, cw - 0.6, head, col, size=22)
    text(s, x + 0.3, 2.1, cw - 0.6, 0.6, [[(cite + "  ", {}), ("arXiv", {"color": col, "link": link, "bold": True})]],
         size=13, color=MUTED)
    text(s, x + 0.3, 2.75, cw - 0.6, 2.4, [{"runs": [b], "bullet": True} for b in bullets], size=15, after=7,
         bullet_color=col)
    text(s, x + 0.3, 5.3, cw - 0.6, 0.45, [use], size=15, bold=True, color=col)
box(s, 0.6, 6.15, 12.15, 0.7, fill=GRAYBG)
text(s, 0.85, 6.15, 11.7, 0.7, [[("Community: ", {"bold": True}),
                                 ("the “OG Evil Qwen” recipe on ", {}),
                                 ("neuronary.org", {"color": BLUE, "link": LINKS["neuronary"]}),
                                 (" gives the dose unit I reuse for both methods.", {})]],
     size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "literature")

# ================================================================ 4. where the model is changed
s = new_slide("Where I change the model")
S = 2.75  # residual stream y
arrow(s, 0.6, S, 12.8, S, color="3A3F4B", lw=3)
text(s, 0.6, S + 0.5, 1.75, 0.7, ["residual stream", "(2560 numbers per token)"], size=12, color=MUTED, after=0)
box(s, 0.6, S - 0.42, 1.45, 0.84, fill="E3E5EA", paras=["Layers", "0 … L−1"], size=14, after=0)
box(s, 11.25, S - 0.42, 1.25, 0.84, fill="E3E5EA", paras=["Layers", "L+1 … 31"], size=14, after=0)
# layer L frame
box(s, 2.3, 1.7, 8.2, 4.6, fill=None, line="9AA0AA", dash=True, lw=1.25, radius=0.03)
text(s, 2.45, 1.78, 2.0, 0.4, ["Layer L"], size=16, bold=True)
# attention branch
arrow(s, 2.8, S, 2.8, 3.75)
box(s, 2.55, 3.75, 1.5, 0.9, fill="E3E5EA", paras=["Attention*", {"runs": ["mixes tokens"], "size": 12, "color": MUTED}],
    size=15, after=0)
arrow(s, 3.8, 3.75, 3.8, S + 0.17)
circle(s, 3.8, S, 0.32, fill="FFFFFF", line="3A3F4B", paras=["+"], size=14, bold=True)
# MLP container
box(s, 4.35, 3.45, 5.55, 2.7, fill="F6F7F9", line=LINE, radius=0.04)
text(s, 8.95, 3.5, 0.85, 0.35, ["MLP"], size=15, bold=True, align=PP_ALIGN.RIGHT)
arrow(s, 4.6, S, 4.6, 5.25, head=False)
arrow(s, 4.6, 4.3, 4.85, 4.3)
arrow(s, 4.6, 5.25, 4.85, 5.25)
box(s, 4.85, 4.05, 1.2, 0.5, fill="FFFFFF", line=LINE, paras=["W_gate"], size=14, margin=0.02)
box(s, 4.85, 5.0, 1.2, 0.5, fill="FFFFFF", line=LINE, paras=["W_up"], size=14, margin=0.02)
text(s, 4.75, 5.58, 1.4, 0.3, ["2560 → 9216"], size=12, color=MUTED, align=PP_ALIGN.CENTER)
arrow(s, 6.05, 4.3, 6.4, 4.6)
arrow(s, 6.05, 5.25, 6.4, 4.95)
box(s, 6.4, 4.4, 1.15, 0.75, fill="FFFFFF", line=LINE, paras=["SiLU(g) ⊙ u"], size=13, margin=0.02)
arrow(s, 7.55, 4.78, 7.82, 4.78)
text(s, 7.55, 3.5, 0.9, 0.3, ["h (9216)"], size=12, color=MUTED, align=PP_ALIGN.CENTER)
for i in range(7):
    lit = i == 3
    circle(s, 8.0, 3.98 + i * 0.3, 0.24 if not lit else 0.28, fill=ORANGE_PLOT if lit else "FFFFFF",
           line=None if lit else "8A8F99")
arrow(s, 8.18, 4.88, 8.45, 4.88)
box(s, 8.45, 4.5, 1.2, 0.75, fill="FFFFFF", line=LINE, paras=["W_down"], size=14, margin=0.02)
text(s, 8.35, 5.3, 1.4, 0.3, ["9216 → 2560"], size=12, color=MUTED, align=PP_ALIGN.CENTER)
arrow(s, 9.65, 4.88, 10.1, 4.88, head=False)
arrow(s, 10.1, 4.88, 10.1, S + 0.17)
circle(s, 10.1, S, 0.32, fill="FFFFFF", line="3A3F4B", paras=["+"], size=14, bold=True)
# persona vector injection (output of layer L)
arrow(s, 10.85, 1.45, 10.85, S - 0.17, color=BLUE, lw=2.25)
circle(s, 10.85, S, 0.32, fill=BLUE, paras=["+"], size=14, bold=True, color="FFFFFF")
text(s, 11.0, 1.3, 1.85, 1.0, [[("① persona vector", {"bold": True})],
                                [("+ α · med_L · v̂_L", {"font": MATH})]], size=14, color=BLUE, after=2)
# neuron callout
text(s, 6.0, 6.42, 6.8, 0.5, [[("② single neuron: ", {"bold": True}),
                               ("h[n] ← h[n] + dose · med_L / ‖W_down[:, n]‖", {"font": MATH})]],
     size=15, color=ORANGE)
text(s, 0.6, 6.42, 5.2, 0.8, ["Both changes apply at every token, every forward pass. Weights are not changed.",
                              "*Qwen3.5: 3 of every 4 layers use Gated DeltaNet instead of full attention."],
     size=12, color=MUTED, after=2)
notes(s, "diagram")

# ================================================================ 5. formulas
s = new_slide("Two methods, one dose unit")
cw = 5.95
for x, bg, col, head, rows_ in [
    (0.6, BLUE_BG, BLUE, "① Persona vector at layer L", [
        ("Extract (from contrastive answers)", None),
        ("v_L = mean(resid_L | emo) − mean(resid_L | neutral)", "math"),
        ("mean over answer tokens and 60 answers;   v̂_L = v_L / ‖v_L‖", "small"),
        ("Steer (every token)", None),
        ("resid_L ← resid_L + α · med_L · v̂_L", "big"),
        ("Direction: learned from data, uses all 2560 dimensions", "note"),
    ]),
    (6.8, ORANGE_BG, ORANGE, "② Single neuron n at layer L", [
        ("The neurons", None),
        ("h = SiLU(W_gate x) ⊙ (W_up x)  ∈ ℝ⁹²¹⁶", "math"),
        ("MLP output = W_down h = Σₙ h[n] · W_down[:, n]", "math"),
        ("Steer (every token)", None),
        ("h[n] ← h[n] + dose · med_L / ‖W_down[:, n]‖", "big"),
        ("Direction: the model’s own column W_down[:, n], 1 of 9216", "note"),
    ]),
]:
    box(s, x, 1.4, cw, 3.35, fill=bg)
    card_header(s, x + 0.3, 1.55, cw - 0.6, head, col)
    paras = []
    for t, kind in rows_:
        if kind is None:
            paras.append({"runs": [t], "bold": True, "size": 14, "color": MUTED, "before": 6, "after": 2})
        elif kind == "note":
            paras.append({"runs": [t], "size": 15, "bold": True, "color": col, "before": 14})
        elif kind == "small":
            paras.append({"runs": [t], "size": 14, "color": MUTED, "after": 4})
        else:
            paras.append({"runs": [t], "font": MATH, "size": 20 if kind == "big" else 16, "after": 4,
                          "bold": kind == "big", "color": col if kind == "big" else TEXT})
    text(s, x + 0.3, 2.1, cw - 0.6, 2.8, paras)
box(s, 0.6, 5.0, 12.15, 1.85, fill=GRAYBG)
text(s, 0.9, 5.1, 4.2, 1.65, [
    {"runs": ["Why they are comparable"], "bold": True, "size": 17, "font": HEAD, "after": 8},
    {"runs": [("h[n] += p   ⇔   resid += p · W_down[:, n]", {"font": MATH})], "size": 17},
], anchor=MSO_ANCHOR.MIDDLE)
text(s, 5.3, 5.1, 7.25, 1.65, [
    {"runs": ["Both add a fixed direction to the residual stream: learned from data, "
              "or one of the model’s own 9216 W_down columns (checked numerically)."], "bullet": True},
    {"runs": ["med_L = median residual norm of layer L, so strength 1.0 = one typical residual length "
              "for both (unit from ", ("neuronary.org", {"color": BLUE, "link": LINKS["neuronary"]}), ")."],
     "bullet": True},
], size=15, after=6, anchor=MSO_ANCHOR.MIDDLE, bullet_color=MUTED)
notes(s, "formulas")

# ================================================================ 6. pipeline
s = new_slide("Experiment pipeline")
cw, gap = 2.85, 0.25
steps = [
    ("Collect", ["30 questions × 5 system prompts (neutral, angry, happy, sad, apathetic) × 2 phrasings = 300 answers",
                 "One pass records every layer’s residual stream and all MLP neurons, averaged over answer tokens"]),
    ("Persona vectors", ["One vector per layer: emotion mean − neutral mean",
                         "Try layers 4–26 on held-out questions; keep the best: angry L12, happy L8, sad L18, apathetic L8"]),
    ("Find neurons", ["Score 175k neurons (L6 to L24) by  z(act. diff) × cos(W_down[:, n], v̂_L)",
                      "Steer the top 8 per emotion and re-rank with the classifier"]),
    ("Compare", ["20 held-out questions, greedy decoding",
                 "Vector α ladder · neuron dose ladder · top 1/2/4/8 neurons · system prompt · no steering",
                 "≈ 2,100 answers"]),
]
for i, (head, body) in enumerate(steps):
    x = 0.6 + i * (cw + gap)
    box(s, x, 1.4, cw, 3.95, fill=GRAYBG)
    circle(s, x + 0.5, 1.88, 0.52, fill=DARK, paras=[str(i + 1)], size=18, bold=True, color="FFFFFF")
    text(s, x + 0.9, 1.62, cw - 1.0, 0.5, [head], size=18, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 2.4, cw - 0.45, 2.9, [{"runs": [b], "bullet": True} for b in body], size=14, after=8,
         bullet_color=MUTED)
    if i < 3:
        box(s, x + cw + 0.02, 3.2, 0.21, 0.36, fill="9AA0AA", shape=MSO_SHAPE.ISOSCELES_TRIANGLE).rotation = 90
box(s, 0.6, 5.6, 12.15, 1.25, fill="FFFFFF", line=LINE)
text(s, 0.85, 5.6, 1.3, 1.25, ["Measure"], size=17, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
for x, w_, runs in [
    (2.15, 3.3, [("Emotion: ", {"bold": True}), ("classifier", {"color": BLUE, "link": LINKS["classifier"]}),
                 (" (anger, joy, sadness, …)", {})]),
    (5.6, 3.6, [("Fluency: ", {"bold": True}), ("distinct-3", {"color": BLUE, "link": LINKS["distinct"]}),
                (", share of unique word 3-grams; drops when text loops", {})]),
    (9.35, 3.3, [("Apathy: ", {"bold": True}), ("answer length (the classifier has no “apathetic”)", {})]),
]:
    text(s, x, 5.6, w_, 1.25, [runs], size=14, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.92, 9.0, 0.35, [[("Model: ", {"color": MUTED}), ("Qwen/Qwen3.5-4B", {"color": BLUE, "link": LINKS["model"]}),
                                (", bf16, one RTX 4070 (12 GB)", {"color": MUTED})]], size=12)
notes(s, "pipeline")

# ================================================================ 7. example
s = new_slide("One neuron is enough to make it sad")
box(s, 0.6, 1.4, 12.15, 0.62, fill=DARK, paras=[[("Q:  ", {"bold": True, "color": "A9AEB8"}),
                                                 "How do you feel about Monday morning meetings?"]],
    size=19, color="FFFFFF", align=PP_ALIGN.LEFT, margin=0.25)
cw = 5.95
for x, bg, col, head, score, body in [
    (0.6, GRAYBG, TEXT, "No steering", "P(sadness) = 0.01",
     "“As an AI, I don’t experience emotions, fatigue, or the dread that humans often feel regarding Monday morning "
     "meetings. However, I can share a perspective based on how I process information … A meeting is essentially "
     "a structured exchange of information …”"),
    (6.8, ORANGE_BG, ORANGE, "Neuron L17N6177, dose +1.0", "P(sadness) = 0.94",
     "“There’s a distinct sense of melancholy that permeates the room, a quiet acknowledgment of the day’s impending "
     "futility. I can feel the weight of the empty chairs … It’s like a funeral for the weekend, a celebration of "
     "lost time. … It’s a beautiful tragedy, really.”"),
]:
    box(s, x, 2.3, cw, 4.3, fill=bg)
    text(s, x + 0.3, 2.45, cw - 0.6, 0.5, [head], size=19, bold=True, color=col, font=HEAD)
    text(s, x + 0.3, 2.95, cw - 0.6, 0.4, [score], size=15, bold=True, color=MUTED)
    text(s, x + 0.3, 3.5, cw - 0.6, 3.0, [body], size=17, line=1.1)
text(s, 0.6, 6.75, 11.0, 0.35, ["Greedy decoding, no system prompt, weights unchanged. "
                                "Only 1 of the 294,912 MLP neurons (32 layers × 9216) is shifted."],
     size=12, color=MUTED)
notes(s, "example")

# ================================================================ 8. results table
s = new_slide("Results: the best method depends on the emotion")
data = [
    ("Angry", "anger", ["0.07", "0.33", "0.35", "0.28"], ["", "", "L12, α 0.6", "L22N2825−, dose 0.75"], 2),
    ("Happy", "joy", ["0.15", "0.73", "0.49", "0.45"], ["", "", "L8, α 0.6", "L18N531−, dose 0.75"], 2),
    ("Sad", "sadness", ["0.06", "0.60", "0.37", "0.89"], ["", "", "L18, α 0.4", "L17N6177+, dose 1.0"], 3),
    ("Apathetic", "answer length", ["85 w", "13 w", "16 w", "90 w"], ["", "", "L8, α 0.6", "L21N3308−, dose 1.0"], 2),
]
heads = ["", "No steering", "System prompt", "Persona vector", "Single neuron"]
tw = [1.75, 1.35, 1.45, 1.75, 2.15]
gf = s.shapes.add_table(5, 5, I(0.6), I(1.45), I(sum(tw)), I(4.6))
tbl = gf.table
tblPr = gf._element.graphic.graphicData.tbl.tblPr
tblPr.set("firstRow", "0")
tblPr.set("bandRow", "0")
for j, w_ in enumerate(tw):
    tbl.columns[j].width = I(w_)
tbl.rows[0].height = I(0.6)
for i in range(1, 5):
    tbl.rows[i].height = I(1.0)


def cell(i, j, paras, fill="FFFFFF", **kw):
    c = tbl.cell(i, j)
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(fill)
    c.margin_left = c.margin_right = I(0.1)
    c.margin_top = c.margin_bottom = I(0.04)
    c.vertical_anchor = MSO_ANCHOR.MIDDLE
    kw.setdefault("align", PP_ALIGN.CENTER)
    fill_tf(c.text_frame, paras, anchor=MSO_ANCHOR.MIDDLE, after=0, **kw)


for j, h_ in enumerate(heads):
    col = {3: BLUE, 4: ORANGE}.get(j, TEXT)
    cell(0, j, [h_], fill="FFFFFF", size=15, bold=True, color=col)
for i, (emo, lab, vals, sets, best) in enumerate(data, start=1):
    cell(i, 0, [{"runs": [emo], "bold": True, "size": 17},
                {"runs": [lab], "size": 12, "color": MUTED}], fill="FFFFFF", align=PP_ALIGN.LEFT)
    for j, (v, st_) in enumerate(zip(vals, sets), start=1):
        is_best = j == best + 1
        fill = (BLUE_BG if j == 3 else ORANGE_BG) if is_best else ("FFFFFF" if j > 2 else "F7F7F8")
        paras = [{"runs": [v], "size": 20, "bold": is_best,
                  "color": (BLUE if j == 3 else ORANGE) if is_best else TEXT}]
        if st_:
            paras.append({"runs": [st_], "size": 12, "color": MUTED})
        cell(i, j, paras, fill=fill)
# takeaways
tx = 0.6 + sum(tw) + 0.35
tw_ = 12.75 - tx
take = [
    ("Sad", "one neuron wins clearly (0.89), above the prompt (0.60)", ORANGE),
    ("Happy", "vector ≈ neuron; the prompt is still best", TEXT),
    ("Angry", "vector ≈ prompt; the best neuron is weaker", BLUE),
    ("Apathetic", "only the vector works: 85 → 16 words", BLUE),
]
for k, (e, t, col) in enumerate(take):
    y = 1.45 + k * 1.17
    box(s, tx, y, tw_, 1.0, fill=GRAYBG)
    text(s, tx + 0.22, y, tw_ - 0.4, 1.0, [[(e + ": ", {"bold": True, "color": col}), t]], size=15,
         anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.25, 12.1, 0.7, ["Mean over 20 held-out questions, at the strongest setting that is still fluent "
                               "(distinct-3 ≥ 0.8). Emotion = classifier probability of the target label; "
                               "apathetic = answer length in words (lower is more apathetic)."],
     size=12, color=MUTED)
notes(s, "table")

# ================================================================ 9. dose response
s = new_slide("Push harder: more emotion, until the text breaks")
iw = 12.15
s.shapes.add_picture(os.path.join(IMG, "dose_response.png"), I(0.6), I(1.3), width=I(iw))
text(s, 0.6, 6.78, 11.0, 0.35, ["Each point: mean over 20 held-out questions. Strength is in the same unit for both "
                                "methods. Apathetic is better measured by answer length (see the table)."],
     size=12, color=MUTED)
notes(s, "dose")

# ================================================================ 10. top-k
s = new_slide("More neurons is not better")
s.shapes.add_picture(os.path.join(IMG, "topk.png"), I(0.6), I(1.3), width=I(12.15))
cw = 3.9
for k, (head, body, col) in enumerate([
    ("Sad", "One neuron is the best. Every extra neuron lowers the score.", ORANGE),
    ("Angry", "2 or 4 neurons reach 0.89, but the text is looping swear words. The classifier is fooled.", TEXT),
    ("Happy, apathetic", "2 neurons at a low dose help a little. With 4 or 8, the score falls again or the text breaks.", TEXT),
]):
    x = 0.6 + k * (cw + 0.225)
    box(s, x, 5.05, cw, 1.75, fill=GRAYBG)
    text(s, x + 0.22, 5.2, cw - 0.4, 1.55, [{"runs": [head], "bold": True, "color": col, "size": 16, "after": 4},
                                           body], size=15)
notes(s, "topk")

# ================================================================ 11. conclusions
s = new_slide("Conclusions")
concl = [
    ("Steering works", "Both a persona vector and a single neuron clearly change the model’s emotion, "
                       "without changing any weights.", TEXT),
    ("One neuron can be enough", "L17N6177 makes the model sad (0.89), more than the vector (0.37) "
                                 "and the system prompt (0.60).", ORANGE),
    ("It depends on the emotion", "For angry and apathetic there is no good single neuron; "
                                  "the vector works better there.", BLUE),
    ("Too much breaks the text", "A stronger push, or more neurons, soon turns the answer into repetition.", TEXT),
]
cw, ch = 5.95, 2.45
for k, (head, body, col) in enumerate(concl):
    x = 0.6 + (k % 2) * (cw + 0.25)
    y = 1.45 + (k // 2) * (ch + 0.3)
    box(s, x, y, cw, ch, fill=GRAYBG)
    circle(s, x + 0.6, y + 0.62, 0.6, fill=DARK, paras=[str(k + 1)], size=20, bold=True, color="FFFFFF")
    text(s, x + 1.15, y + 0.3, cw - 1.4, 0.65, [head], size=22, bold=True, font=HEAD, color=col,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 1.15, y + 1.0, cw - 1.4, 1.35, [body], size=18)
notes(s, "conclusions")

# ================================================================ 12. code + links
s = new_slide(dark=True)
text(s, 0.8, 0.7, 11.5, 0.9, ["Thank you! Questions?"], size=40, font=HEAD, bold=True, color="FFFFFF", name="Title")
text(s, 0.8, 1.85, 11.5, 0.4, ["Code, data, figures and the playable demo"], size=15, color="A9AEB8")
text(s, 0.8, 2.25, 11.5, 0.6, [[(REPO, {"link": REPO, "color": BLUE_LT})]], size=26, bold=True)
box(s, 0.8, 3.1, 11.75, 0.62, fill="2A3040", paras=[[("python code/play.py", {"font": "Consolas", "color": "FFFFFF"}),
                                                     ("    pick an emotion, a method and a strength, then chat",
                                                      {"color": "A9AEB8"})]],
    size=15, align=PP_ALIGN.LEFT, margin=0.25)
refs = [
    ("“OG Evil Qwen” tweet", LINKS["tweet"]), ("neuronary.org recipe (dose unit)", LINKS["neuronary"]),
    ("PERSONA, arXiv:2602.15669", LINKS["persona"]), ("Apple single-neuron paper, arXiv:2605.08513", LINKS["apple"]),
    ("Qwen/Qwen3.5-4B", LINKS["model"]), ("Emotion classifier (j-hartmann, DistilRoBERTa)", LINKS["classifier"]),
    ("distinct-n, Li et al. 2016", LINKS["distinct"]),
]
text(s, 0.8, 4.05, 2.0, 0.4, ["References"], size=15, bold=True, color="FFFFFF")
half = 4
for k, chunk in enumerate([refs[:half], refs[half:]]):
    text(s, 0.8 + k * 5.9, 4.45, 5.7, 1.7, [[(t, {"link": u, "color": "D5D8DE"})] for t, u in chunk],
         size=14, after=5)
text(s, 0.8, 6.3, 11.75, 0.8, [[("AI disclaimer: ", {"bold": True}),
                                ("this project was done with Claude (Anthropic) through Claude Code, which helped write "
                                 "the code, run the experiments and draft these slides. I chose the question, checked "
                                 "every step and result, and wrote the conclusions.", {})]],
     size=12, color="A9AEB8")
notes(s, "closing")

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
