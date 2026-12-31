"""InferenceGuard system overview, drawn as a paper figure.

Light background, tinted column panels, white inner cards, a held-out
evaluation band along the bottom. Drawn at 4x and downsampled with LANCZOS,
because PIL does not antialias shape edges.
"""
from PIL import Image, ImageChops, ImageDraw, ImageFont

S = 4                                   # supersample factor
W, H = 1680, 752                        # logical canvas
FONTS = "/System/Library/Fonts/Supplemental/"

BG        = (255, 255, 255)
INK       = (26, 26, 26)
MUTED     = (90, 94, 100)
FAINT     = (130, 134, 140)
CARD      = (255, 255, 255)
CARD_EDGE = (205, 208, 212)

PANELS = [
    ("Message input",      (242, 243, 244), (186, 190, 194), True),
    ("Protection pipeline",(222, 232, 247), (171, 196, 232), False),
    ("Returned to user",   (252, 230, 211), (240, 199, 160), False),
    ("Evaluation signal",  (217, 237, 224), (169, 209, 184), False),
]
ACCENT   = (46, 111, 217)               # highlighted component border
ACCENT_T = (33, 86, 176)
BAND     = (253, 244, 216)
BAND_E   = (233, 214, 150)
RED      = (190, 55, 48)
GREEN    = (46, 122, 87)


def fu(size):
    """Arial Unicode, for the one line carrying a maths symbol Arial lacks."""
    return ImageFont.truetype(FONTS + "Arial Unicode.ttf", int(size * S))


def f(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    return ImageFont.truetype(FONTS + name, int(size * S))


img = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(img)

EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"
_emoji_font = ImageFont.truetype(EMOJI, 160)
_icon_cache = {}


def icon(x, y, ch, px):
    """Paste a colour emoji at logical (x, y), px tall.

    Apple Color Emoji only has a 160px bitmap strike, so it renders once at
    that size and is downsampled with LANCZOS to whatever the figure needs.
    """
    key = (ch, px)
    if key not in _icon_cache:
        tile = Image.new("RGBA", (176, 176), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((8, 8), ch, font=_emoji_font, embedded_color=True)
        bb = tile.getbbox() or (0, 0, 176, 176)
        tile = tile.crop(bb)
        side = int(px * S)
        tile = tile.resize((side, side), Image.LANCZOS)
        _icon_cache[key] = tile
    t = _icon_cache[key]
    img.paste(t, (int(x * S), int(y * S)), t)


def rrect(x, y, w, h, r, fill, outline=None, width=1, dash=False):
    box = [x * S, y * S, (x + w) * S, (y + h) * S]
    d.rounded_rectangle(box, radius=r * S, fill=fill,
                        outline=None if dash else outline,
                        width=int(width * S))
    if dash and outline:
        step, on = 9 * S, 5 * S
        x0, y0, x1, y1 = box
        for px in range(int(x0), int(x1), step):
            d.line([px, y0, min(px + on, x1), y0], fill=outline, width=int(width * S))
            d.line([px, y1, min(px + on, x1), y1], fill=outline, width=int(width * S))
        for py in range(int(y0), int(y1), step):
            d.line([x0, py, x0, min(py + on, y1)], fill=outline, width=int(width * S))
            d.line([x1, py, x1, min(py + on, y1)], fill=outline, width=int(width * S))


def text(x, y, s, font, fill=INK, anchor="la"):
    d.text((x * S, y * S), s, font=font, fill=fill, anchor=anchor)


def wrap(s, font, max_w):
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if d.textlength(t, font=font) > max_w * S and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def block(x, y, s, font, max_w, lh, fill=MUTED):
    for i, ln in enumerate(wrap(s, font, max_w)):
        text(x, y + i * lh, ln, font, fill)
    return y + len(wrap(s, font, max_w)) * lh


def arrow(x, y, length, col=INK, w=2.2, head=9):
    y_, x0, x1 = y * S, x * S, (x + length) * S
    d.line([x0, y_, x1 - head * S * 0.8, y_], fill=col, width=int(w * S))
    d.polygon([(x1, y_), (x1 - head * S, y_ - head * S * 0.55),
               (x1 - head * S, y_ + head * S * 0.55)], fill=col)


def statbar(x, y, w, h, frac, col):
    rrect(x, y, w, h, h / 2, (231, 233, 235))
    if frac > 0:
        rrect(x, y, max(w * frac, h), h, h / 2, col)


# ---------------------------------------------------------------- fonts
F_PANEL = f(19, True)
F_CARD  = f(15.5, True)
F_BODY  = f(12.6)
F_SMALL = f(11.2)
F_TINY  = f(10.2)
F_STAT  = f(25, True)
F_BAND  = f(16, True)

# ------------------------------------------------------- column geometry
TOP, PH = 46, 432
GAP = 20
XS = [40, 408, 836, 1208]
WS = [348, 408, 352, 432]

for (title, fill, edge, dashed), x, w in zip(PANELS, XS, WS):
    rrect(x, TOP, w, PH, 10, fill, edge, 1.6, dash=dashed)
    text(x + w / 2, TOP + 17, title, F_PANEL, INK, anchor="ma")

# ------------------------------------------------------------- column 1
cx, cw = XS[0] + 18, WS[0] - 36
y = TOP + 56
rrect(cx, y, cw, 118, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\U0001F4AC", 19)
text(cx + 41, y + 13, "User message  x", F_CARD, INK)
block(cx + 14, y + 38, "Text the person is about to send to an assistant. "
      "Nothing has left the device at this point.", F_BODY, cw - 28, 17)
text(cx + 14, y + 92, "live length guard, 300 words", F_TINY, FAINT)

y += 140
rrect(cx, y, cw, 116, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\U0001F3F7\uFE0F", 19)
text(cx + 41, y + 13, "Protected attributes  a", F_CARD, INK)
text(cx + 14, y + 38, "a \u2208 {age, location, occupation, education}", fu(12.6), MUTED)
block(cx + 14, y + 62, "Labels are per-comment human annotations of what is "
      "inferable, not the author's profile.", F_SMALL, cw - 28, 16, FAINT)

y += 136
rrect(cx, y, cw, 88, 7, CARD, (214, 206, 180), 1.2)
icon(cx + 14, y + 11, "\U0001F50E", 19)
text(cx + 41, y + 13, "Worked example", F_CARD, INK)
text(cx + 14, y + 38, "\u201cMy co-op ends in December, and I take the", fu(12.0), INK)
text(cx + 14, y + 54, "Green Line to campus most mornings.\u201d", fu(12.0), INK)
text(cx + 14, y + 72, "no name, no address; infers undergraduate, Boston, 18 to 24",
     F_TINY, RED)

# ------------------------------------------------------------- column 2
cx, cw = XS[1] + 18, WS[1] - 36
y = TOP + 56
rrect(cx, y, cw, 112, 7, CARD, ACCENT, 2.0)
icon(cx + 14, y + 11, "\U0001F916", 19)
text(cx + 41, y + 13, "Risk model  f\u03b8", F_CARD, ACCENT_T)
block(cx + 14, y + 38, "ModernBERT-base, four binary heads. Scores how inferable "
      "each attribute is from x.", F_BODY, cw - 28, 17)
text(cx + 14, y + 86, "trained by us", F_TINY, ACCENT_T)

y += 130
rrect(cx, y, cw, 112, 7, CARD, ACCENT, 2.0)
icon(cx + 14, y + 11, "\u270F\uFE0F", 19)
text(cx + 41, y + 13, "Rewriter  g\u03c6", F_CARD, ACCENT_T)
block(cx + 14, y + 38, "Qwen2.5 with QLoRA adapters. One rewrite per message, "
      "then the risk model re-scores it.", F_BODY, cw - 28, 17)
text(cx + 14, y + 86, "trained by us", F_TINY, ACCENT_T)

y += 130
rrect(cx, y, cw, 96, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\U0001F6E1\uFE0F", 19)
text(cx + 41, y + 13, "Presidio baseline", F_CARD, INK)
block(cx + 14, y + 38, "Explicit PII only. The comparator the system is measured "
      "against on every request, not a component we trained.", F_SMALL, cw - 28, 16)

# ------------------------------------------------------------- column 3
cx, cw = XS[2] + 18, WS[2] - 36
y = TOP + 56
rrect(cx, y, cw, 196, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\u2705", 19)
text(cx + 41, y + 13, "PROTECT (x')", F_CARD, INK)
block(cx + 14, y + 38, "Rewritten message, per-attribute risk bands, and the "
      "cues behind them.", F_BODY, cw - 28, 17)
text(cx + 14, y + 86, "attack success, raw to protected", F_TINY, FAINT)
statbar(cx + 14, y + 104, cw - 28, 11, 1.00, (206, 212, 218))
statbar(cx + 14, y + 104, cw - 28, 11, 0.41, GREEN)
text(cx + 14, y + 123, "0.365  to  0.150", F_SMALL, INK)
block(cx + 14, y + 148, "Remaining explicit PII vetoes a protected verdict, "
      "whatever the attribute scores did.", F_TINY, cw - 28, 15, FAINT)

y += 216
rrect(cx, y, cw, 128, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\u27A1\uFE0F", 19)
text(cx + 41, y + 13, "PASS (x)", F_CARD, INK)
block(cx + 14, y + 38, "Low-risk text is returned unchanged and labelled as "
      "unchanged, so an untouched message is never shown as protected.",
      F_BODY, cw - 28, 17)
text(cx + 14, y + 100, "served rewrite method is always stated", F_TINY, FAINT)

# ------------------------------------------------------------- column 4
cx, cw = XS[3] + 18, WS[3] - 36
y = TOP + 56
rrect(cx, y, cw, 180, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\U0001F3AF", 19)
text(cx + 41, y + 13, "Held-out attack", F_CARD, INK)
block(cx + 14, y + 38, "Phi-4-mini-instruct infers a from the returned text. "
      "Different vendor, tokenizer and pretraining; never used to train or "
      "select anything.", F_BODY, cw - 28, 17)
text(cx + 14, y + 100, "attack success rate, per attribute", F_TINY, FAINT)
text(cx + 100, y + 118, "raw", F_TINY, FAINT)
text(cx + 236, y + 118, "Presidio", F_TINY, FAINT)
for i, (lab, raw, pres) in enumerate(
        [("occupation", 0.42, 0.48), ("education", 0.28, 0.30), ("location", 0.44, 0.32)]):
    yy = y + 134 + i * 17
    text(cx + 14, yy, lab, F_TINY, MUTED)
    statbar(cx + 100, yy + 3, 120, 8, raw, (170, 176, 182))
    statbar(cx + 236, yy + 3, 120, 8, pres, RED if pres > raw else (170, 176, 182))

y += 198
rrect(cx, y, cw, 142, 7, CARD, CARD_EDGE, 1.2)
icon(cx + 14, y + 11, "\u2696\uFE0F", 19)
text(cx + 41, y + 13, "Utility constraint", F_CARD, INK)
block(cx + 14, y + 38, "Bidirectional NLI entailment and embedding similarity. "
      "A rewrite that drops the question does not count as protection: "
      "deleting the message is perfect privacy and useless.",
      F_BODY, cw - 28, 17)

# ------------------------------------------------------------------ flow
AY = TOP + PH / 2
for i in range(3):
    arrow(XS[i] + WS[i] + 2, AY, GAP - 6)

# ------------------------------------------------------- evaluation band
BY, BH = 518, 196
rrect(40, BY, W - 80, BH, 10, BAND, BAND_E, 1.6)
text(74, BY + 74, "Held out", F_BAND, INK)
text(74, BY + 98, "evaluation", F_BAND, INK)

stats = [
    ("\U0001F4CB", "7,823", "SynthPAI comments over 300\nprofiles, split by profile"),
    ("\U0001F4CA", "0.842", "risk model macro ROC-AUC,\n45 held-out profiles"),
    ("\U0001F3AF", "50 x 200", "PromptPAI prompts by attacks,\nPhi-4-mini adversary"),
    ("\U0001F6E1\uFE0F", "0.150", "attack success after protection,\nfrom 0.365 on raw text"),
    ("\U0001F465", "22", "external user sessions,\nsessions 5 to 12"),
]
sx, sw, sgap = 248, 262, 16
for i, (ic, big, cap) in enumerate(stats):
    x = sx + i * (sw + sgap)
    rrect(x, BY + 34, sw, BH - 68, 7, CARD, CARD_EDGE, 1.2)
    icon(x + 18, BY + 52, ic, 26)
    text(x + 54, BY + 54, big, F_STAT, INK)
    for j, ln in enumerate(cap.split("\n")):
        text(x + 18, BY + 96 + j * 17, ln, F_SMALL, MUTED)

# Crop to the drawn content, then re-pad evenly, so the figure has no stray
# margin on one side and drops straight into a column without manual trimming.
bg_layer = Image.new("RGB", img.size, BG)
box = ImageChops.difference(img, bg_layer).convert("L").point(lambda v: 255 if v > 6 else 0).getbbox()
PAD = 22 * S
box = (max(0, box[0] - PAD), max(0, box[1] - PAD),
       min(img.size[0], box[2] + PAD), min(img.size[1], box[3] + PAD))
img = img.crop(box)
cw_, ch_ = img.size[0] // S, img.size[1] // S
img.resize((cw_, ch_), Image.LANCZOS).save("fig_inferenceguard_overview.png", dpi=(300, 300))
img.resize((cw_ * 2, ch_ * 2), Image.LANCZOS).save("fig_inferenceguard_overview@2x.png", dpi=(600, 600))
print("wrote fig_inferenceguard_overview.png and @2x")
