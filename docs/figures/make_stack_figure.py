#!/usr/bin/env python3
"""Render docs/figures/fig_inferenceguard_stack.png, the README's layer diagram.

A layered stack, read top to bottom: what calls InferenceGuard, what
orchestrates a turn, the two protection paths, where a contributor plugs in, and
what it all executes on. The held-out evaluation sits underneath as its own
band, because it deliberately touches nothing above it.

Rendering notes, learned the hard way on `make_overview_figure.py`:

* PIL does not antialias shape edges, so everything is drawn at ``S``x and
  downsampled with LANCZOS at the end.
* Apple Color Emoji ships a single 160px bitmap strike. Icons render once at
  that size, get cached per (char, size), and are resized down.
* Geometry is asserted, not eyeballed. A card once ran 26px past its panel and
  the content-based crop hid it completely, so `_check_bounds` fails the build
  instead.

Usage::

    python3 docs/figures/make_stack_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    sys.exit("Pillow is required: pip install Pillow")

S = 4
W, H = 1680, 1020
FONTS = "/System/Library/Fonts/Supplemental/"
EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"
OUT = Path(__file__).parent / "fig_inferenceguard_stack.png"

BG = (255, 255, 255)
INK = (24, 25, 28)
MUTED = (92, 96, 103)
FAINT = (138, 142, 149)
CARD = (255, 255, 255)
CARD_EDGE = (206, 210, 215)
RULE = (224, 227, 231)

BLUE = (46, 111, 217)
BLUE_BG = (238, 244, 254)
AMBER = (183, 118, 23)
AMBER_BG = (254, 247, 232)
GREEN = (46, 122, 87)
GREEN_BG = (238, 248, 243)
VIOLET = (108, 74, 182)
VIOLET_BG = (245, 241, 254)
SLATE_BG = (246, 247, 249)
BAND = (253, 244, 216)
BAND_E = (231, 211, 145)

img = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(img)
_emoji_font = ImageFont.truetype(EMOJI, 160)
_icon_cache: dict = {}
_drawn: list = []


def f(size, bold=False):
    return ImageFont.truetype(FONTS + ("Arial Bold.ttf" if bold else "Arial.ttf"), int(size * S))


def fm(size):
    """Monospace, for the things a reader will literally type."""
    return ImageFont.truetype(FONTS + "Courier New Bold.ttf", int(size * S))


def icon(x, y, ch, px):
    key = (ch, px)
    if key not in _icon_cache:
        tile = Image.new("RGBA", (176, 176), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((8, 8), ch, font=_emoji_font, embedded_color=True)
        tile = tile.crop(tile.getbbox() or (0, 0, 176, 176))
        side = int(px * S)
        _icon_cache[key] = tile.resize((side, side), Image.LANCZOS)
    t = _icon_cache[key]
    img.paste(t, (int(x * S), int(y * S)), t)


def rrect(x, y, w, h, r, fill, outline=None, width=1.2, dash=False):
    box = [x * S, y * S, (x + w) * S, (y + h) * S]
    d.rounded_rectangle(
        box, radius=r * S, fill=fill, outline=None if dash else outline, width=int(width * S)
    )
    if dash and outline:
        step, on = int(10 * S), int(5 * S)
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
    lines, cur = [], ""
    for word in s.split():
        trial = (cur + " " + word).strip()
        if d.textlength(trial, font=font) > max_w * S and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def down_arrow(x, y, length, col=(168, 172, 178), w=2.0, head=8):
    x_, y0, y1 = x * S, y * S, (y + length) * S
    d.line([x_, y0, x_, y1 - head * S * 0.8], fill=col, width=int(w * S))
    d.polygon(
        [(x_, y1), (x_ - head * S * 0.55, y1 - head * S), (x_ + head * S * 0.55, y1 - head * S)],
        fill=col,
    )


def card(x, y, w, h, title, subtitle=None, accent=CARD_EDGE, fill=CARD, mono=False, icon_ch=None):
    """One component box. Records its bounds so `_check_bounds` can verify it."""
    rrect(x, y, w, h, 7, fill, accent, 1.4)
    rrect(x, y, 3.5, h, 1.8, accent)  # accent spine, as in the reference figure
    tx = x + 14
    if icon_ch:
        icon(tx, y + (h - 17) / 2 if not subtitle else y + 11, icon_ch, 17)
        tx += 25
    title_font = fm(13) if mono else f(14.5, True)
    if subtitle:
        text(tx, y + 11, title, title_font, INK)
        for i, line in enumerate(wrap(subtitle, f(12), w - (tx - x) - 14)):
            text(tx, y + 31 + i * 15, line, f(12), MUTED)
    else:
        text(tx, y + h / 2, title, title_font, INK, anchor="lm")
    _drawn.append((x, y, x + w, y + h, title))


def layer(y, h, name, blurb, tint=None):
    """A horizontal band: tint, left-hand label, and a dashed rule underneath."""
    if tint:
        rrect(36, y, W - 72, h, 10, tint)
    text(44, y + 14, name.upper(), f(12.5, True), INK)
    for i, line in enumerate(wrap(blurb, f(11.5), 150)):
        text(44, y + 34 + i * 14, line, f(11.5), FAINT)
    ry = y + h + 9
    for px in range(36 * S, (W - 36) * S, int(11 * S)):
        d.line([px, ry * S, min(px + int(6 * S), (W - 36) * S), ry * S], fill=RULE, width=int(1.4 * S))


def _check_bounds():
    """Fail loudly rather than let the crop hide an overflowing card."""
    problems = [
        f"{t!r} at ({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}) escapes the canvas"
        for (x0, y0, x1, y1, t) in _drawn
        if x0 < 36 or x1 > W - 36 or y0 < 0 or y1 > H
    ]
    for i, (ax0, ay0, ax1, ay1, at) in enumerate(_drawn):
        for bx0, by0, bx1, by1, bt in _drawn[i + 1 :]:
            if ax0 < bx1 - 0.5 and bx0 < ax1 - 0.5 and ay0 < by1 - 0.5 and by0 < ay1 - 0.5:
                problems.append(f"{at!r} overlaps {bt!r}")
    if problems:
        sys.exit("Geometry check failed:\n  " + "\n  ".join(problems))


# ----------------------------------------------------------------- header
text(44, 30, "The InferenceGuard stack", f(27, True), INK)
text(
    44, 66,
    "From text to measured protection: what calls it, what runs a turn, and what it runs on.",
    f(14), MUTED,
)

X0, X1 = 212, W - 44
AREA = X1 - X0

# ------------------------------------------------------- 1. interfaces
y = 112
layer(y, 76, "Interfaces", "Four front doors, one library behind them", SLATE_BG)
cw = (AREA - 3 * 14) / 4
for i, (title, sub, ch, mono) in enumerate([
    ("import inferenceguard", "Public Python API", None, True),
    ("OpenAI-compatible", "Drop-in base_url swap", "\U0001F50C", False),
    ("Local web UI", "Demo, not the product", "\U0001F5A5", False),
    ("Benchmark CLI", "src.evaluation.run", "\U0001F4CA", False),
]):
    card(X0 + i * (cw + 14), y + 10, cw, 56, title, sub, CARD_EDGE, CARD, mono, ch)

# ---------------------------------------------------- 2. orchestration
y = 206
layer(y, 76, "Orchestration", "One turn, six steps, nothing hidden", SLATE_BG)
card(X0, y + 10, AREA * 0.52, 56, "InferenceGuardPipeline",
     "Six subsystems, all injected. process_turn() returns risk before and after.",
     VIOLET, VIOLET_BG, True)
card(X0 + AREA * 0.52 + 14, y + 10, AREA * 0.48 - 14, 56, "Conversation session state",
     "Pseudonym map and per-attribute history, TTL-expired.", CARD_EDGE, CARD, False, "\U0001F9F5")

# -------------------------------------------------------- 3. protection
y = 300
layer(y, 272, "Protection", "Two paths that are never averaged together", None)

gh = 118
rrect(X0, y + 10, AREA, gh, 9, BLUE_BG, BLUE, 1.4, dash=True)
text(X0 + 16, y + 22, "EXPLICIT PATH", f(11.5, True), BLUE)
text(X0 + 128, y + 22, "what the text says", f(11.5), MUTED)
ew = (AREA - 32 - 14) / 2
card(X0 + 16, y + 44, ew, 68, "Presidio detector",
     "Names, emails, phone numbers, SSNs. Spans, not inference.", BLUE, CARD)
card(X0 + 16 + ew + 14, y + 44, ew, 68, "Deterministic pseudonymizer",
     "Same surface form keeps the same token for the whole conversation.", BLUE, CARD)

y2 = y + 10 + gh + 14
rrect(X0, y2, AREA, gh, 9, AMBER_BG, AMBER, 1.4, dash=True)
text(X0 + 16, y2 + 12, "INFERENTIAL PATH", f(11.5, True), AMBER)
text(X0 + 150, y2 + 12, "what the text implies, which is 90.5% of it", f(11.5), MUTED)
iw = (AREA - 32 - 3 * 12) / 4
for i, (title, sub) in enumerate([
    ("Risk estimator", "ModernBERT, calibrated per attribute"),
    ("Cue attribution", "Which spans caused the score"),
    ("Rewriter", "Qwen2.5 + QLoRA, cue-conditioned"),
    ("Utility check", "DeBERTa NLI. A guardrail, not a headline"),
]):
    card(X0 + 16 + i * (iw + 12), y2 + 34, iw, 68, title, sub, AMBER, CARD)

# -------------------------------------------------- 4. extension points
y = 590
layer(y, 78, "Extension", "Where you plug in without forking", GREEN_BG)
ew2 = (AREA - 2 * 14) / 3
for i, (title, sub, mono) in enumerate([
    ("RewriteMethod", "rewrite(text) -> str. The whole interface.", True),
    ("Entry points", 'Publish under "inferenceguard.rewrite_methods"', False),
    ("Six Protocols", "Swap any subsystem. Nothing to subclass.", False),
]):
    card(X0 + i * (ew2 + 14), y + 10, ew2, 58, title, sub, GREEN, CARD, mono)

# -------------------------------------------------------- 5. execution
y = 686
layer(y, 76, "Execution", "Local-first by default", SLATE_BG)
xw = (AREA - 2 * 14) / 3
for i, (title, sub, ch) in enumerate([
    ("CPU", "Runs everywhere. Slower, no bf16.", "\U0001F4BB"),
    ("CUDA", "A100 bf16, or T4 with fp16 and no FlashAttention-2", "\u26A1"),
    ("Hosted endpoints", "IG_MODEL_BACKEND=remote. Fails loudly, never substitutes.", "\u2601"),
]):
    card(X0 + i * (xw + 14), y + 10, xw, 56, title, sub, CARD_EDGE, CARD, False, ch)

for cx in (X0 + AREA * 0.25, X0 + AREA * 0.75):
    down_arrow(cx, 190, 14)
    down_arrow(cx, 284, 14)
    down_arrow(cx, 574, 14)
    down_arrow(cx, 670, 14)

# ------------------------------------------------- held-out evaluation
y = 790
rrect(36, y, W - 72, 150, 10, BAND, BAND_E, 1.6)
icon(52, y + 15, "\U0001F512", 19)
text(80, y + 16, "HELD-OUT EVALUATION", f(13, True), INK)
text(
    262, y + 17,
    "Deliberately touches nothing above it. That is what makes the numbers mean anything.",
    f(12), MUTED,
)
hw = (W - 72 - 32 - 2 * 14) / 3
for i, (title, sub) in enumerate([
    ("Phi-4-mini adversary",
     "Never used to train, select, filter or tune anything."),
    ("Wilson 95% intervals",
     "Differences the intervals do not support are not claimed."),
    ("Committed artifacts",
     "Every quoted number regenerates from a committed script."),
]):
    card(52 + i * (hw + 14), y + 46, hw, 64, title, sub, BAND_E, (255, 252, 243))

text(
    52, y + 122,
    "Headline, n=50 prompts x 200 attacks per method:   raw 0.365   "
    "Presidio 0.360   prompt-only 0.185   fine-tuned 0.150",
    f(12.5, True), INK,
)

def trim(image, pad):
    """Crop to the drawn content, then re-pad evenly.

    `Image.getbbox()` is the obvious call and it is wrong here: it returns the
    box of non-*zero* pixels, and the background is white, which is as non-zero
    as a pixel gets. It therefore reports the whole canvas and the crop silently
    does nothing. Differencing against a solid background first is what actually
    finds the content.
    """
    background = Image.new("RGB", image.size, BG)
    bbox = ImageChops.difference(image, background).getbbox()
    if not bbox:
        return image
    cropped = image.crop(bbox)
    padded = Image.new("RGB", (cropped.width + 2 * pad, cropped.height + 2 * pad), BG)
    padded.paste(cropped, (pad, pad))
    return padded


_check_bounds()

out = trim(img.resize((W, H), Image.LANCZOS), 22)
out.save(OUT, dpi=(300, 300))
print(f"wrote {OUT}  {out.width}x{out.height}")

retina_path = OUT.with_name(OUT.stem + "@2x.png")
retina = trim(img.resize((W * 2, H * 2), Image.LANCZOS), 44)
retina.save(retina_path, dpi=(600, 600))
print(f"wrote {retina_path}  {retina.width}x{retina.height}")
