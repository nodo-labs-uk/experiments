"""Animated diagram for the blog post: one real test comment through three methods.

Lanes: our method (Clef-flash answers questions, logistic regression on the answers), embeddings
(BGE-M3 numbers, logistic regression) and asking a model directly (Claude Opus). Every number is
real output from results/gif_data.json. Writes light and dark versions, in a wide and a phone
layout, as an animated GIF plus a still PNG of the last frame (for reduced motion).

Usage: python make_gif.py OUT_DIR FONT_DIR
FONT_DIR must hold instrument-sans-latin.woff2 and ibm-plex-mono-400-latin.woff2 (both OFL).
"""

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
FONTS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("fonts")
DATA = json.loads(Path("results/gif_data.json").read_text())

SS = 3  # supersampling factor while drawing
OUT_SCALE = 1.5  # output pixels per CSS pixel
FPS = 12

THEMES = {
    "light": dict(bg="#FFFFFF", ink="#1B1D29", body="#3A3E51", muted="#5E6275", line="#E3E1E8", panel="#F7F6FA",
                  ours="#6A4CE2", emb="#F47230", ask="#9C99AE", ok="#1B1D29"),
    "dark": dict(bg="#14151D", ink="#EDEBF5", body="#C8C5D6", muted="#9C99AE", line="#2D3042", panel="#1B1D27",
                 ours="#9887EF", emb="#E76624", ask="#6E6B80", ok="#EDEBF5"),
}

# Short labels for the questions shown as bars (the six with the largest answers).
SHORT = {
    "Does the comment use profanity or strong language?": "profanity?",
    "Is the comment brief and to the point, or is it lengthy and rambling?": "brief?",
    "Is the comment responding to a previous comment or statement?": "a reply?",
    "Does the comment express a strong emotion such as anger or frustration?": "strong emotion?",
    "Is the tone of the comment sarcastic?": "sarcastic?",
    "Does the comment contain a personal attack or insult?": "personal attack?",
}


def font(size, mono=False, weight=400):
    f = ImageFont.truetype(str(FONTS / ("ibm-plex-mono-400-latin.woff2" if mono else "instrument-sans-latin.woff2")), int(size * SS))
    if not mono:
        try:
            f.set_variation_by_axes([weight])
        except OSError:
            pass
    return f


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


class Canvas:
    def __init__(self, w, h, theme):
        self.t = THEMES[theme]
        self.img = Image.new("RGB", (int(w * SS), int(h * SS)), self.t["bg"])
        self.d = ImageDraw.Draw(self.img)

    def fade(self, colour, a):
        return mix(self.t["bg"], colour, a)

    def box(self, x, y, w, h, outline, fill=None, a=1.0, r=4, width=1.5):
        if a <= 0:
            return
        self.d.rounded_rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS], r * SS,
                                 fill=self.fade(fill, a) if fill else None, outline=self.fade(outline, a), width=int(width * SS))

    def rect(self, x, y, w, h, colour, a=1.0, r=2):
        if a <= 0 or w <= 0:
            return
        self.d.rounded_rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS], r * SS, fill=self.fade(colour, a))

    def line(self, pts, colour, a=1.0, width=1.5, progress=1.0):
        if a <= 0 or progress <= 0:
            return
        # Draw the polyline up to the given share of its length.
        segs = list(zip(pts, pts[1:]))
        total = sum(math.dist(p, q) for p, q in segs)
        left = total * progress
        out = [pts[0]]
        for p, q in segs:
            dlen = math.dist(p, q)
            if left >= dlen:
                out.append(q)
                left -= dlen
            else:
                k = left / dlen if dlen else 0
                out.append((p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k))
                break
        self.d.line([(x * SS, y * SS) for x, y in out], fill=self.fade(colour, a), width=int(width * SS), joint="curve")
        return out[-1]

    def arrowhead(self, x, y, colour, a=1.0, size=5):
        if a <= 0:
            return
        s = size * SS
        self.d.polygon([(x * SS, y * SS), (x * SS - s, y * SS - s * 0.7), (x * SS - s, y * SS + s * 0.7)], fill=self.fade(colour, a))

    def text(self, x, y, s, f, colour, a=1.0, anchor="la"):
        if a <= 0:
            return
        self.d.text((x * SS, y * SS), s, font=f, fill=self.fade(colour, a), anchor=anchor)

    def wrap(self, x, y, s, f, colour, max_w, a=1.0, lh=1.35):
        words, line, yy = s.split(), "", y
        size = f.size / SS
        for wd in words:
            test = (line + " " + wd).strip()
            if self.d.textlength(test, font=f) / SS > max_w and line:
                self.text(x, yy, line, f, colour, a)
                line, yy = wd, yy + size * lh
            else:
                line = test
        self.text(x, yy, line, f, colour, a)
        return yy + size * lh

    def result(self, scale):
        w, h = self.img.size
        return self.img.resize((round(w / SS * scale), round(h / SS * scale)), Image.LANCZOS)


LANES = [
    dict(key="ours", title="Our method: questions + classifier", model="Clef-flash", sub="answers 16 questions"),
    dict(key="emb", title="Embeddings + classifier", model="BGE-M3", sub="embedding model"),
    dict(key="ask", title="Ask a model directly", model="Claude Opus", sub="asked “is it toxic?”"),
]


def outputs(lane):
    if lane["key"] == "ours":
        return "toxic", f"p = {DATA['questions_lr_p_toxic']:.2f}", "You can read why: profanity 0.90"
    if lane["key"] == "emb":
        return "toxic", f"p = {DATA['embedding_lr_p_toxic']:.2f}", "1,024 numbers nobody can read"
    return DATA["opus"].replace("_", " "), "no training", "The model’s own idea of toxic"


class Scene:
    """Fonts, timings and the drawing pieces shared by both layouts."""

    def __init__(self, c, t, k):
        self.c, self.T, self.t = c, c.t, t
        self.f_title = font(12.5 * k, mono=True)
        self.f_body = font(14 * k)
        self.f_box = font(15 * k, weight=600)
        self.f_small = font(12 * k)
        self.f_mono = font(11.5 * k, mono=True)
        self.f_out = font(17 * k, weight=600)
        self.a_input = ease(t / 0.6)
        self.p_fork = ease((t - 0.6) / 0.8)
        self.a_model = ease((t - 1.3) / 0.5)
        self.p_rep = (t - 1.9) / 2.6
        self.a_clf = ease((t - 4.6) / 0.5)
        self.a_out = ease((t - 5.3) / 0.5)
        self.a_note = ease((t - 6.0) / 0.6)

    def input_card(self, x, y, w, h):
        c, T = self.c, self.T
        c.box(x, y, w, h, T["line"], fill=T["panel"], a=self.a_input)
        c.text(x + 14, y + 12, "One test comment", self.f_title, T["muted"], self.a_input)
        c.wrap(x + 14, y + 34, f"“{DATA['text']}”", self.f_body, T["ink"], w - 28, self.a_input)
        c.text(x + 14, y + h - 22, f"Raters’ label: {DATA['label']}", self.f_small, T["muted"], self.a_input)

    def title(self, x, y, lane):
        col = self.T[lane["key"]] if lane["key"] != "ask" else self.T["muted"]
        self.c.text(x, y, lane["title"], self.f_title, col, self.a_input)

    def model_box(self, x, y, w, lane, h=56):
        c, T = self.c, self.T
        c.box(x, y, w, h, T[lane["key"]], fill=T["bg"], a=self.a_model, width=2)
        c.text(x + w / 2, y + 20, lane["model"], self.f_box, T["ink"], self.a_model, anchor="mm")
        c.text(x + w / 2, y + 39, lane["sub"], self.f_small, T["muted"], self.a_model, anchor="mm")

    def features(self, lane, x, y, w):
        """Draw the lane's features; returns their height."""
        c, T, p = self.c, self.T, self.p_rep
        if lane["key"] == "ours":
            shown = sorted((q for q in DATA["questions"] if q["q"] in SHORT), key=lambda q: -q["p"])
            bar_x, row = x + 116, 18
            bar_w = w - 116 - 44
            for i, q in enumerate(shown):
                a = ease((p - i * 0.11) / 0.3)
                yy = y + i * row
                c.text(x, yy, SHORT[q["q"]], self.f_small, T["body"], a)
                c.rect(bar_x, yy + 3, bar_w, 9, T["line"], a)
                c.rect(bar_x, yy + 3, bar_w * q["p"] * a, 9, T["ours"], a)
                c.text(bar_x + bar_w + 8, yy, f"{q['p']:.2f}", self.f_mono, T["ink"], a)
            c.text(x, y + len(shown) * row + 2, "+ 10 more questions", self.f_small, T["muted"], ease((p - 0.75) / 0.25))
            return len(shown) * row + 20
        if lane["key"] == "emb":
            vals, rows = DATA["embedding_first"], 4
            cols = max(3, min(6, int(w // 52)))
            cw = w / cols
            for i in range(cols * rows):
                a = ease((p - ((i * 7) % (cols * rows)) * 0.03) / 0.2)
                c.text(x + (i % cols) * cw, y + (i // cols) * 20, f"{vals[i]:+.3f}", self.f_mono, T["muted"], a)
            c.text(x, y + rows * 20 + 4, f"… {DATA['embedding_dims']:,} numbers in all", self.f_small, T["muted"], ease((p - 0.75) / 0.25))
            return rows * 20 + 22
        return 0

    def clf_box(self, x, y, w, h=52):
        c, T = self.c, self.T
        c.box(x, y, w, h, T["line"], fill=T["panel"], a=self.a_clf)
        c.text(x + w / 2, y + h / 2 - 8, "logistic", self.f_small, T["ink"], self.a_clf, anchor="mm")
        c.text(x + w / 2, y + h / 2 + 9, "regression", self.f_small, T["ink"], self.a_clf, anchor="mm")

    def out_box(self, x, y, w, lane, h=52):
        c, T = self.c, self.T
        label, sub, _ = outputs(lane)
        c.box(x, y, w, h, T[lane["key"]], fill=T["bg"], a=self.a_out, width=2)
        c.text(x + w / 2, y + h / 2 - 8, label, self.f_out, T["ink"], self.a_out, anchor="mm")
        c.text(x + w / 2, y + h / 2 + 13, sub, self.f_mono, T["muted"], self.a_out, anchor="mm")

    def arrow(self, pts, start, dur=0.3, a=1.0):
        """A connector that draws itself from `start` seconds, with a head once complete."""
        prog = ease((self.t - start) / dur)
        self.c.line(pts, self.T["muted"], a, 1.5, prog)
        if prog >= 1:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            if y1 == y0:
                self.c.arrowhead(x1 + 1, y1, self.T["muted"], a)
            else:
                s = 5 * SS
                self.c.d.polygon([(x1 * SS, (y1 + 1) * SS), (x1 * SS - s * 0.7, (y1 + 1) * SS - s), (x1 * SS + s * 0.7, (y1 + 1) * SS - s)], fill=self.c.fade(self.T["muted"], a))

    def note(self, x, y, lane):
        self.c.text(x, y, outputs(lane)[2], self.f_small, self.T["body"], self.a_note)


def frame_wide(theme, t):
    W, H = 1056, 600
    c = Canvas(W, H, theme)
    s = Scene(c, t, 1.0)
    ix, iy, iw, ih = 0, 232, 230, 130
    s.input_card(ix, iy, iw, ih)
    model_x, model_w = 270, 150
    feat_x, feat_w = 450, 290
    clf_x, clf_w = 770, 110
    out_x, out_w = 908, 146
    for li, lane in enumerate(LANES):
        top = 20 + li * 192
        mid = top + 92
        s.title(model_x, top, lane)
        s.arrow([(ix + iw, iy + ih / 2), (ix + iw + 16, iy + ih / 2), (ix + iw + 16, mid), (model_x - 4, mid)], 0.6, 0.8)
        s.model_box(model_x, mid - 28, model_w, lane)
        if lane["key"] == "ask":
            s.arrow([(model_x + model_w + 2, mid), (out_x - 4, mid)], 1.9, 2.6)
        else:
            s.arrow([(model_x + model_w + 2, mid), (feat_x - 12, mid)], 1.8)
            s.features(lane, feat_x, top + 28, feat_w)
            s.arrow([(feat_x + feat_w + 4, mid), (clf_x - 4, mid)], 4.4)
            s.clf_box(clf_x, mid - 26, clf_w)
            s.arrow([(clf_x + clf_w + 2, mid), (out_x - 4, mid)], 5.1, a=s.a_clf)
        s.out_box(out_x, mid - 26, out_w, lane)
        s.note(model_x, top + 166, lane)
    return c.result(OUT_SCALE)


def frame_phone(theme, t):
    W = 400
    c = Canvas(W, 1060, theme)
    s = Scene(c, t, 1.0)
    s.input_card(0, 0, W, 112)
    y = 140
    for lane in LANES:
        s.title(0, y, lane)
        y += 24
        s.model_box(0, y, 170, lane)
        if lane["key"] == "ask":
            s.arrow([(172, y + 28), (W - 166, y + 28)], 1.9, 2.6)
            s.out_box(W - 160, y, 160, lane)
            y += 64
        else:
            y += 70
            y += s.features(lane, 0, y, W) + 8
            s.clf_box(0, y, 150)
            s.arrow([(152, y + 26), (W - 166, y + 26)], 5.1, a=s.a_clf)
            s.out_box(W - 160, y, 160, lane)
            y += 62
        s.note(0, y, lane)
        y += 40
    img = c.result(OUT_SCALE)
    return img.crop((0, 0, img.width, round((y - 10) * OUT_SCALE)))


def frame(kind, theme, t):
    return frame_wide(theme, t) if kind == "wide" else frame_phone(theme, t)


def render(kind, theme, frame_fn=frame, name="pipelines", length=6.6):
    """Save frame_fn's animation as OUT/<name>-<kind>-<theme>.gif, plus its last frame as a PNG."""
    hold_end = 2.5
    duration = length + hold_end
    n = int(duration * FPS)
    frames = [frame_fn(kind, theme, i / FPS) for i in range(n)]
    palette_src = frames[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    # Quantising shifts the background slightly, which shows as a box on the page. Set the most
    # common palette entry (the background) back to the exact page colour.
    bg = [int(THEMES[theme]["bg"][i:i + 2], 16) for i in (1, 3, 5)]
    # Pillow's palette lookup treats near-identical entries as equal, so every entry within a few
    # steps of the background must become the exact background too.
    pal_rgb = palette_src.getpalette()[:64 * 3]
    for i in range(64):
        if max(abs(pal_rgb[i * 3 + j] - bg[j]) for j in range(3)) <= 8:
            pal_rgb[i * 3:i * 3 + 3] = bg
    palette_src = Image.new("P", (1, 1))
    palette_src.putpalette(pal_rgb + [0, 0, 0] * (256 - 64))
    pal = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in frames]
    durations = [round(1000 / FPS)] * n
    durations[-1] = round(hold_end * 1000)
    keep = [i for i in range(n) if i == 0 or pal[i].tobytes() != pal[i - 1].tobytes()]
    out_frames = [pal[i] for i in keep]
    out_dur = []
    for j, i in enumerate(keep):
        nxt = keep[j + 1] if j + 1 < len(keep) else n
        out_dur.append(sum(durations[i:nxt]))
    OUT.mkdir(parents=True, exist_ok=True)
    gif = OUT / f"{name}-{kind}-{theme}.gif"
    out_frames[0].save(gif, save_all=True, append_images=out_frames[1:], duration=out_dur, loop=0, optimize=True, disposal=1)
    frames[-1].save(OUT / f"{name}-{kind}-{theme}.png", optimize=True)
    print(f"{gif.name}: {len(out_frames)} frames, {gif.stat().st_size / 1024:.0f} KB, {frames[-1].size}")


if __name__ == "__main__":
    for kind in ("wide", "phone"):
        for theme in ("light", "dark"):
            render(kind, theme)
