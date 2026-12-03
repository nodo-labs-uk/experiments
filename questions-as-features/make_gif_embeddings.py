"""Animations for the blog post's search and arithmetic sections. Every number is real output,
from results/gif_search.json and results/gif_arith.json (written by gif_embedding_data.py).

1. search: one SciFact claim through the decision model embedding and OpenAI's embedding, to the
   abstract each puts first, with the questions that explain the decision model's match.
2. arithmetic: Paris - France + Japan on eight named questions, and the nearest city.

Writes light and dark versions, in a wide and a phone layout, as GIFs plus a still PNG of the last
frame (for reduced motion). Uses the drawing helpers in make_gif.py.

Usage: python make_gif_embeddings.py OUT_DIR FONT_DIR
"""

import json
from pathlib import Path

from make_gif import SS, Canvas, ease, font, render

SEARCH = json.loads(Path("results/gif_search.json").read_text())
ARITH = json.loads(Path("results/gif_arith.json").read_text())


def short(question: str) -> str:
    """'Is it about breast cancer?' -> 'breast cancer?'"""
    for start in ("Is it about the ", "Is it about ", "Is it associated with the ", "Is it associated with ", "Is ", "Are "):
        if question.startswith(start):
            question = question[len(start):]
            break
    return (question.replace(" involved?", "?").replace(" or retinoic acid", "").replace(" specifically", "")
            .replace("diagnostic tests or biomarkers?", "biomarkers?"))


class Fonts:
    def __init__(self):
        self.title = font(12.5, mono=True)
        self.body = font(14)
        self.box = font(15, weight=600)
        self.small = font(12)
        self.mono = font(11.5, mono=True)
        self.out = font(14, weight=600)


def arrow(c, t, pts, start, dur=0.3, a=1.0):
    """A connector that draws itself from `start` seconds, with a head once complete."""
    prog = ease((t - start) / dur)
    c.line(pts, c.t["muted"], a, 1.5, prog)
    if prog >= 1:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        if y1 == y0:
            c.arrowhead(x1 + 1, y1, c.t["muted"], a)
        else:
            s = 5 * SS
            c.d.polygon([(x1 * SS, (y1 + 1) * SS), (x1 * SS - s * 0.7, (y1 + 1) * SS - s), (x1 * SS + s * 0.7, (y1 + 1) * SS - s)],
                        fill=c.fade(c.t["muted"], a))


# Search

LANES = [
    dict(key="ours", title="Decision model embedding", model="Clef-flash", sub=f"answers {SEARCH['n_questions']} questions",
         top=SEARCH["questions_top"]),
    dict(key="emb", title="OpenAI text-embedding-3-large", model="OpenAI", sub="embedding model", top=SEARCH["openai_top"]),
]


def why_text(lane):
    if lane["key"] == "ours":
        return "Why it matched (claim / abstract):   " + "   ·   ".join(f"{short(w['q'])[:-1]} {w['claim']:.2f} / {w['abstract']:.2f}" for w in SEARCH["why"])
    return f"Why: no way to tell from {SEARCH['openai_dims']:,} numbers"


class SearchScene:
    def __init__(self, c, t):
        self.c, self.T, self.t, self.f = c, c.t, t, Fonts()
        self.a_input = ease(t / 0.6)
        self.a_model = ease((t - 1.3) / 0.5)
        self.p_rep = (t - 1.9) / 2.6
        self.a_search = ease((t - 4.6) / 0.5)
        self.a_out = ease((t - 5.3) / 0.5)
        self.a_note = ease((t - 6.0) / 0.6)

    def input_card(self, x, y, w, h):
        c, T, a = self.c, self.T, self.a_input
        c.box(x, y, w, h, T["line"], fill=T["panel"], a=a)
        c.text(x + 14, y + 12, "One test claim", self.f.title, T["muted"], a)
        c.wrap(x + 14, y + 34, f"“{SEARCH['claim']}”", self.f.body, T["ink"], w - 28, a)

    def title(self, x, y, lane):
        self.c.text(x, y, lane["title"], self.f.title, self.T[lane["key"]], self.a_input)

    def model_box(self, x, y, w, lane, h=56):
        c, T, a = self.c, self.T, self.a_model
        c.box(x, y, w, h, T[lane["key"]], fill=T["bg"], a=a, width=2)
        c.text(x + w / 2, y + 20, lane["model"], self.f.box, T["ink"], a, anchor="mm")
        c.text(x + w / 2, y + 39, lane["sub"], self.f.small, T["muted"], a, anchor="mm")

    def features(self, lane, x, y, w):
        """Draw the lane's embedding; returns its height."""
        c, T, p = self.c, self.T, self.p_rep
        if lane["key"] == "ours":
            row, label_w = 18, 112
            bar_w = w - label_w - 40
            for i, q in enumerate(SEARCH["answers"]):
                a = ease((p - i * 0.11) / 0.3)
                yy = y + i * row
                c.text(x, yy, short(q["q"]), self.f.small, T["body"], a)
                c.rect(x + label_w, yy + 3, bar_w, 9, T["line"], a)
                c.rect(x + label_w, yy + 3, bar_w * q["p"] * a, 9, T["ours"], a)
                c.text(x + label_w + bar_w + 8, yy, f"{q['p']:.2f}", self.f.mono, T["ink"], a)
            more = SEARCH["n_questions"] - len(SEARCH["answers"])
            c.text(x, y + len(SEARCH["answers"]) * row + 2, f"+ {more} more answers", self.f.small, T["muted"], ease((p - 0.75) / 0.25))
            return len(SEARCH["answers"]) * row + 20
        vals, rows = SEARCH["openai_first"], 5
        cols = max(3, min(4, int(w // 54)))
        cw = w / cols
        for i in range(cols * rows):
            a = ease((p - ((i * 7) % (cols * rows)) * 0.03) / 0.2)
            c.text(x + (i % cols) * cw, y + (i // cols) * 20, f"{vals[i]:+.3f}", self.f.mono, T["muted"], a)
        c.text(x, y + rows * 20 + 4, f"… {SEARCH['openai_dims']:,} numbers in all", self.f.small, T["muted"], ease((p - 0.75) / 0.25))
        return rows * 20 + 22

    def search_box(self, x, y, w, h=52):
        c, T, a = self.c, self.T, self.a_search
        c.box(x, y, w, h, T["line"], fill=T["panel"], a=a)
        c.text(x + w / 2, y + h / 2 - 8, "nearest of", self.f.small, T["ink"], a, anchor="mm")
        c.text(x + w / 2, y + h / 2 + 9, "5,183 abstracts", self.f.small, T["ink"], a, anchor="mm")

    def result_card(self, x, y, w, lane):
        """The first result; returns its height."""
        c, T, a = self.c, self.T, self.a_out
        top = lane["top"]
        verdict = "relevant" if top["relevant"] else "not relevant"
        end = c.wrap(x + 12, y + 32, top["title"], self.f.out, T["ink"], w - 24, a=0)  # measure only
        h = end - y + 26
        c.box(x, y, w, h, T[lane["key"]], fill=T["bg"], a=a, width=2)
        c.text(x + 12, y + 10, f"First result · {verdict}", self.f.mono, T["muted"], a)
        c.wrap(x + 12, y + 32, top["title"], self.f.out, T["ink"], w - 24, a)
        c.text(x + 12, y + h - 22, f"similarity {top['similarity']:.2f}", self.f.mono, T["muted"], a)
        return h

    def note(self, x, y, lane, w):
        return self.c.wrap(x, y, why_text(lane), self.f.small, self.T["body"] if lane["key"] == "ours" else self.T["muted"], w, self.a_note)


def search_wide(theme, t):
    W, H = 1056, 500
    c = Canvas(W, H, theme)
    s = SearchScene(c, t)
    ix, iy, iw, ih = 0, 200, 210, 118
    s.input_card(ix, iy, iw, ih)
    model_x, model_w = 240, 140
    feat_x, feat_w = 410, 230
    srch_x, srch_w = 668, 112
    out_x, out_w = 808, 248
    for li, lane in enumerate(LANES):
        top = 20 + li * 262
        mid = top + 92
        s.title(model_x, top, lane)
        arrow(c, t, [(ix + iw, iy + ih / 2), (ix + iw + 14, iy + ih / 2), (ix + iw + 14, mid), (model_x - 4, mid)], 0.6, 0.8)
        s.model_box(model_x, mid - 28, model_w, lane)
        arrow(c, t, [(model_x + model_w + 2, mid), (feat_x - 12, mid)], 1.8)
        s.features(lane, feat_x, top + 34, feat_w)
        arrow(c, t, [(feat_x + feat_w + 4, mid), (srch_x - 4, mid)], 4.4)
        s.search_box(srch_x, mid - 26, srch_w)
        arrow(c, t, [(srch_x + srch_w + 2, mid), (out_x - 4, mid)], 5.1, a=s.a_search)
        s.result_card(out_x, mid - 44, out_w, lane)
        s.note(model_x, top + 196, lane, W - model_x)
    return c.result(1.5)


def search_phone(theme, t):
    W = 400
    c = Canvas(W, 1100, theme)
    s = SearchScene(c, t)
    s.input_card(0, 0, W, 96)
    y = 124
    for lane in LANES:
        s.title(0, y, lane)
        y += 24
        s.model_box(0, y, 170, lane)
        y += 70
        y += s.features(lane, 0, y, W) + 8
        s.search_box(0, y, 130)
        arrow(c, t, [(132, y + 26), (146, y + 26)], 5.1, a=s.a_search)
        y += s.result_card(150, y, W - 150, lane) + 10
        y = s.note(0, y, lane, W) + 24
    img = c.result(1.5)
    return img.crop((0, 0, img.width, round((y - 10) * 1.5)))


def search_frame(kind, theme, t):
    return search_wide(theme, t) if kind == "wide" else search_phone(theme, t)


# Arithmetic

COLUMNS = [("Paris", "Paris", 0.3), ("− France", "France", 1.3), ("+ Japan", "Japan", 2.3), ("= result", "result", 3.4)]


class ArithScene:
    def __init__(self, c, t):
        self.c, self.T, self.t, self.f = c, c.t, t, Fonts()
        nearest = ARITH["nearest"][0]
        self.columns = [*COLUMNS, (f"nearest: {nearest}", nearest, 4.6)]
        self.a_rows = ease(t / 0.5)
        self.a_end = ease((t - 5.8) / 0.6)

    def colour(self, key):
        return self.T["ours"] if key in ("result", ARITH["nearest"][0]) else self.T["muted"]

    def cell(self, x, y, w, value, key, a):
        """One bar with its value. Values outside 0 to 1 (a sum can leave the cube) show as numbers only."""
        c, T = self.c, self.T
        bar_w = w - 44
        grow = ease(a)
        c.rect(x, y + 3, bar_w, 9, T["line"], a)
        c.rect(x, y + 3, bar_w * min(max(value, 0), 1) * grow, 9, self.colour(key), a)
        c.text(x + bar_w + 6, y, f"{value:.2f}".replace("-", "−"), self.f.mono, T["ink"], a)

    def heading(self, x, y, label, a, key):
        self.c.text(x, y, label, self.f.title, self.colour(key) if key in ("result", ARITH["nearest"][0]) else self.T["muted"], a)


def arith_wide(theme, t):
    W, H = 1056, 284
    c = Canvas(W, H, theme)
    s = ArithScene(c, t)
    label_w, col_w, row = 250, 160, 26
    y0 = 30
    for k, (label, key, start) in enumerate(s.columns):
        a = ease((t - start) / 0.6)
        x = label_w + k * col_w
        s.heading(x, 0, label, a, key)
        for i, r in enumerate(ARITH["rows"]):
            s.cell(x, y0 + i * row, col_w - 16, r[key], key, a)
    for i, r in enumerate(ARITH["rows"]):
        c.text(0, y0 + i * row, r["q"], s.f.small, s.T["body"], s.a_rows)
    near = ", ".join(ARITH["nearest"])
    c.text(0, y0 + len(ARITH["rows"]) * row + 18, f"Nearest cities to Paris − France + Japan, over all 64 questions: {near}", s.f.small, s.T["ink"], s.a_end)
    return c.result(1.5)


def arith_phone(theme, t):
    W = 400
    c = Canvas(W, 900, theme)
    s = ArithScene(c, t)
    col_w = W / len(s.columns)
    for k, (label, key, start) in enumerate(s.columns):
        a = ease((t - start) / 0.6)
        lines = label.split(": ") if ": " in label else [label]
        for li, part in enumerate(lines):
            s.heading(k * col_w, li * 16, part, a, key)
    y = 46
    for r in ARITH["rows"]:
        c.text(0, y, r["q"], s.f.small, s.T["body"], s.a_rows)
        y += 20
        for k, (label, key, start) in enumerate(s.columns):
            s.cell(k * col_w, y, col_w - 6, r[key], key, ease((t - start) / 0.6))
        y += 28
    y = c.wrap(0, y + 6, f"Nearest cities to Paris − France + Japan, over all 64 questions: {', '.join(ARITH['nearest'])}", s.f.small, s.T["ink"], W, s.a_end)
    img = c.result(1.5)
    return img.crop((0, 0, img.width, round((y + 6) * 1.5)))


def arith_frame(kind, theme, t):
    return arith_wide(theme, t) if kind == "wide" else arith_phone(theme, t)


if __name__ == "__main__":
    for kind in ("wide", "phone"):
        for theme in ("light", "dark"):
            render(kind, theme, search_frame, "search", 6.6)
            render(kind, theme, arith_frame, "arithmetic", 6.4)
