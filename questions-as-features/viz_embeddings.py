"""Data for the embedding plots in the blog post (all from caches).

Cities: the place questions "rain?" and "hot weather?" plotted as they are, against OpenAI's
embedding of the same names projected to two with PCA. Each city is coloured by the continent
question Clef-flash answers highest.

Civil Comments:

Question embedding: two named dimensions plotted as they are (profanity, personal attack).
BGE-M3: 1,024 unnamed dimensions projected to two with PCA fitted on the training comments.
Also reports logistic regression accuracy with only the two plotted axes and with all dimensions.
Writes a small JS data file that the post's chart script reads (the CSP allows same-origin scripts).
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import analogies
from common import DATA, RESULTS, Clef, embed_all, load_sample

X_Q = "Does the comment use profanity or strong language?"
Y_Q = "Does the comment contain a personal attack or insult?"
N_POINTS = 300
# Continent questions, grouped into four colours.
REGIONS = [("Europe", ["Europe"], "violet"), ("Asia and the Middle East", ["Asia", "Middle East"], "aqua"),
           ("The Americas", ["North America", "South America"], "orange"), ("Africa and Oceania", ["Africa", "Australia or Oceania"], "gray")]
CITY_LABELS = ["Seattle", "Manchester", "London", "Reykjavik", "Moscow", "Dubai", "Marrakesh", "Singapore", "Rio de Janeiro", "Lisbon"]


async def cities() -> dict:
    names = analogies.items()
    questions = await analogies.get_questions()
    X = await Clef(None, dataset="analogy_").score(analogies.frame(names), questions)
    stored = np.load(DATA / "analogy_openai.npz")
    frame = analogies.frame(names)
    keep = [i for i, n in enumerate(names) if n in set(analogies.CAPITALS.values()) | set(analogies.OTHER_CITIES)]
    rx, hy = analogies.find(questions, "rain"), analogies.find(questions, "hot weather")
    groups = [[analogies.find(questions, w) for w in words] for _, words, _ in REGIONS]
    region = [int(np.argmax([max(X[i, j] for j in g) for g in groups])) for i in keep]
    E = np.stack([stored[str(frame.row[i])] for i in keep])
    P = PCA(n_components=2, random_state=0).fit_transform(E)
    classes = [{"name": name, "colour": colour} for name, _, colour in REGIONS]
    q_points = [[round(float(X[i, rx]), 3), round(float(X[i, hy]), 3), r, names[i]] for i, r in zip(keep, region)]
    o_points = [[round(float(P[k, 0]), 3), round(float(P[k, 1]), 3), r, names[i]] for k, (i, r) in enumerate(zip(keep, region))]
    pad = lambda lo, hi: (round(float(lo - (hi - lo) * 0.06), 2), round(float(hi + (hi - lo) * 0.06), 2))
    xs, ys = P[:, 0], P[:, 1]
    (x0, x1), (y0, y1) = pad(xs.min(), xs.max()), pad(ys.min(), ys.max())
    return {
        "city-space": {"x": "P(rain)", "y": "P(hot weather)", "xMin": 0, "xMax": 1, "yMin": 0, "yMax": 1, "step": 0.2,
                       "classes": classes, "points": q_points, "show": CITY_LABELS},
        "city-openai": {"x": "PCA component 1", "y": "PCA component 2", "xMin": x0, "xMax": x1, "yMin": y0, "yMax": y1, "step": 0.1,
                        "classes": classes, "points": o_points, "show": CITY_LABELS},
    }


def acc(Xtr, ytr, Xte, yte) -> float:
    return float((LogisticRegression(max_iter=5000).fit(Xtr, ytr).predict(Xte) == yte).mean())


async def main(out_path: Path):
    train, test = load_sample()
    ytr, yte = train.label.values, test.label.values
    questions = [q["q"] for q in json.loads((RESULTS / "run.json").read_text())["best"]["questions"]]
    clef = Clef(None)
    Qtr, Qte = await clef.score(train, questions), await clef.score(test, questions)
    ix, iy = questions.index(X_Q), questions.index(Y_Q)
    Etr, Ete = await embed_all(None, train), await embed_all(None, test)
    pca = PCA(n_components=2, random_state=0).fit(Etr)
    Ptr, Pte = pca.transform(Etr), pca.transform(Ete)

    stats = {
        "questions_2_axes": acc(Qtr[:, [ix, iy]], ytr, Qte[:, [ix, iy]], yte),
        "questions_all": acc(Qtr, ytr, Qte, yte),
        "questions_dims": len(questions),
        "bge_2_pcs": acc(Ptr, ytr, Pte, yte),
        "bge_all": acc(Etr, ytr, Ete, yte),
        "bge_dims": int(Etr.shape[1]),
        "bge_pca_variance": [round(float(v), 3) for v in pca.explained_variance_ratio_],
    }
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.where(yte == c)[0], N_POINTS // 2, replace=False) for c in (0, 1)])
    rng.shuffle(pick)
    classes = [{"name": "Borderline (not toxic)", "colour": "neg"}, {"name": "Toxic", "colour": "pos"}]
    data = {
        "question-space": {"x": "P(profanity)", "y": "P(personal attack)", "xMin": 0, "xMax": 1, "yMin": 0, "yMax": 1, "step": 0.2,
                           "classes": classes, "points": [[round(float(Qte[i, ix]), 3), round(float(Qte[i, iy]), 3), int(yte[i])] for i in pick]},
        "bge-space": {"x": "PCA component 1", "y": "PCA component 2", "classes": classes,
                      "points": [[round(float(Pte[i, 0]), 3), round(float(Pte[i, 1]), 3), int(yte[i])] for i in pick]},
    }
    for key in ("bge-space",):
        xs = [p[0] for p in data[key]["points"]]
        ys = [p[1] for p in data[key]["points"]]
        pad = lambda lo, hi: (round(lo - (hi - lo) * 0.05, 2), round(hi + (hi - lo) * 0.05, 2))
        data[key]["xMin"], data[key]["xMax"] = pad(min(xs), max(xs))
        data[key]["yMin"], data[key]["yMax"] = pad(min(ys), max(ys))
        data[key]["step"] = 0.1
    data.update(await cities())
    out_path.write_text("// Generated by viz_embeddings.py: points for the embedding plots in the decision models post.\n"
                        f"window.vizData = Object.assign(window.vizData || {{}}, {json.dumps(data, separators=(',', ':'))});\n")
    (RESULTS / "embedding_viz.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
