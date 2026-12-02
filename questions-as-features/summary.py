"""Print every dataset's results in one markdown table, from the saved results files and caches."""

import asyncio
import json
from pathlib import Path

from common import DIRECT_Q, Clef, load_sample

R = Path("results")


def civil_zero_shot() -> str:
    """Clef-flash's direct toxicity question on the Civil Comments test set, cut at 0.5, no training."""
    test = load_sample()[1]
    p = asyncio.run(Clef(None).score(test, [DIRECT_Q]))[:, 0]
    return f"{((p >= 0.5) == test.label.values).mean() * 100:.1f}"


def fmt(d: dict) -> str:
    return " / ".join(f"{v * 100:.1f}" for _, v in sorted(d.items(), key=lambda kv: int(kv[0])))


def main():
    rows = []
    c = json.loads((R / "curve.json").read_text())
    rows.append(("civil", civil_zero_shot(), c["Clef-flash 16 questions + LR"], c["Clef-flash 16 questions + direct + LR"], c["BGE-M3 + LR"], c["TF-IDF + LR"]))
    e = json.loads((R / "eurosat.json").read_text())["results"]
    rows.append(("eurosat", f"{e['Clef-flash 10-way choice, zero-shot']['0'] * 100:.1f}", e["Clef-flash 24 questions + LR"],
                 e["Clef-flash 24 questions + choice + LR"], e["EmbeddingGemma-2 + LR"], e["Colour histogram + LR"]))
    for name, d in json.loads((R / "more.json").read_text()).items():
        r = d["results"]
        emb = "BGE-M3 + LR" if "BGE-M3 + LR" in r else "EmbeddingGemma-2 + LR"
        base = "TF-IDF + LR" if "TF-IDF + LR" in r else "Colour histogram + LR"
        rows.append((name, f"{r['Clef-flash choice, zero-shot']['0'] * 100:.1f}", r["Clef-flash 24 questions + LR"],
                     r["Clef-flash 24 questions + choice + LR"], r[emb], r[base]))
    claude = json.loads((R / "claude.json").read_text()) if (R / "claude.json").exists() else {}
    print("| Dataset (training sizes) | Clef zero-shot | Clef questions + LR | questions + direct + LR | embeddings + LR | simple + LR | best Claude zero-shot |")
    print("|---|---|---|---|---|---|---|")
    for name, zs, q, qc, emb, base in rows:
        sizes = "/".join(sorted(q, key=int))
        best = max(claude.get(name, {}).items(), key=lambda kv: kv[1]["accuracy"], default=None)
        b = f"{best[1]['accuracy'] * 100:.1f} ({best[0].split('-')[1]})" if best else "pending"
        print(f"| {name} ({sizes}) | {zs} | {fmt(q)} | {fmt(qc)} | {fmt(emb)} | {fmt(base)} | {b} |")


if __name__ == "__main__":
    main()
