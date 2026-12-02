"""Print short test items per class for each text dataset, to pick examples for the post."""

import more
from common import load_sample


def show(name, df, names):
    print(name.upper())
    for c, label in enumerate(names):
        for t in df[(df.label == c) & (df.text.str.len() < 120)].text.head(3):
            print(f"  {label} | {t[:120]!r}")


def main():
    _, civil = load_sample()
    show("civil", civil, ["borderline", "toxic"])
    for spec in more.SPECS:
        if spec.kind == "text":
            show(spec.name, spec.load()[1], list(spec.classes))


if __name__ == "__main__":
    main()
