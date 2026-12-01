"""Export one example test image per image dataset for the blog post (all MIT-licensed datasets)."""

import io
import sys
from pathlib import Path

from PIL import Image

import eurosat
import more

SIZE = 160  # CSS pixels; saved at 2x


def save(raw: bytes, path: Path, pixelated: bool):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im = im.resize((SIZE * 2, SIZE * 2), Image.NEAREST if pixelated else Image.LANCZOS)
    if path.suffix == ".jpg":
        im.save(path, quality=82, optimize=True, progressive=True)
    else:
        im.save(path, optimize=True)
    print(path.name, im.size)


def main(out: Path):
    _, eu = eurosat.load()
    save(eu[eu.label == eurosat.NAMES.index("River")].jpeg.iloc[0], out / "example-eurosat-river.png", True)
    specs = {s.name: s for s in more.SPECS}
    _, fa = specs["fashion"].load()
    save(fa[fa.label == list(specs["fashion"].classes).index("Ankle boot")].raw.iloc[0], out / "example-fashion-ankle-boot.png", True)
    _, be = specs["beans"].load()
    save(be[be.label == list(specs["beans"].classes).index("bean_rust")].raw.iloc[0], out / "example-beans-rust.jpg", False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
