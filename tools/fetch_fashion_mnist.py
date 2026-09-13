#!/usr/bin/env python3
"""Fetch Fashion-MNIST for the mlp example, examples/fashion_mnist.

Downloads Zalando Research's original IDX files from the fashion-mnist GitHub
repository at a pinned commit, checks each against its SHA-256, and writes the
two CSVs the example reads - a header row, then a row per picture: its label,
then its 784 pixels, row by row - into data/ (or --out). It downloads nothing
when the CSVs are there already and match their own pinned SHA-256s.

    python tools/fetch_fashion_mnist.py [--out DIR]

Python 3.8 or later, standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import struct
import sys
import urllib.request
from pathlib import Path

COMMIT = "b2617bb6d3ffa2e429640350f613e3291e10b141"
BASE_URL = f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{COMMIT}/data/fashion/"

# The repository's files; their MD5s are the ones its README publishes.
SOURCES = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}

# What the example reads: images, labels, and the CSV's own SHA-256.
OUTPUTS = {
    "fashion-mnist_train.csv": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "9b4c3051424ce1d78ff509d54017e2673b27260ea874c5ae9b364c0c1dc8a1b1"),
    "fashion-mnist_test.csv": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", "a269a18ad7ac639afde1ab2e65f83dd38a4fc321d057cf7039df1e5cff241e91"),
}

REPO = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(name: str) -> bytes:
    """The named source file, downloaded and checked; raises when its digest is not the pinned one."""
    url = BASE_URL + name
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != SOURCES[name]:
        raise RuntimeError(f"{name}: SHA-256 {actual}, expected {SOURCES[name]}")
    return gzip.decompress(data)


def read_idx(data: bytes, dimensions: int, name: str) -> tuple[tuple[int, ...], bytes]:
    """An IDX file of unsigned bytes: its shape and its values."""
    magic = struct.unpack_from(">I", data, 0)[0]
    if magic != 0x800 + dimensions:
        raise RuntimeError(f"{name}: not an IDX file of {dimensions} dimensions of bytes")
    shape = struct.unpack_from(">" + "I" * dimensions, data, 4)
    values = data[4 + 4 * dimensions :]
    count = 1
    for size in shape:
        count *= size
    if len(values) != count:
        raise RuntimeError(f"{name}: {len(values)} values for the shape {shape}")
    return shape, values


def write_csv(path: Path, images: bytes, labels: bytes, pixels: int) -> None:
    text = [str(value) for value in range(256)]
    partial = path.with_name(path.name + ".part")
    with partial.open("w", encoding="ascii", newline="\n") as out:
        out.write("label," + ",".join(f"pixel{i}" for i in range(1, pixels + 1)) + "\n")
        for row, label in enumerate(labels):
            picture = images[row * pixels : (row + 1) * pixels]
            out.write(text[label] + "," + ",".join([text[value] for value in picture]) + "\n")
    os.replace(partial, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "data", help="folder for the CSVs (default: data/)")
    args = parser.parse_args()
    folder: Path = args.out
    folder.mkdir(parents=True, exist_ok=True)

    for csv_name, (images_name, labels_name, expected) in OUTPUTS.items():
        path = folder / csv_name
        if path.is_file() and sha256(path) == expected:
            print(f"{path} is present")
            continue
        shape, images = read_idx(download(images_name), 3, images_name)
        (count,), labels = read_idx(download(labels_name), 1, labels_name)
        if shape[0] != count or max(labels) > 9:
            raise RuntimeError(f"{images_name} and {labels_name} do not describe the same pictures")
        print(f"Writing {path}: {count} pictures of {shape[1]}x{shape[2]}")
        write_csv(path, images, labels, shape[1] * shape[2])
        actual = sha256(path)
        if actual != expected:
            path.unlink()
            raise RuntimeError(f"{csv_name}: SHA-256 {actual}, expected {expected}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError) as error:
        print(f"fetch_fashion_mnist: {error}", file=sys.stderr)
        sys.exit(1)
