"""ERC extension: inspect the literature's pre-extracted feature pickles safely.

The DialogueRNN / MMGCN / M3Net feature files are pickles downloaded from
third-party links. pickle.load can run arbitrary code, so they are read with
SafeUnpickler: only numpy arrays and plain containers may be rebuilt; any
other class stops the load and is named (then decide whether to allow it).

Prints every pickle under --dir: its top-level structure, the length of each
element, and for dict elements a sample key and the value's type / shape.

Usage:
    python src/erc_lit_inspect.py --dir /mnt/project/perun2601420/erc_data/lit_features
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

ALLOWED = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "list"), ("builtins", "dict"),
    ("builtins", "tuple"), ("builtins", "int"), ("builtins", "float"), ("builtins", "str"),
    ("builtins", "bytearray"), ("_codecs", "encode"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked class {module}.{name} (not in ALLOWED)")


def safe_load(path: Path):
    with open(path, "rb") as f:
        return SafeUnpickler(f, encoding="latin1").load()


def describe(v, depth: int = 0) -> str:
    if isinstance(v, np.ndarray):
        return f"ndarray {v.shape} {v.dtype}"
    if isinstance(v, dict):
        if not v:
            return "dict (empty)"
        k = next(iter(v))
        return f"dict len {len(v)}; e.g. key {k!r} -> {describe(v[k], depth + 1)}"
    if isinstance(v, (list, tuple, set)):
        seq = list(v)
        head = describe(seq[0], depth + 1) if seq and depth < 3 else ""
        return f"{type(v).__name__} len {len(seq)}" + (f"; [0]: {head}" if head else "")
    return f"{type(v).__name__} {v!r}"[:120]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    files = sorted(Path(a.dir).rglob("*.pkl")) + sorted(Path(a.dir).rglob("*.pickle"))
    print(f"{len(files)} pickle files under {a.dir}")
    for p in files:
        print(f"\n== {p.relative_to(a.dir)} ({p.stat().st_size / 1e6:.1f} MB)")
        try:
            obj = safe_load(p)
        except Exception as e:                     # blocked class or another format
            print(f"   NOT LOADED: {type(e).__name__}: {e}")
            continue
        print(f"   top: {describe(obj)}")
        if isinstance(obj, (list, tuple)):
            for i, el in enumerate(obj):
                print(f"   [{i}] {describe(el)}")
        elif isinstance(obj, dict):
            for k in list(obj)[:20]:
                print(f"   [{k!r}] {describe(obj[k])}")


if __name__ == "__main__":
    main()
