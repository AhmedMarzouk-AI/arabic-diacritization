"""Diacritise Arabic text from the command line.

    python -m scripts.diacritize "السلام عليكم ورحمة الله"
    echo "كتاب جديد" | python -m scripts.diacritize -

Prints the diacritised text. With --compare it also prints the input's reference if you pass
a diacritised string (marks in the input are stripped first).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from src.data import diacritize_with_labels, strip_marks

ROOT = Path(__file__).resolve().parents[1]


def load_model(path=None):
    path = path or ROOT / "models" / "diacritizer.pkl"
    with open(path, "rb") as fh:
        return pickle.load(fh)


def diacritize(model, text: str) -> str:
    plain = strip_marks(text)
    return diacritize_with_labels(plain, model.predict_labels(plain))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="-", help="sentence, or - to read stdin")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    text = sys.stdin.read() if args.text == "-" else args.text
    text = text.strip()
    if not text:
        raise SystemExit("empty input")

    model = load_model(args.model)
    print(diacritize(model, text))


if __name__ == "__main__":
    main()
