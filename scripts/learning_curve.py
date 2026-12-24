"""DER against training-set size, to show whether the model is data-limited.

    python -m scripts.learning_curve --sizes 3000 6000

Writes results/learning_curve.json (the 12,000-sentence point comes from results/metrics.json).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.data import read_sentences
from src.model import Diacritizer
from scripts.train import metrics_from

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[3000, 6000])
    ap.add_argument("--dev-sentences", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()

    dev = read_sentences("dev", limit=args.dev_sentences)
    gold = [lab for e in dev for lab in e.labels]
    points = []
    for size in args.sizes:
        train = read_sentences("train0", limit=size)
        model = Diacritizer(epochs=args.epochs)
        t0 = time.time()
        for _ in range(args.epochs):
            for start in range(0, len(train), 2000):
                chunk = train[start:start + 2000]
                model.fit_chunk([e.plain for e in chunk], [e.labels for e in chunk])
        seconds = time.time() - t0
        preds = [lab for e in dev for lab in model.predict_labels(e.plain)]
        m = metrics_from(gold, preds)
        points.append({"train_sentences": len(train), "der": m["der"], "seconds": round(seconds, 1)})
        print(json.dumps(points[-1]))

    out = ROOT / "results" / "learning_curve.json"
    existing = json.loads(out.read_text()) if out.exists() else []
    by_size = {p["train_sentences"]: p for p in existing + points}
    out.write_text(json.dumps([by_size[k] for k in sorted(by_size)], indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
