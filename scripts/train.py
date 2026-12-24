"""Train the character-level diacritiser and report test metrics.

    python -m scripts.train --train-sentences 40000 --epochs 4

Writes models/diacritizer.pkl, results/metrics.json and results/examples.json.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.data import LABEL_TO_ID, LABELS, diacritize_with_labels, read_sentences
from src.model import Diacritizer

ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, examples, gold_labels):
    """Per-character predictions, flattened, plus the sentences for the examples file."""
    preds = []
    for ex in examples:
        preds.extend(model.predict_labels(ex.plain))
    gold = [lab for labels in gold_labels for lab in labels]
    return preds, gold


def metrics_from(gold, pred):
    n = len(gold)
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    labels = [l for l in LABELS if l in set(gold) or l in set(pred)]
    per_class = {}
    for lab in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, pred) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                          "f1": round(f1, 4), "support": tp + fn}
    # confusion matrix over the labels that appear
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        cm[idx[g]][idx[p]] += 1
    marked = [(g, p) for g, p in zip(gold, pred) if g != "none"]
    marked_correct = sum(1 for g, p in marked if g == p)
    return {
        "characters": n,
        "der": round(1 - correct / n, 4),
        "accuracy": round(correct / n, 4),
        "der_on_marked": round(1 - marked_correct / max(1, len(marked)), 4),
        "marked_share": round(len(marked) / n, 4),
        "per_class": per_class,
        "labels": labels,
        "confusion": cm,
    }


def baselines(train_examples, test_examples, test_gold):
    """Two references a context model has to beat."""
    flat_gold = [lab for labels in test_gold for lab in labels]
    # 1. never put a mark anywhere
    all_none = ["none"] * len(flat_gold)
    # 2. most frequent mark for each letter, memorised from the training split
    per_letter = {}
    counts = {}
    for ex in train_examples:
        for ch, lab in zip(ex.plain, ex.labels):
            counts.setdefault(ch, Counter())[lab] += 1
    for ch, cnt in counts.items():
        per_letter[ch] = cnt.most_common(1)[0][0]
    majority = []
    for ex in test_examples:
        for ch in ex.plain:
            majority.append(per_letter.get(ch, "none"))
    return {
        "no_diacritics": metrics_from(flat_gold, all_none),
        "per_letter_majority": metrics_from(flat_gold, majority),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sentences", type=int, default=40000)
    ap.add_argument("--dev-sentences", type=int, default=4000)
    ap.add_argument("--test-sentences", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1e-7)
    args = ap.parse_args()

    t0 = time.time()
    train = read_sentences("train0", limit=args.train_sentences)
    dev = read_sentences("dev", limit=args.dev_sentences)
    test = read_sentences("test", limit=args.test_sentences)
    print(f"loaded train={len(train)} dev={len(dev)} test={len(test)} in {time.time() - t0:.1f}s")
    print(f"training characters: {sum(len(e.plain) for e in train):,}")

    model = Diacritizer(alpha=args.alpha, epochs=args.epochs)
    t0 = time.time()
    for epoch in range(args.epochs):
        for start in range(0, len(train), 2000):
            chunk = train[start:start + 2000]
            model.fit_chunk([e.plain for e in chunk], [e.labels for e in chunk])
        print(f"  epoch {epoch + 1}/{args.epochs} done at {time.time() - t0:.0f}s")
    train_seconds = time.time() - t0
    print(f"trained in {train_seconds:.1f}s")

    dev_pred, dev_gold = evaluate(model, dev, [e.labels for e in dev])
    dev_metrics = metrics_from(dev_gold, dev_pred)
    print(f"dev DER {dev_metrics['der']:.4f}  accuracy {dev_metrics['accuracy']:.4f}")

    t0 = time.time()
    test_pred, test_gold = evaluate(model, test, [e.labels for e in test])
    predict_seconds = time.time() - t0
    test_metrics = metrics_from(test_gold, test_pred)
    base = baselines(train, test, [e.labels for e in test])
    print(f"test DER {test_metrics['der']:.4f}  accuracy {test_metrics['accuracy']:.4f}  "
          f"({len(test_gold):,} characters, {predict_seconds:.1f}s)")

    # worked examples: correct and incorrect diacritisation of held-out sentences
    examples = []
    offset = 0
    for ex in test[:200]:
        n = len(ex.plain)
        pred = test_pred[offset:offset + n]
        offset += n
        gold_text = diacritize_with_labels(ex.plain, ex.labels)
        pred_text = diacritize_with_labels(ex.plain, pred)
        errors = sum(1 for g, p in zip(ex.labels, pred) if g != p)
        examples.append({
            "plain": ex.plain,
            "reference": gold_text,
            "prediction": pred_text,
            "characters": n,
            "errors": errors,
            "der": round(errors / n, 4),
        })
    examples.sort(key=lambda e: e["der"])

    results = {
        "train_sentences": len(train),
        "dev_sentences": len(dev),
        "test_sentences": len(test),
        "train_characters": sum(len(e.plain) for e in train),
        "test_characters": len(test_gold),
        "epochs": args.epochs,
        "alpha": args.alpha,
        "train_seconds": round(train_seconds, 1),
        "predict_seconds": round(predict_seconds, 1),
        "chars_per_second": round(len(test_gold) / predict_seconds, 0),
        "dev": dev_metrics,
        "test": test_metrics,
        "baselines": base,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2))
    (ROOT / "results" / "examples.json").write_text(json.dumps(examples[:40], ensure_ascii=False, indent=2))
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "diacritizer.pkl", "wb") as fh:
        pickle.dump(model, fh)
    print("wrote results/metrics.json, results/examples.json, models/diacritizer.pkl")


if __name__ == "__main__":
    main()
