"""Load Tashkeela and turn it into (context, diacritic) pairs.

The corpus gives each sentence twice: plain (no marks) and fully diacritised. Every mark in
the diacritised string follows exactly one letter, so the task becomes, for each letter of
the plain sentence, "which mark follows it?". Labels are the mark combinations that actually
occur; anything rarer than the kept set is folded into "other".

Alignment is exact for this corpus (the plain text is the diacritised text with the marks
removed), which is asserted per sentence rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

MARKS = "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670\u0653\u0654\u0655"
MARK_TO_LABEL = {
    "": "none",
    "\u064e": "fatha",
    "\u064f": "damma",
    "\u0650": "kasra",
    "\u0652": "sukun",
    "\u064b": "fathatan",
    "\u064c": "dammatan",
    "\u064d": "kasratan",
    "\u0651": "shadda",
    "\u0651\u064e": "shadda_fatha",
    "\u0651\u064f": "shadda_damma",
    "\u0651\u0650": "shadda_kasra",
    "\u0651\u064b": "shadda_fathatan",
    "\u0651\u064c": "shadda_dammatan",
    "\u0651\u064d": "shadda_kasratan",
}
LABELS = ["none", "fatha", "damma", "kasra", "sukun", "fathatan", "dammatan", "kasratan",
          "shadda", "shadda_fatha", "shadda_damma", "shadda_kasra", "other"]
LABEL_TO_ID = {lab: i for i, lab in enumerate(LABELS)}
MARK_FOR_LABEL = {lab: mk for mk, lab in MARK_TO_LABEL.items()}
MARK_FOR_LABEL["other"] = ""


def label_of(marks: str) -> str:
    return MARK_TO_LABEL.get("".join(sorted(marks)), "other")


@dataclass
class Example:
    plain: str
    labels: list[str]


def iter_sentences(split: str, max_chars: int = 400, batch_size: int = 2000):
    """Yield aligned sentences one parquet batch at a time (keeps memory flat)."""
    import pyarrow.parquet as _pq

    pf = _pq.ParquetFile(ROOT / "data" / f"{split}.parquet")
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            plain = row["text"][:max_chars]
            if not plain:
                continue
            diac_full = row["diacratized"]
            count = 0
            j = 0
            while j < len(diac_full) and count < len(plain):
                if diac_full[j] not in MARKS:
                    count += 1
                j += 1
            labels = extract_labels(plain, diac_full[:j])
            if labels is not None:
                yield Example(plain=plain, labels=labels)


def read_sentences(split: str, limit: int | None = None, max_chars: int = 400) -> list[Example]:
    """Up to `limit` aligned sentences (rows that do not align are skipped)."""
    out = []
    for ex in iter_sentences(split, max_chars=max_chars):
        out.append(ex)
        if limit is not None and len(out) >= limit:
            break
    return out


def extract_labels(plain: str, diac: str) -> list[str] | None:
    """One label per character of `plain`, or None if the two strings do not align."""
    labels = []
    i = 0
    for ch in plain:
        if i >= len(diac) or diac[i] != ch:
            return None
        i += 1
        marks = []
        while i < len(diac) and diac[i] in MARKS:
            marks.append(diac[i])
            i += 1
        labels.append(label_of("".join(marks)))
    if i != len(diac):
        return None
    return labels


def strip_marks(text: str) -> str:
    return "".join(ch for ch in text if ch not in MARKS)


def diacritize_with_labels(plain: str, labels: list[str]) -> str:
    """Rebuild a diacritised string from per-character labels (the inverse of the task)."""
    out = []
    for ch, lab in zip(plain, labels):
        out.append(ch)
        if lab != "none":
            out.append(MARK_FOR_LABEL.get(lab, ""))
    return "".join(out)
