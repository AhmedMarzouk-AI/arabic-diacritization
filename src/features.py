"""Context features for one character.

Only the plain (undiacritised) sentence is used, plus the letter identities around the
current one. No gold mark of a neighbouring character is ever a feature: at inference time
those marks do not exist, and a model that saw them would score far better here than it
could ever do in use.
"""
from __future__ import annotations

BOUNDARY = "^"


def word_flags(plain: str, i: int) -> tuple[bool, bool]:
    prev_ch = plain[i - 1] if i > 0 else " "
    next_ch = plain[i + 1] if i + 1 < len(plain) else " "
    return prev_ch == " ", next_ch == " "


def features(plain: str, i: int) -> list[str]:
    """Sparse feature strings for the character at index i."""
    def at(j):
        return plain[j] if 0 <= j < len(plain) else BOUNDARY

    c, l1, l2, l3 = at(i), at(i - 1), at(i - 2), at(i - 3)
    r1, r2, r3 = at(i + 1), at(i + 2), at(i + 3)
    starts_word, ends_word = word_flags(plain, i)

    feats = [
        f"c={c}",
        f"l1={l1}", f"l2={l2}", f"l3={l3}",
        f"r1={r1}", f"r2={r2}", f"r3={r3}",
        f"l1c={l1}{c}", f"cr1={c}{r1}",
        f"l2l1={l2}{l1}", f"r1r2={r1}{r2}",
        f"l1cr1={l1}{c}{r1}", f"cr1r2={c}{r1}{r2}",
        f"l2l1c={l2}{l1}{c}",
    ]
    if starts_word:
        feats.append(f"ws_c={c}")
        feats.append(f"ws_cr1={c}{r1}")
    if ends_word:
        feats.append(f"we_c={c}")
        feats.append(f"we_l1c={l1}{c}")
        feats.append(f"we_l2l1c={l2}{l1}{c}")
    if not starts_word and not ends_word:
        feats.append(f"mid_c={c}")
    return feats


def sentence_features(plain: str) -> list[list[str]]:
    return [features(plain, i) for i in range(len(plain))]
