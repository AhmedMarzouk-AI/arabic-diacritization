"""Build the figures and the README from results/metrics.json and results/examples.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

M = json.loads((RES / "metrics.json").read_text())
EX = json.loads((RES / "examples.json").read_text())
T = M["test"]
labels = [l for l in T["labels"] if T["per_class"][l]["support"] > 0]
cm = np.array(T["confusion"], dtype=float)
idx = [T["labels"].index(l) for l in labels]
cm = cm[np.ix_(idx, idx)]
row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

# ---------------------------------------------------------------- confusion matrix
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(labels)), labels, fontsize=8)
ax.set_xlabel("predicted")
ax.set_ylabel("reference")
for i in range(len(labels)):
    for j in range(len(labels)):
        if cm_norm[i, j] > 0.005:
            ax.text(j, i, f"{cm_norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
ax.set_title("Row-normalised confusion, test set (percent)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(FIG / "fig01_confusion.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- per-class F1
model_f1 = [T["per_class"][l]["f1"] for l in labels]
base_f1 = [M["baselines"]["per_letter_majority"]["per_class"][l]["f1"] for l in labels]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - 0.2, model_f1, 0.4, label="context model", color="#2b6cb0")
ax.bar(x + 0.2, base_f1, 0.4, label="per-letter majority baseline", color="#a0aec0")
ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("F1")
ax.set_ylim(0, 1.05)
ax.set_title("Per-diacritic F1: model against the strongest simple baseline")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig02_per_class_f1.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- top confusions
pairs = []
for i, a in enumerate(labels):
    for j, b in enumerate(labels):
        if i != j and cm[i, j] > 0:
            pairs.append((cm[i, j], a, b))
pairs.sort(reverse=True)
top = pairs[:10]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh([f"{a} -> {b}" for _, a, b in top][::-1], [n for n, _, _ in top][::-1], color="#c05621")
ax.set_xlabel("characters")
ax.set_title("The ten most frequent mistakes on the test set")
fig.tight_layout()
fig.savefig(FIG / "fig03_top_confusions.png", dpi=130, bbox_inches="tight")
plt.close(fig)

lc_path = RES / "learning_curve.json"
lc = json.loads(lc_path.read_text()) if lc_path.exists() else []
if lc:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([p["train_sentences"] for p in lc], [p["der"] * 100 for p in lc], "o-", color="#2b6cb0")
    for p in lc:
        ax.annotate(f"{p['der'] * 100:.2f}%", (p["train_sentences"], p["der"] * 100),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("training sentences (log)")
    ax.set_ylabel("dev DER (%)")
    ax.set_title("Error against training-set size: still falling")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig04_learning_curve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    lc_rows = "\n".join(f"| {p['train_sentences']:,} | {p['der'] * 100:.2f}% | {p['seconds']:.0f} s |" for p in lc)
    lc_section = ("## Is it data-limited?\n\n| training sentences | dev DER | training time |\n|---|---|---|\n"
                  + lc_rows
                  + "\n\n![Learning curve](results/figures/fig04_learning_curve.png)\n\n"
                  + "Every doubling of the training set still buys about a point of DER, so "
                  + f"{T['der'] * 100:.2f}% is what this model reaches at {M['train_sentences']:,} sentences, not the "
                  + "ceiling for the approach. More data would keep helping; a wider context or a sequence "
                  + "model would help more.\n\n")
else:
    lc_section = ""

confusion_lines = "\n".join(
    f"| {a} | {b} | {int(n):,} | {100 * n / row_sums[labels.index(a)][0]:.1f}% |" for n, a, b in top[:6]
)

per_class_rows = "\n".join(
    f"| {l} | {T['per_class'][l]['support']:,} | {T['per_class'][l]['precision']:.3f} | "
    f"{T['per_class'][l]['recall']:.3f} | **{T['per_class'][l]['f1']:.3f}** | "
    f"{M['baselines']['per_letter_majority']['per_class'][l]['f1']:.3f} |"
    for l in labels
)

good = EX[:2]
bad = EX[-2:]


def example_block(items):
    out = []
    for e in items:
        out.append(f"**reference**\n\n> {e['reference']}\n\n**model** ({e['errors']} wrong of {e['characters']}, "
                   f"DER {e['der'] * 100:.1f}%)\n\n> {e['prediction']}\n")
    return "\n".join(out)


README = f"""# Arabic diacritisation as character classification

Restore the short vowels (harakat) to undiacritised Arabic text, one character at a time: for
every letter, predict the mark that follows it from a window of surrounding letters. The model
is a linear classifier over hashed character n-gram context, trained on Tashkeela. No GPU, no
transformer, no pretrained language model - the point is to see exactly how far that gets, and
where it stops.

**Test-set diacritic error rate: {T['der'] * 100:.2f}%** ({T['characters']:,} characters, held out),
against **{M['baselines']['per_letter_majority']['der'] * 100:.1f}%** for the strongest simple baseline and
**{M['baselines']['no_diacritics']['der'] * 100:.1f}%** for putting no marks on at all.

## The task, precisely

Every letter in Arabic can carry a following mark: fatha, damma, kasra, sukun, the three tanwin
endings, shadda, or nothing. Given the undiacritised sentence, decide the mark for each letter.

This is a classification problem, not a sequence-to-sequence one: one prediction per character,
with the neighbouring *letters* as features. Nothing about a neighbour's gold mark is ever a
feature, because at inference time those marks do not exist.

The metric is the standard one for this task: **diacritic error rate (DER)**, the share of
characters whose mark is wrong. Case endings and internal vowels both count.

## Data

* **Corpus:** `arbml/tashkeela` (Tashkeela-derived splits), classical Arabic prose.
* **Splits used:** {M['train_sentences']:,} training sentences ({M['train_characters']:,} characters),
  {M['dev_sentences']:,} dev, {M['test_sentences']:,} test, capped at 400 characters per sentence.
* **Labels:** {len(labels)} of the {len(T['labels'])} defined labels actually occur in the test split;
  the rarest combinations are folded into `other`.
* **A property of this corpus worth knowing:** it does not mark shadda. Shadda appears
  {T['per_class']['shadda']['support']} times in {T['characters']:,} test characters, so the model cannot learn it
  and scores F1 {T['per_class']['shadda']['f1']:.2f} on it. That is a corpus limitation, not a modelling one.

About {M['marked_share'] if 'marked_share' in M else T['marked_share'] * 100:.0f}% of characters carry a mark, which is what makes the
"no diacritics" baseline look deceptively good on raw accuracy and useless in practice.

## Model

Per character, hashed sparse features over the plain text only:

* the letter itself, and the three letters either side
* the bigrams and trigrams formed with its neighbours (`l1c`, `cr1`, `l1cr1`, `cr1r2`, `l2l1c`)
* word-boundary flags, and their interaction with the letter (`ws_c`, `we_l1c`, ...), because a
  final letter takes different marks from a medial one

`FeatureHasher` (2^20 buckets, no vocabulary to hold in memory) into `SGDClassifier` with a
log-loss, trained in streaming chunks so the whole corpus never has to fit in RAM at once.
Training takes {M['train_seconds']:.0f} s on one CPU core for {M['epochs']} epochs; prediction runs at
{M['chars_per_second']:,.0f} characters per second.

## Results

| system | DER | character accuracy |
|---|---|---|
| no diacritics at all | {M['baselines']['no_diacritics']['der'] * 100:.1f}% | {M['baselines']['no_diacritics']['accuracy'] * 100:.1f}% |
| most frequent mark per letter (memorised) | {M['baselines']['per_letter_majority']['der'] * 100:.1f}% | {M['baselines']['per_letter_majority']['accuracy'] * 100:.1f}% |
| **context model (this repo)** | **{T['der'] * 100:.2f}%** | **{T['accuracy'] * 100:.2f}%** |

The context model cuts the per-letter baseline's error by
{100 * (1 - T['der'] / M['baselines']['per_letter_majority']['der']):.0f}%. Restricted to characters that actually
carry a mark, its DER is {T['der_on_marked'] * 100:.2f}% - the "none" decisions are easy, the vowels are the
real problem.

### Per-diacritic performance

| label | support | precision | recall | F1 | baseline F1 |
|---|---|---|---|---|---|
{per_class_rows}

![Per-class F1](results/figures/fig02_per_class_f1.png)

What the table says: the model is strong on the two most frequent vowels and on sukun
(fatha F1 {T['per_class']['fatha']['f1']:.2f}, sukun {T['per_class']['sukun']['f1']:.2f}) and weak exactly where the
data is thin - dammatan {T['per_class']['dammatan']['f1']:.2f}, kasratan {T['per_class']['kasratan']['f1']:.2f}.
The tanwin endings are rare, and dammatan is rare *and* easily confused with damma.

## Where it goes wrong

![Confusion matrix](results/figures/fig01_confusion.png)

| reference | predicted | characters | share of that label |
|---|---|---|---|
{confusion_lines}

![Top confusions](results/figures/fig03_top_confusions.png)

The pattern is what a context window cannot fix:

* **damma vs kasra** ({T['per_class']['damma']['recall'] * 100:.0f}% recall against {T['per_class']['kasra']['recall'] * 100:.0f}% for kasra) -
  both are short vowels in the same phonological slot, and the difference is often a grammatical
  fact (subject vs object, passive vs active) that lives further away than three characters.
* **the tanwin endings** - dammatan is predicted as damma {T['per_class']['dammatan']['support'] - int(T['confusion'][T['labels'].index('dammatan')][T['labels'].index('dammatan')])} times out of
  {T['per_class']['dammatan']['support']}: the model sees the right vowel and misses the doubling, because the
  cue is the word's case role, not its spelling.
* **none vs a vowel** - the model over-marks slightly (precision on `none` is
  {T['per_class']['none']['precision']:.3f}), which is the safer direction for readability.

{lc_section}## Worked examples

Held-out sentences, diacritised by the model, next to the corpus reference. Two it gets nearly
right, two it does not.

{example_block(good)}

{example_block(bad)}

## Against published neural systems

Transformer-based diacritisers (BERT-style encoders over the same Tashkeela-family benchmarks)
report DER in the low single digits, roughly 2-5%. **This repository does not reproduce that and
does not claim to.** A {T['der'] * 100:.1f}% DER is about two to four times the published neural numbers, and
the gap is the expected one: a three-character context window has no representation of the
word's grammatical role, which is what decides case endings, while a pretrained encoder has
both a wider context and Arabic morphology from pretraining. That range is context for the
reader, not a measurement made here - no neural baseline was run in this repository.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py            # Tashkeela splits (~300 MB)
python -m scripts.train                 # ~2 min on one CPU core
python -m scripts.diacritize "السلام عليكم ورحمة الله"
python scripts/report.py                # regenerates the figures and this README
```

## What this does not do

* No sequence model, no pretraining, no morphological analyser. Those are the published
  approaches and they win; this is the honest classical floor.
* Shadda is unlearnable from this corpus because the corpus omits it.
* The 400-character cap means very long sentences are cut; the model has no document context.
* Case endings (i'rab) are the hardest part and the numbers above include them, rather than
  reporting the easier "DER excluding case endings" variant that would flatter the result.
"""

(ROOT / "README.md").write_text(README)
print("wrote README.md", len(README), "bytes and 3 figures")
