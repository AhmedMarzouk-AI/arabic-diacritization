# Arabic diacritisation as character classification

Restore the short vowels (harakat) to undiacritised Arabic text, one character at a time: for
every letter, predict the mark that follows it from a window of surrounding letters. The model
is a linear classifier over hashed character n-gram context, trained on Tashkeela. No GPU, no
transformer, no pretrained language model - the point is to see exactly how far that gets, and
where it stops.

**Test-set diacritic error rate: 9.75%** (295,636 characters, held out),
against **35.9%** for the strongest simple baseline and
**63.1%** for putting no marks on at all.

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
* **Splits used:** 12,000 training sentences (3,549,662 characters),
  1,000 dev, 1,000 test, capped at 400 characters per sentence.
* **Labels:** 9 of the 13 defined labels actually occur in the test split;
  the rarest combinations are folded into `other`.
* **A property of this corpus worth knowing:** it does not mark shadda. Shadda appears
  310 times in 295,636 test characters, so the model cannot learn it
  and scores F1 0.05 on it. That is a corpus limitation, not a modelling one.

About 63% of characters carry a mark, which is what makes the
"no diacritics" baseline look deceptively good on raw accuracy and useless in practice.

## Model

Per character, hashed sparse features over the plain text only:

* the letter itself, and the three letters either side
* the bigrams and trigrams formed with its neighbours (`l1c`, `cr1`, `l1cr1`, `cr1r2`, `l2l1c`)
* word-boundary flags, and their interaction with the letter (`ws_c`, `we_l1c`, ...), because a
  final letter takes different marks from a medial one

`FeatureHasher` (2^20 buckets, no vocabulary to hold in memory) into `SGDClassifier` with a
log-loss, trained in streaming chunks so the whole corpus never has to fit in RAM at once.
Training takes 70 s on one CPU core for 2 epochs; prediction runs at
26,359 characters per second.

## Results

| system | DER | character accuracy |
|---|---|---|
| no diacritics at all | 63.1% | 36.9% |
| most frequent mark per letter (memorised) | 35.9% | 64.0% |
| **context model (this repo)** | **9.75%** | **90.25%** |

The context model cuts the per-letter baseline's error by
73%. Restricted to characters that actually
carry a mark, its DER is 14.82% - the "none" decisions are easy, the vowels are the
real problem.

### Per-diacritic performance

| label | support | precision | recall | F1 | baseline F1 |
|---|---|---|---|---|---|
| none | 108,975 | 0.991 | 0.989 | **0.990** | 0.911 |
| fatha | 88,523 | 0.919 | 0.914 | **0.917** | 0.632 |
| damma | 22,739 | 0.787 | 0.665 | **0.721** | 0.294 |
| kasra | 37,381 | 0.803 | 0.810 | **0.807** | 0.239 |
| sukun | 32,366 | 0.944 | 0.946 | **0.945** | 0.000 |
| fathatan | 1,687 | 0.913 | 0.731 | **0.812** | 0.000 |
| dammatan | 1,442 | 0.601 | 0.147 | **0.236** | 0.000 |
| kasratan | 2,213 | 0.631 | 0.267 | **0.375** | 0.000 |
| shadda | 310 | 0.571 | 0.026 | **0.049** | 0.000 |

![Per-class F1](results/figures/fig02_per_class_f1.png)

What the table says: the model is strong on the two most frequent vowels and on sukun
(fatha F1 0.92, sukun 0.95) and weak exactly where the
data is thin - dammatan 0.24, kasratan 0.38.
The tanwin endings are rare, and dammatan is rare *and* easily confused with damma.

## Where it goes wrong

![Confusion matrix](results/figures/fig01_confusion.png)

| reference | predicted | characters | share of that label |
|---|---|---|---|
| damma | kasra | 3,136 | 14.7% |
| fatha | kasra | 2,895 | 3.3% |
| damma | fatha | 2,672 | 12.5% |
| kasra | fatha | 2,510 | 7.1% |
| kasra | damma | 1,983 | 5.6% |
| fatha | damma | 1,636 | 1.9% |

![Top confusions](results/figures/fig03_top_confusions.png)

The pattern is what a context window cannot fix:

* **damma vs kasra** (67% recall against 81% for kasra) -
  both are short vowels in the same phonological slot, and the difference is often a grammatical
  fact (subject vs object, passive vs active) that lives further away than three characters.
* **the tanwin endings** - dammatan is predicted as damma 1230 times out of
  1442: the model sees the right vowel and misses the doubling, because the
  cue is the word's case role, not its spelling.
* **none vs a vowel** - the model over-marks slightly (precision on `none` is
  0.991), which is the safer direction for readability.

## Is it data-limited?

| training sentences | dev DER | training time |
|---|---|---|
| 3,000 | 11.48% | 17 s |
| 6,000 | 10.64% | 34 s |
| 12,000 | 9.70% | 70 s |

![Learning curve](results/figures/fig04_learning_curve.png)

Every doubling of the training set still buys about a point of DER, so 9.75% is what this model reaches at 12,000 sentences, not the ceiling for the approach. More data would keep helping; a wider context or a sequence model would help more.

## Worked examples

Held-out sentences, diacritised by the model, next to the corpus reference. Two it gets nearly
right, two it does not.

**reference**

> دِي الَذِينَ يَسْكُنُونَ الْبَصْرَةَ فَالْغَلَةُ لِسَاكِنِي الْبَصْرَةِ دُونَ غَيْرِهِمْ وَيُعْتَبَرُ سَاكِنُو الْبَصْرَةِ يَوْمَ وُجُودِ الْغَلَةِ كَذَا فِي فَتَاوَى قَاضِي خَانْ وَالْحَاصِلُ أَنَ الِاسْتِحْقَاقَ إذَا كَانَ ثَابِتًا بِصِفَةٍ لَا تَزُولُ أَوْ تَزُولُ وَلَكِنَهَا لَا تَعُودُ بَعْدَ الزَوَالِ يُعْتَبَرُ فِي الِاسْتِحْقَاقِ قِيَامُ تِلْكَ الصِفَةِ وَقْتَ الْوَقْفِ وَإِذَا كَانَ الِاسْتِحْقَاقُ ثَابِتًا بِصِفَةٍ تَزُولُ وَتَعُودُ بَعْدَ الزَوَالِ يُعْتَبَرُ فِي الِاسْتِحْقَاقِ قِيَا

**model** (13 wrong of 311, DER 4.2%)

> دِي الَذِينِّ يَسْكُنُونَ الْبَصْرَةِ فَالْغَلَةِ لِسَاكِنِي الْبَصْرَةِ دُونَ غَيْرِهِمْ وَيُعْتَبَرُ سَاكِنُوِ الْبَصْرَةِ يَوْمَ وُجُودِ الْغَلَةِ كَذَا فِي فَتَاوَى قَاضِي خَانِ وَالْحَاصِلُ أَنَ الِاسْتِحْقَاقِ إذَا كَانَ ثَابِتًا بِصِفَةِ لَا تَزُول أَوْ تَزُولُ وَلَكِنَهَا لَا تَعُودُ بَعْدَ الزَوَالِ يُعْتَبَرُ فِي الِاسْتِحْقَاقِ قِيَام تِلْكَ الصِفَةِ وَقْتِ الْوَقْفِ وَإِذَا كَانَ الِاسْتِحْقَاقِ ثَابِتًا بِصِفَةِّ تَزُولَّ وَتَعُودُ بَعْدَ الزَوَالِ يُعْتَبَرُ فِي الِاسْتِحْقَاقِ قِيَا

**reference**

> مْ يَكُنْ لَهُ ذَلِكَ لِأَنَا إنْ أَبْطَلْنَا الْوَصِيَةَ وَالْهِبَةَ فَلَا بُدَ مِنْ أَنْ نَجْعَلَهُ مِيرَاثًا عَنْهُ وَإِذَا صَارَ مِيرَاثًا كَانَ الْأَقْرَبُ الَذِي جَاءَ مِنْ دَارِ الْحَرْبِ أَوْلَى بِهِ كَمَا لَوْ لَمْ تُوجَدْ الْهِبَةُ وَالْوَصِيَةُ أَصْلًا فَبِاعْتِبَارِ هَذَا الْمَالِ يَكُونُ هَذَا إبْطَالَ هِبَتِهِ لِحَقِ وَارِثِهِ الَذِي فِي دَارِ الْحَرْبِ عِنْدَ مَوْتِهِ وَذَلِكَ لَا يَجُوزُ مِنْ حَاشِيَةِ هَذِهِ الْمَسْأَلَةِ إلَى مَسْأَلَةٍ فِي بَابِ مَتَى يَصِيرُ الْحَرْب

**model** (13 wrong of 304, DER 4.3%)

> مْ يَكُنْ لَهُ ذَلِكَ لِأَنَا إنْ أَبْطَلَنَا الْوَصِيَةِ وَالْهِبَةِ فَلَا بُدَ مِنْ أَنَ نَجْعَلَهُ مِيرَاثًا عَنْهُ وَإِذَا صَارَ مِيرَاثًا كَانَ الْأَقْرَبُ الَذِي جَاءَ مِنْ دَارِ الْحَرْبِ أَوْلَى بِهِ كَمَا لَوْ لَمْ تُوجَدَ الْهِبَةِ وَالْوَصِيَةَّ أَصْلًا فَبَاعْتِبَارِ هَذَا الْمَالِ يَكُونُ هَذَا إبْطَالَ هَبَتُّهِ لِحَقِ وَارِثِهُ الَذِي فِي دَارِ الْحَرْبِ عِنْدَ مَوْتِهِ وَذَلِكَ لَا يَجُوزُ مِنْ حَاشِيَةِ هَذِهِ الْمَسْأَلَةِّ إلَى مَسْأَلَةِّ فِي بَابِ مَتَى يَصِيرُ الْحَرْب


**reference**

>  عَلَيْهِ قَالَ وَظَاهِرُ مَا ذَكَرَهُ الْأَكْثَرُ مِنْ الْوُجُوبِ وَاقْتِصَارِهِمْ عَلَى مَا سَبَقَ مِنْ الْمَانِعِ أَنَ هَذَا لَا يَمْنَعُ وُجُوبَ زَكَاةِ الْفِطْرِ وَوَجَهَ احْتِمَالًا أَنَ الْكُتُبَ تَمْنَعُ بِخِلَافِ الْحُلِيِ لِلُبْسٍ لِلْحَاجَةِ إلَى الْعِلْمِ وَتَحْصِيلِهِ قَالَ وَلِهَذَا ذَكَرَ الشَيْخُ يَعْنِي بِهِ الْمُصَنِفَ أَنَ الْكُتُبَ تَمْنَعُ فِي الْحَجِ وَالْكَفَارَةِ وَلَمْ يَذْكُرْ الْحُلِيَ فَهَذِهِ ثَلَاثَةُ أَقْوَالٍ الْمَنْعُ وَعَدَمُهُ وَالْم

**model** (21 wrong of 286, DER 7.3%)

>  عَلَيْهِ قَالَ وَظَاهِرُ مَا ذَكَرَهُ الْأَكْثَرَ مِنْ الْوُجُوبِ وَاقْتِصَارَّهِمْ عَلَى مَا سَبَقَ مِنْ الْمَانِعَّ أَنَ هَذَا لَا يَمْنَعُ وُجُوبِ زَكَاةِ الْفِطْرِ وَوَجْهُ احْتِمَالًا أَنَ الْكُتُبَ تَمْنَعُ بِخِلَافِ الْحَلِيِ لِلْبَسِ لِلْحَاجَةِ إلَى الْعِلْمِ وَتَحْصِيلُهُ قَالَ وَلِهَذَا ذَكَرَ الشَيْخُ يَعْنِي بِهِ الْمُصَنِفِ أَنَ الْكُتُبَ تَمْنَعُ فِي الْحَجِ وَالْكَفَارَةُّ وَلَمْ يَذْكُرَ الْحَلِيَّ فَهَذِهِ ثَلَاثَةَّ أَقْوَالِ الْمَنْعِ وَعَدَمِهُ وَالْم

**reference**

> حِمَهُمَا اللَهُ تَعَالَى وَعَنْ هَذَا قَالُوا فِيمَا سِوَى الْخَمْرِ مِنْ الْأَشْرِبَةِ الثَلَاثَةِ الْمُحَرَمَةِ عِنْدَ أَئِمَتِنَا أَجْمَعَ وَعِنْدَ عَامَةِ الْعُلَمَاءِ أَنَ حُرْمَةَ هَذِهِ الْأَشْرِبَةِ دُونَ حُرْمَةِ الْخَمْرِ حَتَى لَا يَكْفُرَ مُسْتَحِلُهَا وَيَكْفُرُ مُسْتَحِلُ الْخَمْرِ لِأَنَ حُرْمَتَهَا اجْتِهَادِيَةٌ وَحُرْمَةَ الْخَمْرِ قَطْعِيَةٌ كَمَا مَرَ مِنْ قَبْلُ فِي الْكِتَابِ مَعَ أَنَ اجْتِهَادَ الْإِبَاحَةِ فِيهَا إنَمَا وَقَعَ مِنْ نَحْوِ الْأَوْزَاعِيِ وَشَرِيكٍ 

**model** (22 wrong of 299, DER 7.4%)

> حِمَهُمَا اللَهُ تَعَالَى وَعَنْ هَذَا قَالُوا فِيمَا سِوَى الْخَمْرِ مِنْ الْأَشْرَبَةِ الثَلَاثَةِ الْمُحْرِمَةَ عِنْدَ أَئِمَتِنَا أَجْمَع وَعِنْدَ عَامَةِ الْعِلْمَاءِ أَنَ حُرْمَة هَذِهِ الْأَشْرَبَةِ دُونَ حُرْمَةِ الْخَمْرِ حَتَى لَا يَكْفِرُ مُسْتَحِلُهَا وَيَكْفِرُ مُسْتَحِلُ الْخَمْرِ لِأَنَ حَرْمَتِهَا اجْتِهَادِيَةِ وَحَرْمَةِ الْخَمْرِ قَطْعِيَةِ كَمَا مَرَ مِنْ قَبْلَ فِي الْكِتَابِ مَعَ أَنَ اجْتِهَادِ الْإِبَاحَةِ فِيهَا إنَمَا وَقَعَ مِنْ نَحْوِ الْأَوْزَاعِي وَشَرِيكِّ 


## Against published neural systems

Transformer-based diacritisers (BERT-style encoders over the same Tashkeela-family benchmarks)
report DER in the low single digits, roughly 2-5%. **This repository does not reproduce that and
does not claim to.** A 9.8% DER is about two to four times the published neural numbers, and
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
