"""Character-level diacritisation model: hashed context features + a linear classifier.

`HashingVectorizer` keeps memory flat regardless of corpus size (no vocabulary to hold), and
`SGDClassifier` with a log-loss gives calibrated-enough class probabilities at a cost that
fits on a CPU. The model is deliberately simple: the point of the comparison in the README is
what a classical context-window classifier can and cannot do.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from src.data import LABELS, LABEL_TO_ID
from src.features import sentence_features


class Diacritizer:
    def __init__(self, n_features: int = 1 << 20, alpha: float = 1e-7, epochs: int = 6, seed: int = 0):
        self.n_features = n_features
        self.hasher = FeatureHasher(n_features=n_features, input_type="string", alternate_sign=False)
        self.clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            max_iter=epochs,
            tol=None,
            average=True,
            random_state=seed,
            n_jobs=1,
        )

    def _matrix(self, sentences):
        rows = []
        for sent in sentences:
            for feats in sentence_features(sent):
                rows.append(feats)
        if not rows:
            raise ValueError("no characters to featurise")
        return self.hasher.transform(rows)

    def fit_chunk(self, sentences, label_lists):
        """One partial_fit over a chunk of sentences (streaming keeps memory flat)."""
        X = self._matrix(sentences)
        y = np.array([LABEL_TO_ID[l] for labels in label_lists for l in labels])
        self.clf.partial_fit(X, y, classes=np.arange(len(LABELS)))
        return self

    def fit(self, sentences, label_lists, chunk_size=2000):
        for start in range(0, len(sentences), chunk_size):
            self.fit_chunk(sentences[start:start + chunk_size], label_lists[start:start + chunk_size])
        return self

    def predict_labels(self, sentence: str) -> list[str]:
        X = self.hasher.transform(sentence_features(sentence))
        pred = self.clf.predict(X)
        return [LABELS[int(p)] for p in pred]

    def predict_proba(self, sentence: str):
        X = self.hasher.transform(sentence_features(sentence))
        return self.clf.predict_proba(X)
