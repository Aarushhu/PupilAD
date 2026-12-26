"""Nonlinear models for the Stage 1 rows, all usable with `pupilad.evaluation`.

Each follows the scikit-learn interface (fit, predict_proba), so the shared evaluation code can
clone it and fit it fold by fold, exactly like the logistic regression baseline.

- `gradient_boosting()`: gradient-boosted trees on the per-trial features. Captures interactions
  and thresholds that a linear model cannot; handles missing values itself.
- `TraceBiLSTM`: a small bidirectional LSTM that reads a trial's pupil time course directly,
  instead of summary features (Hochreiter & Schmidhuber, 1997, Neural Comput 9:1735-1780).
- `NormativeIsolationForest`: learns what healthy people look like from the training fold's
  healthy people only and scores everyone else by how unusual they are (Liu, Ting & Zhou, 2008,
  ICDM). This is how a screening tool would be used: a normative reference, not patient labels.

Settings are fixed in advance and not tuned on the results.
"""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from torch import nn

SEED = 0


def gradient_boosting(seed=SEED):
    """Shallow, regularized trees: few people, so the model is kept small."""
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=seed
    )


class NormativeIsolationForest(BaseEstimator, ClassifierMixin):
    """Isolation Forest fitted on label-0 (healthy) rows; positive score = more unusual."""

    def __init__(self, n_estimators=300, seed=SEED):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.fill_ = np.nanmedian(X[y == 0], axis=0)
        self.forest_ = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed)
        self.forest_.fit(self._filled(X[y == 0]))
        self.classes_ = np.array([0, 1])
        return self

    def _filled(self, X):
        return np.where(np.isfinite(X), X, self.fill_)

    def predict_proba(self, X):
        unusual = -self.forest_.score_samples(self._filled(np.asarray(X, dtype=float)))
        p = 1 / (1 + np.exp(-(unusual - 0.5) * 10))  # monotone; only the ranking matters for AUC
        return np.column_stack([1 - p, p])


class _BiLSTM(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden_size, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden_size + 1, 1)

    def forward(self, sequences, lengths, extra):
        packed = nn.utils.rnn.pack_padded_sequence(
            sequences, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.out(torch.cat([hidden[-2], hidden[-1], extra], dim=1)).squeeze(1)


class TraceBiLSTM(BaseEstimator, ClassifierMixin):
    """Binary classifier on variable-length pupil time courses.

    X layout (so it fits the shared evaluation code's 2-D arrays): column 0 is the number of time
    steps, column 1 is an extra per-trial input (the digit load, scaled), and the rest is the
    time course padded at the end. Missing samples (NaN) are set to 0 with a second input channel
    marking them. A fixed number of epochs is used, chosen in advance, so no validation split
    is needed inside the training fold.
    """

    def __init__(self, hidden_size=16, epochs=20, batch_size=64, learning_rate=3e-3,
                 weight_decay=1e-3, seed=SEED):
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

    @staticmethod
    def _tensors(X):
        X = np.asarray(X, dtype=float)
        lengths = X[:, 0].astype(int)
        extra = X[:, 1:2]
        values = X[:, 2:]
        valid = np.isfinite(values)
        sequences = np.stack([np.where(valid, values, 0.0), valid.astype(float)], axis=2)
        return (
            torch.as_tensor(sequences, dtype=torch.float32),
            torch.as_tensor(lengths, dtype=torch.long),
            torch.as_tensor(extra, dtype=torch.float32),
        )

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        sequences, lengths, extra = self._tensors(X)
        self.scale_ = float(sequences[:, :, 0].std()) or 1.0
        sequences[:, :, 0] /= self.scale_
        target = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        positive = float(target.mean())
        weight = torch.tensor((1 - positive) / max(positive, 1e-6))
        self.model_ = _BiLSTM(self.hidden_size)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
        self.model_.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(target))
            for start in range(0, len(order), self.batch_size):
                batch = torch.as_tensor(order[start : start + self.batch_size])
                optimizer.zero_grad()
                logits = self.model_(sequences[batch], lengths[batch], extra[batch])
                loss = loss_function(logits, target[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        sequences, lengths, extra = self._tensors(X)
        sequences[:, :, 0] /= self.scale_
        self.model_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.model_(sequences, lengths, extra)).numpy()
        return np.column_stack([1 - p, p])
