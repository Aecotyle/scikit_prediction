"""Model definition and prediction bundle.

Chosen model: HistGradientBoostingRegressor on the dollar posted_rate target.
Rationale (see report): it is a histogram-based boosted tree learner with
O(N log N) training per iteration (binning is O(N), each of T iterations is
O(N log N)-ish node splitting over binned features) and O(N) prediction,
handles nonlinear distance/weight effects natively, needs no categorical
encoding beyond the one-hot equipment flags, and supports early stopping.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import ARTIFACTS_DIR

BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.pkl"

MODEL_PARAMS = dict(
    loss="squared_error",
    learning_rate=0.05,
    max_iter=1000,
    max_leaf_nodes=63,
    min_samples_leaf=30,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=40,
    random_state=42,
)


def make_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**MODEL_PARAMS)


def predict_rate(model, X) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float)


def save_bundle(bundle: dict, path: Path = BUNDLE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
