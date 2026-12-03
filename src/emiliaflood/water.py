"""Water / flood classification: two threshold baselines and a weakly supervised classifier.

Weak supervision: labelling pixels by hand is slow, but some pixels are
unambiguous. Very negative MNDWI with green vegetation is land, and strongly
positive MNDWI and NDWI is open water. A gradient-boosted classifier is trained
on those confident pixels only and then decides the ambiguous ones (turbid
or shallow floodwater, flooded crops, wet bare soil) using all bands. The
accuracy reported against the weak labels only says how well the model
reproduces the rules. The real accuracy comes from the independent,
stratified reference sample in ``assess.py``.
"""
from __future__ import annotations

import pandas as pd  # noqa: F401  (type hints)

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .features import otsu


def threshold_map(index: np.ndarray, valid: np.ndarray, thr: float) -> np.ndarray:
    return valid & (index > thr)


def otsu_map(index: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    t = otsu(index[valid])
    return valid & (index > t), t


def weak_labels(ix: dict, valid: np.ndarray, cfg: dict) -> np.ndarray:
    """1 = confident water, 0 = confident land, -1 = unlabelled."""
    w, l_ = cfg["weak_water"], cfg["weak_land"]
    lab = np.full(valid.shape, -1, np.int8)
    lab[valid & (ix["mndwi"] >= w["mndwi_min"]) & (ix["ndwi"] >= w["ndwi_min"])] = 1
    lab[valid & (ix["mndwi"] <= l_["mndwi_max"]) & (ix["ndvi"] >= l_["ndvi_min"])] = 0
    return lab


@dataclass
class ClassifierResult:
    name: str
    features: list[str]
    proba: np.ndarray
    cv_weak_accuracy: float
    cv_weak_accuracy_sd: float
    importances: dict


def train_predict(name: str, feats: dict, valid: np.ndarray, labels: np.ndarray, res_m: float, cfg: dict,
                  human: "pd.DataFrame | None" = None, human_weight: float = 1.0) -> ClassifierResult:
    """Train on weak labels (and optionally hand-labelled points) and predict every valid pixel.

    ``human``: DataFrame with row, col, label (0/1). Each hand label gets
    ``human_weight`` so that ~100 points in the ambiguous zone are not drowned out
    by tens of thousands of easy weak-label pixels.
    """
    rng = np.random.default_rng(cfg["seed"])
    names = list(feats)
    X_all = np.stack([feats[n] for n in names], axis=-1)
    rows, cols = np.indices(valid.shape)
    idx = []
    for c in (0, 1):
        cand = np.flatnonzero((labels == c).ravel())
        idx.append(rng.choice(cand, size=min(cfg["samples_per_class"], len(cand)), replace=False))
    idx = np.concatenate(idx)
    y = labels.ravel()[idx].astype(int)
    w = np.ones(len(idx))
    if human is not None and len(human):
        hidx = np.ravel_multi_index((human["row"].to_numpy(), human["col"].to_numpy()), valid.shape)
        idx = np.concatenate([idx, hidx])
        y = np.concatenate([y, human["label"].to_numpy().astype(int)])
        w = np.concatenate([w, np.full(len(hidx), human_weight)])
    X = X_all.reshape(-1, len(names))[idx]
    block = int(cfg["cv_block_km"] * 1000 / res_m)
    groups = (rows.ravel()[idx] // block) * 10_000 + (cols.ravel()[idx] // block)

    def model():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=cfg["seed"])

    accs = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = model().fit(X[tr], y[tr], sample_weight=w[tr])
        accs.append(float((m.predict(X[te]) == y[te]).mean()))
    m = model().fit(X, y, sample_weight=w)
    proba = np.full(valid.shape, np.nan, "float32")
    flat = X_all.reshape(-1, len(names))
    v = valid.ravel()
    out = np.full(v.shape, np.nan, "float32")
    out[v] = m.predict_proba(flat[v])[:, 1]
    proba = out.reshape(valid.shape)
    # Permutation importance, evaluated where the decision is hard: the hand-labelled
    # points if any, otherwise a random subset (where weak labels are trivially separable).
    from sklearn.inspection import permutation_importance
    if human is not None and len(human):
        sub = np.arange(len(y) - len(human), len(y))
    else:
        sub = rng.choice(len(y), size=min(8000, len(y)), replace=False)
    pi = permutation_importance(m, X[sub], y[sub], n_repeats=10, random_state=cfg["seed"])
    imp = dict(sorted(zip(names, map(float, pi.importances_mean)), key=lambda kv: -kv[1]))
    return ClassifierResult(name, names, proba, float(np.mean(accs)), float(np.std(accs)), imp)
