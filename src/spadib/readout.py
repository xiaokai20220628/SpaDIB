"""Annotation transfer from nonnegative molecular influences (34–35)."""

from dataclasses import dataclass

import numpy as np


def _influence(x):
    h = np.asarray(x, dtype=float)
    if h.ndim != 2 or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError("Influence must be a finite nonnegative matrix")
    return h


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def drug_sensitivity(influence, responses):
    """Transfer line-by-drug responses oriented so that high means more sensitive.

    Missing measurements are NaN. A spot with no measured support for a drug
    receives NaN, even if it has support for other drugs.
    """
    h = _influence(influence)
    y = np.asarray(responses, dtype=float)
    if y.ndim != 2 or y.shape[0] != h.shape[1] or y.shape[1] == 0 or np.isinf(y).any():
        raise ValueError("responses must be a cell-line by drug matrix with finite values or NaN")
    measured = np.isfinite(y)
    return _ratio(h @ np.where(measured, y, 0.0), h @ measured.astype(float))


def cell_contributions(influence, labels):
    """Apply Eq. 35 to labels or a one-hot reference matrix.

    Label vectors use first-occurrence order. One-hot matrices preserve the
    supplied columns, including unused types, with zero-based column IDs.
    """
    h = _influence(influence)
    labels = np.asarray(labels, dtype=object)
    if labels.ndim == 2:
        y = labels.astype(float)
        if (
            y.shape[0] != h.shape[1]
            or not y.shape[1]
            or not np.isin(y, [0, 1]).all()
            or not (y.sum(axis=1) == 1).all()
        ):
            raise ValueError("Expected a one-hot matrix with one active type per reference cell")
        return _ratio(h @ y, h.sum(axis=1, keepdims=True)), tuple(range(y.shape[1]))
    if labels.shape != (h.shape[1],) or any(x is None or x != x for x in labels):
        raise ValueError("Provide one nonmissing label for each reference cell")
    order = dict.fromkeys(labels)
    encode = {name: i for i, name in enumerate(order)}
    codes = [encode[label] for label in labels]
    y = np.eye(len(order))[codes]
    return _ratio(h @ y, h.sum(axis=1, keepdims=True)), tuple(order)


@dataclass(frozen=True)
class Prediction:
    """Outputs retain the spot ordering in SpatialData."""

    sensitivity: np.ndarray
    contributions: np.ndarray
    cell_types: tuple
    domains: np.ndarray
    embedding: np.ndarray
    line_influence: np.ndarray
    cell_influence: np.ndarray
    modality_weights: np.ndarray | None = None
