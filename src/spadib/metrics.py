"""Evaluation summaries on matched spot axes."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.metrics.cluster import contingency_matrix

from .data import positive_int


def _region(region, n):
    mask = np.asarray(region)
    if mask.shape != (n,) or not np.isin(mask, [0, 1]).all() or np.unique(mask).size != 2:
        raise ValueError("region must define two nonempty groups with one binary value per spot")
    return mask.astype(bool)


def regional_fc(scores, region):
    """Inside/outside ratio of means. Missing scores propagate and zero denominators give NaN."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim not in (1, 2):
        raise ValueError("scores needs a vector or a spot-by-feature matrix")
    inside = _region(region, len(scores))
    top = scores[inside].mean(0)
    bottom = scores[~inside].mean(0)
    return np.divide(top, bottom, out=np.full_like(top, np.nan), where=bottom != 0)


def pair_ratio(joint_fc, first_fc, second_fc):
    """Squared joint FC divided by the mean of the two squared single-drug FCs."""
    joint, first, second = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (joint_fc, first_fc, second_fc))
    )
    denom = (first**2 + second**2) / 2
    return np.divide(joint**2, denom, out=np.full_like(joint, np.nan), where=denom > 0)


def spatial_autocorrelation(scores, weights):
    """Return Moran's I and 1 − Geary's C, using the supplied spot graph without self-loops."""
    x = np.asarray(scores, dtype=float)
    w = sparse.csr_matrix(weights, dtype=float, copy=True)
    if x.ndim != 1 or not np.isfinite(x).all() or w.shape != (len(x), len(x)):
        raise ValueError("Provide finite spot scores and a matching spatial weights matrix")
    if not np.isfinite(w.data).all() or (w.data < 0).any():
        raise ValueError("Spatial weights must be finite and nonnegative")
    w.setdiag(0)
    w.eliminate_zeros()
    z = x - x.mean()
    denom = w.sum() * (z @ z)
    if denom == 0:
        return np.nan, np.nan
    i = len(x) * (z @ (w @ z)) / denom
    edges = w.tocoo()
    c = (len(x) - 1) * (edges.data @ (z[edges.row] - z[edges.col]) ** 2) / (2 * denom)
    return float(i), float(1 - c)


def domain_purity(domains, annotations):
    """Fraction of spots matching the majority reference label of each inferred domain."""
    if not len(domains) or len(domains) != len(annotations):
        raise ValueError("Expected equally sized, nonempty domain and annotation vectors")
    table = contingency_matrix(domains, annotations)
    return float(table.max(axis=1).sum() / table.sum())


def discrimination(scores, region):
    """Return ROC-AUC and trapezoidal PRC-AUC, with the supplied region as positive."""
    mask = _region(region, len(scores))
    precision, recall, _ = precision_recall_curve(mask, scores)
    return float(roc_auc_score(mask, scores)), float(auc(recall, precision))


def concordance_index(predicted, reference):
    """Pairwise agreement. Exclude reference ties and count predicted ties as half."""
    p, r = np.asarray(predicted, dtype=float), np.asarray(reference, dtype=float)
    if p.ndim != 1 or p.shape != r.shape or not np.isfinite([p, r]).all():
        raise ValueError("Expected finite, equally sized vectors")
    count = total = 0
    for a, b in zip(p, r, strict=True):
        lower = p[r < b]
        count += np.count_nonzero(lower < a) + 0.5 * np.count_nonzero(lower == a)
        total += len(lower)
    return count / total if total else np.nan


def trajectory_correlations(scores, pseudotime):
    """Per-drug Pearson correlations with a supplied trajectory, excluding missing pairs."""
    x, y = np.asarray(scores, dtype=float), np.asarray(pseudotime, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError("Expected a spot-by-drug matrix and matching pseudotime")
    result = np.full(x.shape[1], np.nan)
    for j, col in enumerate(x.T):
        valid = np.isfinite(col) & np.isfinite(y)
        if valid.sum() >= 2 and np.ptp(col[valid]) > 0 and np.ptp(y[valid]) > 0:
            result[j] = np.corrcoef(col[valid], y[valid])[0, 1]
    return result


@dataclass(frozen=True)
class HCCRanking:
    """Trajectory spot mask, per-drug correlations and ranked drug column indices."""

    trajectory_mask: np.ndarray
    correlations: np.ndarray
    positive: np.ndarray
    negative: np.ndarray


def hcc_trajectory_ranking(
    scores,
    pseudotime,
    *,
    slices,
    tumor_associated,
    trajectory_slices=("HCC-3L", "HCC-3T"),
    per_direction=12,
):
    """Rank drug entries on tumor-associated edge and tumor spots (Note 1.11).

    All inputs use the same spot order. Supply the trajectory and tumor annotations
    explicitly. Pseudotime outside the selected spots is ignored. The two rankings
    start at the strongest positive and strongest negative correlation, respectively.
    Equal correlations preserve input column order. Constant columns cannot rank.
    """
    count = positive_int(per_direction, "per_direction")
    x = np.asarray(scores, dtype=float)
    t = np.asarray(pseudotime, dtype=float)
    labels = np.asarray(slices)
    tumor = np.asarray(tumor_associated)
    pair = np.asarray(trajectory_slices)
    if x.ndim != 2 or any(a.shape != (len(x),) for a in (t, labels, tumor)):
        raise ValueError("Align pseudotime, slice IDs and tumor mask to the spot-by-drug matrix")
    if not np.isin(tumor, [0, 1]).all():
        raise ValueError("tumor_associated must be a binary spot mask")
    if pair.shape != (2,) or pair[0] == pair[1]:
        raise ValueError("Supply two distinct trajectory slice IDs")
    selected = tumor.astype(bool) & np.isin(labels, pair)
    if not np.isin(pair, labels[selected]).all():
        raise ValueError("Both trajectory slices need tumor-associated spots")
    if not np.isfinite(t[selected]).all() or not np.isfinite(x[selected]).all():
        raise ValueError("Selected spots require finite pseudotime and sensitivity scores")
    corr = trajectory_correlations(x[selected], t[selected])
    pos, neg = np.flatnonzero(corr > 0), np.flatnonzero(corr < 0)
    if min(len(pos), len(neg)) < count:
        raise ValueError(f"Need at least {count} positive and {count} negative correlations")
    positive = pos[np.argsort(-corr[pos], kind="stable")[:count]]
    negative = neg[np.argsort(corr[neg], kind="stable")[:count]]
    return HCCRanking(selected, corr, positive, negative)


@dataclass(frozen=True)
class GBMCohort:
    """Spot selections and drug statistics for aligned RNA, ATAC and integrated results."""

    marker_spots: np.ndarray
    mes_region: np.ndarray
    rna_fc: np.ndarray
    atac_fc: np.ndarray
    integrated_fc: np.ndarray
    correlations: np.ndarray
    top_spots: np.ndarray
    top_weights: np.ndarray


def gbm_cohort_metrics(
    integrated_states,
    *,
    mes_column,
    rna,
    atac,
    integrated,
    rna_weight,
    marker_count=200,
    mes_count=400,
):
    """Use the same integrated MES region for all three FCs (Note 1.11, Fig. 5).

    Supply spot-by-state scores, three identically ordered spot-by-drug sensitivity
    matrices and one RNA weight per spot. The MES column is zero-based. Marker spots
    have shape (marker_count, states). Pearson correlations use every spot, with NaN
    for constant columns. Only the weight distributions use each drug's most sensitive
    quarter of spots, ranked by integrated sensitivity. Top spots have shape (n/4,
    drugs), with a final (RNA, ATAC) axis for top_weights. Ties preserve row order.
    """
    marker_count = positive_int(marker_count, "marker_count")
    mes_count = positive_int(mes_count, "mes_count")
    states = np.asarray(integrated_states, dtype=float)
    r, a, joint = (np.asarray(x, dtype=float) for x in (rna, atac, integrated))
    w = np.asarray(rna_weight, dtype=float)
    if states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError("Expected finite integrated spot-by-state scores")
    n, k = states.shape
    if (
        isinstance(mes_column, bool)
        or not isinstance(mes_column, (int, np.integer))
        or not 0 <= mes_column < k
    ):
        raise ValueError("mes_column must index a column of integrated_states")
    if marker_count > n or mes_count >= n:
        raise ValueError("Need enough marker spots and a nonempty MES comparison region")
    if n % 4:
        raise ValueError("The top 25% must be a whole number of spots")
    if joint.ndim != 2 or joint.shape[0] != n or joint.shape[1] == 0:
        raise ValueError("Expected an integrated spot-by-drug matrix aligned to the states")
    if any(x.shape != joint.shape or not np.isfinite(x).all() for x in (r, a, joint)):
        raise ValueError("All three sensitivity matrices must be finite with matching axes")
    if w.shape != (n,) or not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
        raise ValueError("Supply one RNA weight in [0, 1] per spot")

    ranked = np.argsort(-states, axis=0, kind="stable")
    region = np.zeros(n, dtype=bool)
    region[ranked[:mes_count, mes_column]] = True
    corr = np.full(joint.shape[1], np.nan)
    for j, (x, y) in enumerate(zip(r.T, a.T, strict=True)):
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            corr[j] = np.corrcoef(x, y)[0, 1]
    top = np.argsort(-joint, axis=0, kind="stable")[: n // 4]
    return GBMCohort(
        marker_spots=ranked[:marker_count],
        mes_region=region,
        rna_fc=regional_fc(r, region),
        atac_fc=regional_fc(a, region),
        integrated_fc=regional_fc(joint, region),
        correlations=corr,
        top_spots=top,
        top_weights=np.stack((w[top], 1 - w[top]), axis=-1),
    )
