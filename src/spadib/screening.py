"""Downstream prioritization helpers for the colorectal and glioblastoma analyses."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .data import positive_int
from .metrics import pair_ratio, regional_fc


@dataclass(frozen=True)
class PairScreen:
    pairs: np.ndarray
    scores: np.ndarray
    single_fc: np.ndarray
    joint_fc: np.ndarray
    ratio: np.ndarray


def screen_pairs(model, sensitivity, masks=None, region=None, *, top_k=50, **kwargs):
    """Select by single-drug FC, reconstruct unordered pairs and rank by Ratio.

    Columns of sensitivity and rows of masks must represent the same drugs.
    For a joint_operator, omit masks and pass region by keyword. Use the same mode.
    """
    top_k = positive_int(top_k, "top_k")
    sensitivity = np.asarray(sensitivity)
    if (
        sensitivity.ndim != 2
        or sensitivity.shape[0] != model.data.n_spots
        or (masks is not None and sensitivity.shape[1] != len(masks))
    ):
        raise ValueError("Sensitivity columns must correspond to the drug masks")
    single = regional_fc(sensitivity, region)
    selected = np.flatnonzero(np.isfinite(single))
    selected = selected[np.argsort(-single[selected], kind="stable")[:top_k]]
    if top_k < 2 or len(selected) != top_k:
        raise ValueError("Select at least two drugs and supply top_k candidates with finite FC")
    scores, pairs = model.joint_sensitivity(masks, pairs=combinations(selected, 2), **kwargs)
    joint = regional_fc(scores, region)
    ratio = pair_ratio(joint, single[pairs[:, 0]], single[pairs[:, 1]])
    order = np.argsort(-ratio, kind="stable")
    return PairScreen(pairs[order], scores[:, order], single, joint[order], ratio[order])


def bbb_evidence(
    *,
    direct=None,
    b3db=(),
    single_component=None,
    molecular_weight=None,
    tpsa=None,
    xlogp=None,
    donors=None,
    charge=None,
):
    """Classify supplied evidence for the manuscript's intact BBB candidate screen.

    Returns 'direct', 'b3db', 'descriptors', 'excluded' or 'insufficient'.
    Direct evidence is a curated 'positive', 'negative' or 'conflicting' assessment.
    B3DB is a sequence of matching 'positive' or 'negative' records.
    """
    if direct is not None:
        if direct not in ("positive", "negative", "conflicting"):
            raise ValueError("Invalid direct assessment")
        return "direct" if direct == "positive" else "excluded"
    records = set(b3db)
    if records:
        if not records <= {"positive", "negative"}:
            raise ValueError("Invalid B3DB annotation")
        return "b3db" if records == {"positive"} else "excluded"
    properties = [molecular_weight, tpsa, xlogp, donors, charge]
    if not single_component or None in properties or not np.isfinite(properties).all():
        return "insufficient"
    accepted = (
        0 < molecular_weight <= 450
        and 0 <= tpsa <= 90
        and 1 <= xlogp <= 5
        and 0 <= donors <= 2
        and charge == 0
    )
    return "descriptors" if accepted else "excluded"
