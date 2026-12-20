"""Validation for the ordered spot, assay and reference axes."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _matrix(value, name):
    x = np.array(value, dtype=np.float32, order="C", copy=True)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError(f"{name} needs a nonempty, finite 2-D matrix")
    return x


def _indices(source, target, name):
    source, target = list(source), list(target)
    lookup = {x: i for i, x in enumerate(source)}
    if len(lookup) != len(source) or len(set(target)) != len(target):
        raise ValueError(f"Duplicate {name} identifiers")
    try:
        return [lookup[x] for x in target]
    except KeyError as exc:
        raise ValueError(f"Missing {name} identifier {exc.args[0]!r}") from exc


def atac_gene_scores(peaks, peak_to_gene):
    """Project spot-by-peak values with a supplied peak-by-gene assignment.

    The annotation, peak order and normalization are experiment inputs. Supply
    comparable normalized gene scores to align_atac before paired inference.
    """
    x = (
        sparse.csr_matrix(peaks, dtype=np.float32)
        if sparse.issparse(peaks)
        else _matrix(peaks, "peaks")
    )
    w = (
        sparse.csr_matrix(peak_to_gene, dtype=np.float32)
        if sparse.issparse(peak_to_gene)
        else _matrix(peak_to_gene, "peak_to_gene")
    )
    if x.shape[1] != w.shape[0]:
        raise ValueError("Peak columns must match peak_to_gene rows in the same order")
    for array in (x, w):
        if sparse.issparse(array) and (not min(array.shape) or not np.isfinite(array.data).all()):
            raise ValueError("Peak inputs must be finite and nonempty")
    scores = x @ w
    return _matrix(scores.toarray() if sparse.issparse(scores) else scores, "ATAC gene scores")


def align_atac(scores, *, atac_spots, atac_genes, rna_spots, rna_genes):
    """Select and reorder ATAC gene scores to the requested RNA barcode and gene axes."""
    scores = _matrix(scores, "scores")
    if scores.shape != (len(atac_spots), len(atac_genes)):
        raise ValueError("ATAC identifiers do not match the gene score matrix")
    rows = _indices(atac_spots, rna_spots, "spot")
    columns = _indices(atac_genes, rna_genes, "gene")
    return scores[np.ix_(rows, columns)]


@dataclass(frozen=True)
class SpatialData:
    """Preprocessed molecular inputs. All tissue arrays share the RNA row order.

    Cell lines and single cells may each have their own molecular feature axis.
    Optional links are rows of (spot index, spot index, positive edge weight).
    """

    rna: ArrayLike
    coords: ArrayLike
    cell_lines: ArrayLike
    single_cells: ArrayLike
    slices: ArrayLike | None = None
    atac: ArrayLike | None = None
    links: ArrayLike | None = None

    def __post_init__(self):
        for name in ("rna", "coords", "cell_lines", "single_cells", "atac"):
            if name != "atac" or self.atac is not None:
                object.__setattr__(self, name, _matrix(getattr(self, name), name))
        if self.coords.shape[0] != self.n_spots:
            raise ValueError("coords and rna need the same number of spots")
        if self.atac is not None and self.atac.shape != self.rna.shape:
            raise ValueError("atac must match the RNA spot and gene axes")
        slices = np.zeros(self.n_spots, dtype=int) if self.slices is None else np.array(self.slices)
        if slices.shape != (self.n_spots,) or any(x is None or x != x for x in slices):
            raise ValueError("slices needs one nonmissing identifier per spot")
        object.__setattr__(self, "slices", slices.astype(str))
        if self.links is not None:
            links = np.array(self.links, dtype=np.float64, copy=True)
            if links.ndim != 2 or links.shape[1] != 3 or not np.isfinite(links).all():
                raise ValueError("links needs a finite (edges, 3) array")
            endpoints = links[:, :2].astype(np.int64)
            if (
                (endpoints != links[:, :2]).any()
                or (endpoints < 0).any()
                or (endpoints >= self.n_spots).any()
            ):
                raise ValueError("links must use valid zero-based integer spot indices")
            if (links[:, 2] <= 0).any() or (
                self.slices[endpoints[:, 0]] == self.slices[endpoints[:, 1]]
            ).any():
                raise ValueError("links must have positive weights and connect different slices")
            object.__setattr__(self, "links", links)
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    @property
    def n_spots(self):
        return len(self.rna)

    @property
    def paired(self):
        return self.atac is not None


@dataclass(frozen=True)
class Config:
    """Implementation defaults for a normalized molecular matrix and terminal time 1."""

    width: int = 64
    latent_dim: int = 16
    heads: int = 4
    neighbors: int = 6
    cross_neighbors: int = 1
    kappa_intra: float = 0.1
    kappa_inter: float = 0.1
    kappa_pair: float = 0.1
    diffusion: float = 0.5
    steps: int = 8
    exact_limit: int = 512
    chebyshev_degree: int = 24
    seed: int = 0
    epsilon_w: float = 1e-8
    # S22 defaults to shared spatial coupling unless an assay overrides it.
    kappa_rna: float | None = None
    kappa_atac: float | None = None

    def __post_init__(self):
        for name in ("width", "latent_dim", "heads", "neighbors", "steps", "chebyshev_degree"):
            positive_int(getattr(self, name), name)
        for name in ("cross_neighbors", "exact_limit", "seed"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.seed >= 2**32:
            raise ValueError("seed must be less than 2**32")
        if self.width < 2 or self.width % self.heads:
            raise ValueError("width must be >= 2 and divisible by heads")
        if self.steps < 2:
            raise ValueError("steps must be >= 2 for an interior diffusion time")
        for name in ("kappa_rna", "kappa_atac"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"Invalid {name}")
        for name in (
            "epsilon_w",
            "diffusion",
            "kappa_intra",
            "kappa_inter",
            "kappa_pair",
        ):
            x = getattr(self, name)
            if (
                not np.isfinite(x)
                or x < 0
                or (name in ("diffusion", "epsilon_w") and x == 0)
            ):
                raise ValueError(f"Invalid {name}")
