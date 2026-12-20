"""Fixed tissue graphs for spatial queries and diffusion (Eqs. 3, 9 and S16–S22)."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .data import Config, SpatialData


@dataclass
class TissueGraph:
    position: np.ndarray
    intra: sparse.csr_matrix
    inter: sparse.csr_matrix
    anchor: sparse.csr_matrix
    operator: sparse.csr_matrix


def _adjacency(n, edges):
    if not edges:
        return sparse.csr_matrix((n, n))
    i, j, w = np.asarray(edges).T
    matrix = sparse.csr_matrix((w, (i.astype(int), j.astype(int))), shape=(n, n))
    return matrix.maximum(matrix.T).tocsr()


def _neighbors(x, y, k):
    k = min(k, len(y))
    return cKDTree(y).query(x, k=k)[1].reshape(len(x), k)


def _mutual_indices(a, b, k):
    """Return reciprocal k-NN pairs as row indices into a and b."""
    # Encode (i, j) as i * len(b) + j in both directions, without a dense distance matrix.
    ab = np.arange(len(a))[:, None] * len(b) + _neighbors(a, b, k)
    ba = _neighbors(b, a, k) * len(b) + np.arange(len(b))[:, None]
    return np.divmod(np.intersect1d(ab, ba, assume_unique=True), len(b))


def _mutual_edges(rna, groups, k):
    # Normalized Euclidean distances give the cosine ranking for nonzero profiles.
    norm = np.linalg.norm(rna, axis=1, keepdims=True)
    unit = rna / np.maximum(norm, 1e-12)
    edges = []
    for a, b in combinations(groups, 2):
        a = a[norm[a, 0] > 0]
        b = b[norm[b, 0] > 0]
        if not a.size or not b.size:
            continue
        i, j = _mutual_indices(unit[a], unit[b], k)
        edges.extend(zip(a[i], b[j], np.ones(len(i)), strict=True))
    return edges


def build_graph(data: SpatialData, config: Config | None = None) -> TissueGraph:
    """Construct an n-spot anchor graph and an N-node symmetric Laplacian.

    Curated links or RNA-based correspondences define the fixed graph for inference.
    Latent MNN batch correction is computed separately on the learned spot embedding.
    """
    config = Config() if config is None else config
    n = data.n_spots
    groups = [np.flatnonzero(data.slices == s) for s in np.unique(data.slices)]
    position = np.empty_like(data.coords)
    edges = []
    for group in groups:
        xy = data.coords[group]
        centered = xy - xy.mean(0)
        position[group] = centered / max(float(np.abs(centered).max()), 1e-8)
        local = _neighbors(xy, xy, config.neighbors + 1)
        for i, js in enumerate(local):
            for j in js[js != i][: config.neighbors]:
                edges.append((group[i], group[j], 1.0))
    intra = _adjacency(n, edges)
    if data.links is not None:
        cross = data.links.tolist()
    elif config.cross_neighbors:
        cross = _mutual_edges(data.rna, groups, config.cross_neighbors)
    else:
        cross = []
    inter = _adjacency(n, cross)
    # Kappa scales the diffusion operator only. Attention uses the unscaled graph.
    anchor = (intra + inter + sparse.eye(n)).tocsr()

    def assay_block(kappa):
        coefficient = config.kappa_intra if kappa is None else kappa
        return coefficient * intra + config.kappa_inter * inter

    adjacency = assay_block(config.kappa_rna)
    if data.paired:
        pair = config.kappa_pair * sparse.eye(n)
        adjacency = sparse.bmat(
            [[adjacency, pair], [pair, assay_block(config.kappa_atac)]], format="csr"
        )
    operator = sparse.diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency
    operator.eliminate_zeros()
    return TissueGraph(position, intra, inter, anchor, operator.tocsr())
