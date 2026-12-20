"""Identify spatial domains in the observed latent space using Leiden clustering."""

import random

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

N = 10
MAX_K = 95


def _check(z):
    x = np.asarray(z)
    if x.ndim != 2 or len(x) != 4727 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected 4,727 finite IDC latent vectors")
    return x


def _neighbors(x, metric):
    if metric not in ("cosine", "euclidean"):
        raise ValueError("Unsupported latent distance")
    # Use a fixed query size to resolve distance ties consistently.
    return (
        NearestNeighbors(n_neighbors=MAX_K, metric=metric, n_jobs=1)
        .fit(x)
        .kneighbors(None, return_distance=False)
    )


def _graph(indices, k):
    import igraph as ig

    if not 1 <= k <= MAX_K:
        raise ValueError("Invalid neighborhood size")
    n = len(indices)
    ij = (np.repeat(np.arange(n), k), indices[:, :k].ravel())
    adj = sparse.csr_matrix((np.ones(n * k, np.uint8), ij), shape=(n, n))
    edges = sparse.triu(adj.maximum(adj.T), 1).tocoo()
    return ig.Graph(n=n, edges=np.column_stack((edges.row, edges.col)))


def _partition(graph, seed, resolution):
    import igraph as ig

    try:
        ig.set_random_number_generator(random.Random(int(seed)))
        groups = graph.community_leiden(
            objective_function="modularity", resolution=resolution, n_iterations=3
        )
    finally:
        ig.set_random_number_generator(None)
    if len(groups) == N:
        return np.asarray(groups.membership)
    return None


def predict(z, options):
    """Cluster spot embeddings and map the clusters to display labels."""
    x = _check(z)
    remap = np.asarray(options["remap"])
    if remap.dtype.kind not in "iu" or not np.array_equal(np.sort(remap), np.arange(1, N + 1)):
        raise ValueError("Display mapping must permute the ten domains")
    if options["method"] != "leiden":
        raise ValueError("Only Leiden partitions are supported")
    with threadpool_limits(limits=1):
        graph = _graph(_neighbors(x, options["metric"]), options["k"])
        groups = _partition(graph, options["seed"], options["resolution"])
    if groups is None:
        raise ValueError("Saved Leiden configuration did not reproduce ten domains")
    return remap[groups]
