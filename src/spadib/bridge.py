"""Conditional graph diffusion with constant noise g and T = 1."""

import numpy as np
import torch
from scipy import sparse
from torch import Tensor


def sparse_tensor(matrix, device):
    coo = matrix.tocoo()
    indices = torch.as_tensor(np.stack([coo.row, coo.col]), dtype=torch.long, device=device)
    values = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, coo.shape, check_invariants=True).coalesce()


def graph_mm(operator: Tensor, x: Tensor) -> Tensor:
    """Apply a shared sparse operator to (..., nodes, features)."""
    flat = x.movedim(-2, 0).reshape(x.shape[-2], -1)
    result = torch.sparse.mm(operator, flat)
    return result.reshape(x.shape[-2], *x.shape[:-2], x.shape[-1]).movedim(0, -2)


class GraphBridge:
    """Apply matrix functions in the eigenbasis of K or by sparse Chebyshev recurrence.

    For a graph eigenvalue k, Q(u) = g² (1 - exp(-2ku))/(2k), with limit g²u.
    On an interval [0, end], the conditional mean is A X0 + B Xend.
    """

    def __init__(self, operator, config, device):
        self.device = device
        self.g2 = config.diffusion**2
        self._cache = {}
        self.basis = None
        bound = float(2 * operator.diagonal().max())
        if bound == 0:
            self.k = np.zeros(1)
            self.scaled = None
        elif operator.shape[0] <= config.exact_limit:
            values, vectors = np.linalg.eigh(operator.toarray())
            self.k = values.clip(min=0)
            self.basis = self._tensor(vectors)
        else:
            # The graph spectrum is contained in [0, 2 * max weighted degree].
            self.scaled = sparse_tensor(
                2 / bound * operator - sparse.eye(operator.shape[0]), device
            )
            degree = config.chebyshev_degree
            count = 2 * (degree + 1)
            theta = np.pi * (np.arange(count) + 0.5) / count
            self.k = bound * (1 + np.cos(theta)) / 2
            self.transform = 2 / count * np.cos(np.outer(np.arange(degree + 1), theta))
            self.transform[0] *= 0.5

    def _tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _q(self, u):
        denom = 2 * self.k
        return self.g2 * np.divide(
            -np.expm1(-u * denom), denom, out=np.full_like(denom, u), where=denom > 0
        )

    def _kernels(self, t, end):
        key = (t, end)
        if key not in self._cache:
            if not 0 < t < end <= 1:
                raise ValueError("An interior bridge time must satisfy 0 < t < end <= 1")
            u, v, total = self._q(t), self._q(end - t), self._q(end)
            values = np.stack(
                [
                    np.exp(-t * self.k) * v / total,
                    np.exp(-(end - t) * self.k) * u / total,
                    np.sqrt(u * v / total),
                ],
                axis=1,
            )
            if self.basis is None and self.scaled is not None:
                values = self.transform @ values
            self._cache[key] = self._tensor(values)
        return self._cache[key]

    def _apply(self, kernels, *inputs):
        if self.basis is not None:
            modes = [kernels[:, i, None] * (self.basis.T @ x) for i, x in enumerate(inputs)]
            return self.basis @ sum(modes)
        if self.scaled is None:
            return sum(kernels[0, i] * x for i, x in enumerate(inputs))

        def combine(row):
            return sum(row[i] * x for i, x in enumerate(inputs))

        # Clenshaw recurrence, combining all right hand sides in one sparse multiply.
        b1 = combine(kernels[-1])
        b2 = 0.0
        for row in reversed(kernels[1:-1].unbind()):
            b1, b2 = 2 * graph_mm(self.scaled, b1) - b2 + combine(row), b1
        return graph_mm(self.scaled, b1) - b2 + combine(kernels[0])

    def sample(self, x0: Tensor, endpoint: Tensor, t: float, noise: Tensor, end: float = 1.0):
        """Draw X_t | X_0, X_end using equations 19–22, including exact boundaries."""
        if not 0 <= t <= end <= 1 or end <= 0:
            raise ValueError("Require 0 <= t <= end <= 1 and end > 0")
        if t == 0:
            return x0
        if t == end:
            return endpoint
        return self._apply(self._kernels(t, end), x0, endpoint, noise)
