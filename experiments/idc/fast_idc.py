"""Batched perturbation inference for the single-assay IDC example.

The node-wise bridge operators commute with the feature projection W.T.
Keep intermediate states in projected space, add the bias in the predictor
and compute the final mean absolute error over all genes.
"""

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Composition(nn.Module):
    """Apply first, then second. Exclude the second bias for states in diffusion."""

    def __init__(self, first, second, *, include_bias=False):
        super().__init__()
        self.register_buffer("weight", second.weight @ first.weight)
        bias = second.weight @ first.bias
        self.register_buffer("bias", bias + second.bias if include_bias else bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class _ProjectedReverse:
    def __init__(self, model):
        from spadib.bridge import graph_mm

        self.graph_mm = graph_mm
        self.model = model
        self.shared = shared = model.network.shared
        self.decode_state = _Composition(shared.decode[2], shared.state)
        self.predict_state = _Composition(shared.reconstruct[2], shared.state)
        self.steps = model.config.steps
        self.times = []
        for step in range(self.steps, 0, -1):
            t = step / self.steps
            values = model.anchor.new_tensor([t, math.sin(math.pi * t), math.cos(math.pi * t)])
            self.times.append((step, shared.time(values)))

    def posterior(self, encoded):
        # The cached assay output already includes shared.encode[0].
        shared = self.shared
        mu, logvar = shared.encode[2](shared.encode[1](encoded)).chunk(2, -1)
        return mu, (0.5 * logvar.clamp(-16, 12)).exp()

    def hidden(self, posterior, eps, projected_noise):
        """Return the features before the last molecular output map."""
        mu, sd = posterior
        z = mu + sd * eps
        shared = self.shared
        condition = shared.condition(z)
        state = self.decode_state(shared.decode[1](shared.decode[0](z)))
        for step, time in self.times:
            features = F.silu(state + shared.state.bias + condition + time)
            neighbors = self.graph_mm(self.model.neighbors, features)
            h = z + shared.context(torch.cat((features, neighbors), dim=-1))
            output = shared.reconstruct[1](shared.reconstruct[0](h))
            if step == 1:
                return output
            state = self.model.bridge.sample(
                self.predict_state(output),
                state,
                (step - 1) / self.steps,
                projected_noise,
                end=step / self.steps,
            )
        raise RuntimeError("Empty reverse grid")

    def mae(self, delta):
        # The output bias cancels. Process genes in blocks to limit memory use.
        weight = self.shared.reconstruct[2].weight
        total = delta.new_zeros(delta.shape[:-1])
        for block in weight.split(512, dim=0):
            total.add_(F.linear(delta, block).abs_().sum(dim=-1))
        return total / len(weight)


@torch.no_grad()
def fast_influence(model, reference, eps, projected_noise, batch_size=16):
    """Return n-by-reference MAE influences using the reference-mean intervention."""
    from spadib.data import positive_int
    from spadib.networks import ReferenceCache

    model._check()
    if model.data.paired:
        raise ValueError("fast_influence supports only single-modality data")
    if reference not in model.references:
        raise ValueError("reference must be 'cell_lines' or 'single_cells'")
    batch_size = positive_int(batch_size, "batch_size")
    matrix = model.references[reference]
    n = model.data.n_spots
    if model.config.steps != 2 or projected_noise.shape != (n, model.config.width):
        raise ValueError("The IDC checkpoints require a single projected interior noise draw")
    if eps.shape != (n, model.config.latent_dim):
        raise ValueError("Incorrect posterior noise shape")
    rows = torch.arange(len(matrix), device=model.device)
    target = matrix.mean(0)
    changed = (matrix[rows] != target).any(dim=1)
    if not changed.any():
        return np.zeros((model.data.n_spots, len(rows)), dtype=np.float32)

    # Compose layers on a copy to preserve the fitted model.
    branch = copy.deepcopy(model.network.transforms[reference])
    branch.assays[0] = _Composition(
        branch.assays[0], model.network.shared.encode[0], include_bias=True
    )
    queries = branch.queries(model.anchor, model.position, model.edges)
    cache = ReferenceCache(branch, queries, matrix)
    reverse = _ProjectedReverse(model)
    original = reverse.posterior(cache.baseline())
    baseline = reverse.hidden(original, eps, projected_noise)
    result = matrix.new_empty((len(rows), model.data.n_spots))
    for start in range(0, len(rows), batch_size):
        ids = rows[start : start + batch_size]
        posterior = reverse.posterior(cache.replace(ids, target.expand(len(ids), -1)))
        delta = reverse.hidden(posterior, eps, projected_noise) - baseline
        result[start : start + len(ids)] = reverse.mae(delta)
    result[~changed] = 0
    return result.T.contiguous().cpu().numpy()
