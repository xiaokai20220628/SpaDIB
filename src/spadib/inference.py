"""Reverse diffusion for inference with fixed model weights."""

import torch


@torch.no_grad()
def reverse(shared, bridge, neighbors, z, endpoint, steps, generator):
    """Approximate Eq. 26 via the initial-state predictor in Eq. S62.

    At time t predict X0, then sample X_s | predicted X0, X_t for s < t.
    This integrates the linear drift in S62 with X0 held fixed over one step.
    The full learned process is approximate because X0 is updated only on the grid.
    An exact endpoint can seed the first transition without evaluating a singular
    drift at T. Each increment is shared across views or paired interventions.
    All steps retain the graph-node axis, including both blocks of paired data.
    """
    if steps < 2:
        raise ValueError("steps must be >= 2 for an interior diffusion time")
    state = endpoint
    for step in range(steps, 1, -1):
        t = step / steps
        estimate = shared.initial(state, z, t, neighbors)
        noise = torch.randn(
            state.shape[-2:], device=state.device, dtype=state.dtype, generator=generator
        )
        state = bridge.sample(estimate, state, (step - 1) / steps, noise, end=t)
    return shared.initial(state, z, 1 / steps, neighbors)
