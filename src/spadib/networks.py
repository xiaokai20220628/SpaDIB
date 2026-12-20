"""Reference-specific spatial Transformers and the shared endpoint/score model."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .bridge import graph_mm


def mlp(in_features, width, out_features):
    return nn.Sequential(nn.Linear(in_features, width), nn.SiLU(), nn.Linear(width, out_features))


class SpatialTransformer(nn.Module):
    """Graph-masked self-attention followed by reference cross-attention (1–8)."""

    def __init__(self, tissue_dim, reference_dim, coord_dim, paired, config):
        super().__init__()
        h = config.width
        self.heads = config.heads
        self.dk = h // self.heads
        self.tissue = nn.Linear(tissue_dim, h)
        self.position = mlp(coord_dim, h, h)
        self.reference = nn.Linear(reference_dim, h)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.spatial_out = nn.Linear(h, h, bias=False)
        self.spatial_norm = nn.LayerNorm(h)
        self.query = nn.Linear(h, h, bias=False)
        self.key_value = nn.Linear(h, 2 * h, bias=False)
        self.cross_out = nn.Linear(h, h, bias=False)
        self.ffn = mlp(h, 2 * h, h)
        self.norm = nn.LayerNorm(h)
        self.assays = nn.ModuleList(nn.Linear(h, tissue_dim) for _ in range(2 if paired else 1))

    def queries(self, anchor, position, edges):
        tokens = self.tissue(anchor) + self.position(position)
        n = len(anchor)
        q, k, v = self.qkv(tokens).view(n, 3, self.heads, self.dk).unbind(1)
        i, j = edges.indices()
        logits = (q[i] * k[j]).sum(-1) / math.sqrt(self.dk) + edges.values().log()[:, None]
        # Segment softmax over each target's retained neighbors, including itself.
        index = i[:, None].expand_as(logits)
        maxima = logits.new_full((n, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, index, logits.detach(), reduce="amax")
        weights = (logits - maxima[i]).exp()
        totals = weights.new_zeros(n, self.heads).index_add_(0, i, weights)
        values = (weights / totals[i]).unsqueeze(-1) * v[j]
        context = v.new_zeros(v.shape).index_add_(0, i, values)
        tokens = self.spatial_norm(tokens + self.spatial_out(context.flatten(1)))
        return self.query(tokens).view(n, self.heads, self.dk).transpose(0, 1)

    def keys_values(self, reference):
        kv = self.key_value(self.reference(reference))
        return kv.unflatten(-1, (2, self.heads, self.dk)).transpose(-4, -2).unbind(-3)

    def readout(self, values):
        output = self.cross_out(values.transpose(-3, -2).flatten(-2))
        # Only the reference-dependent output enters this residual path.
        hidden = self.norm(output + self.ffn(output))
        return torch.cat([head(hidden) for head in self.assays], dim=-2)

    def transfer(self, queries, reference):
        keys, values = self.keys_values(reference)
        # Batched 4-D inputs allow PyTorch to use fused attention kernels.
        if keys.ndim == 3:
            out = F.scaled_dot_product_attention(queries[None], keys[None], values[None]).squeeze(0)
        else:
            out = F.scaled_dot_product_attention(
                queries.expand(len(keys), -1, -1, -1), keys, values
            )
        return self.readout(out)

    def forward(self, anchor, position, edges, reference):
        return self.transfer(self.queries(anchor, position, edges), reference)


class ReferenceCache:
    """Exact single-row cross-attention updates for a frozen tissue and reference.

    Baseline normalization is streamed over reference blocks. Each replacement
    removes one key/value contribution and adds its new contribution, so the
    other reference tokens need no extra attention pass.
    """

    def __init__(self, module, queries, reference):
        self.module = module
        self.queries = queries
        self.reference = reference
        self.keys, self.values = module.keys_values(reference)
        q = queries / math.sqrt(module.dk)
        self.log_z = q.new_full(q.shape[:-1], -torch.inf)
        self.context = torch.zeros_like(q)
        for k, v in zip(self.keys.split(512, dim=1), self.values.split(512, dim=1), strict=True):
            logits = q @ k.transpose(-1, -2)
            z = torch.logaddexp(self.log_z, logits.logsumexp(-1))
            self.context = (self.log_z - z).exp()[..., None] * self.context
            self.context += (logits - z[..., None]).exp() @ v
            self.log_z = z

    def baseline(self):
        return self.module.readout(self.context)

    def replace(self, indices, replacement):
        """Replace one row per batch member and regenerate its pseudo-spatial view."""
        new_k, new_v = self.module.keys_values(replacement)
        q = self.queries / math.sqrt(self.module.dk)
        old = q @ self.keys[:, indices].transpose(-1, -2) - self.log_z[..., None]
        new = q @ new_k.transpose(-1, -2) - self.log_z[..., None]
        # Near total mass or extreme logits make the subtraction ill-conditioned.
        if (old > -0.01).any() or (new > 60).any():
            ref = self.reference.expand(len(indices), -1, -1).clone()
            ref[torch.arange(len(indices), device=indices.device), indices] = replacement
            return self.module.transfer(self.queries, ref)
        p, r = old.exp().movedim(-1, 0)[..., None], new.exp().movedim(-1, 0)[..., None]
        v = self.values[:, indices].transpose(0, 1)[:, :, None]
        u = new_v.transpose(0, 1)[:, :, None]
        context = self.context + (p * (self.context - v) + r * (u - self.context)) / (1 - p + r)
        return self.module.readout(context)


class PairedDecoder(nn.Module):
    """Shared VAE decoder with RNA and ATAC output maps in graph order (S95)."""

    def __init__(self, latent_dim, width, genes):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(latent_dim, width), nn.SiLU())
        self.rna = nn.Linear(width, genes)
        self.atac = nn.Linear(width, genes)

    def forward(self, z):
        if z.shape[-2] % 2:
            raise ValueError("A paired decoder needs two equal blocks of nodes")
        rna, atac = self.trunk(z).chunk(2, dim=-2)
        return torch.cat((self.rna(rna), self.atac(atac)), dim=-2)


class SharedBridgeModel(nn.Module):
    """One variational encoder, endpoint decoder and conditional X0 predictor."""

    def __init__(self, genes, config, *, paired=False):
        super().__init__()
        h, z = config.width, config.latent_dim
        self.encode = mlp(genes, h, 2 * z)
        self.decode = PairedDecoder(z, h, genes) if paired else mlp(z, h, genes)
        self.state = nn.Linear(genes, h)
        self.condition = nn.Linear(z, h)
        self.time = mlp(3, h, h)
        self.context = mlp(2 * h, h, z)
        self.reconstruct = mlp(z, h, genes)

    def posterior(self, views):
        mu, logvar = self.encode(views).chunk(2, -1)
        return mu, logvar.clamp(-16, 12)

    def sample(self, views, generator, *, matched=False):
        """S63–S64. Match only the perturbation batch, never the node or feature axes."""
        mu, logvar = self.posterior(views)
        eps = torch.randn(
            mu.shape[-2:] if matched else mu.shape,
            dtype=mu.dtype,
            device=mu.device,
            generator=generator,
        )
        return mu + (0.5 * logvar).exp() * eps, mu, logvar

    def initial(self, state, z, t, neighbors):
        """Predict X0 given the bridge state, latent, graph and current time."""
        time = state.new_tensor([t, math.sin(math.pi * t), math.cos(math.pi * t)])
        features = F.silu(self.state(state) + self.condition(z) + self.time(time))
        nearby = graph_mm(neighbors, features)
        hidden = z + self.context(torch.cat([features, nearby], -1))
        return self.reconstruct(hidden)


class SpaDIBNetwork(nn.Module):
    def __init__(self, data, config):
        super().__init__()
        g = data.rna.shape[1]
        self.transforms = nn.ModuleDict(
            {
                name: SpatialTransformer(
                    g, getattr(data, name).shape[1], data.coords.shape[1], data.paired, config
                )
                for name in ("cell_lines", "single_cells")
            }
        )
        self.shared = SharedBridgeModel(g, config, paired=data.paired)
