"""Perturbation and prediction with saved SpaDIB weights."""

import hashlib
from dataclasses import fields
from itertools import combinations

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans

from .bridge import GraphBridge, sparse_tensor
from .data import Config, SpatialData, positive_int
from .graph import build_graph
from .inference import reverse
from .mnn import correct_latent
from .networks import ReferenceCache, SpaDIBNetwork
from .readout import Prediction, cell_contributions, drug_sensitivity


def _fingerprint(data):
    digest = hashlib.sha256()
    for field in fields(data):
        x = getattr(data, field.name)
        if x is not None:
            digest.update(f"{field.name}:{x.dtype}:{x.shape}".encode())
            digest.update(np.ascontiguousarray(x).view(np.uint8))
    return digest.hexdigest()


class SpaDIB:
    """A transductive spatial diffusion bridge bound to one ordered tissue dataset."""

    def __init__(self, data: SpatialData, config: Config | None = None, *, device="cpu"):
        config = Config() if config is None else config
        self.data = data
        self.config = config
        self.device = torch.device(device)
        self.graph = build_graph(data, config)
        self.bridge = GraphBridge(self.graph.operator, config, self.device)
        self.edges = sparse_tensor(self.graph.anchor, self.device)
        self.position = self._tensor(self.graph.position)
        self.anchor = self._tensor(data.rna)
        self.observed = (
            torch.cat([self.anchor, self._tensor(data.atac)]) if data.paired else self.anchor
        )
        # Row-normalized graph context for the conditional score network.
        k = self.graph.operator
        a = sparse.diags(k.diagonal() + 1) - k
        self.neighbors = sparse_tensor(
            sparse.diags(1 / np.asarray(a.sum(1)).ravel()) @ a, self.device
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(config.seed))
            self.network = SpaDIBNetwork(data, config).to(self.device)
        self.references = {
            name: self._tensor(getattr(data, name)) for name in self.network.transforms
        }
        self._observed_z = None
        self._weights = None
        self._loaded = False

    def _tensor(self, x):
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    def _rng(self, offset):
        return torch.Generator(device=self.device).manual_seed(int(self.config.seed) + offset)

    def _check(self):
        if not self._loaded:
            raise RuntimeError("Use SpaDIB.load() to load weights before inference")
        self.network.eval()

    def _resolve_mode(self, mode):
        if mode == "auto":
            mode = "integrated" if self.data.paired else "rna"
        if mode not in {"rna", "atac", "integrated"}:
            raise ValueError("Use mode='auto', 'rna', 'atac' or 'integrated'")
        if not self.data.paired and mode != "rna":
            raise ValueError("ATAC and integrated readouts require paired data")
        return mode

    def _inference_rng(self, stream, repeat=0):
        # Reuse the same noise for the baseline and every perturbation batch.
        return self._rng(0x40000000 + 4 * repeat + stream)

    def _observed_latent(self):
        if self._observed_z is None:
            self._observed_z, _, _ = self.network.shared.sample(
                self.observed, self._inference_rng(0)
            )
        return self._observed_z

    def _decode_reverse(self, z, generator):
        shared = self.network.shared
        return reverse(
            shared, self.bridge, self.neighbors, z, shared.decode(z), self.config.steps, generator
        )

    def _post(self, z_spot, generator):
        """S95. Lift n spot vectors to 2n nodes for both decoder and condition."""
        return self._decode_reverse(torch.cat((z_spot, z_spot), dim=-2), generator)

    def _observed_weights(self):
        """S94. Estimate both source weights once, using only observed data."""
        if not self.data.paired:
            raise ValueError("Modality weights require paired RNA and ATAC")
        if self._weights is None:
            zr, za = self._observed_latent().chunk(2, dim=0)
            from_rna, from_atac = self._post(torch.stack((zr, za)), self._inference_rng(1))
            n = self.data.n_spots
            errors = (
                torch.stack(
                    (
                        from_rna[n:] - self.observed[n:],
                        from_atac[:n] - self.observed[:n],
                    ),
                    dim=1,
                )
                .double()
                .square()
                .mean(-1)
            )
            inverse = (errors + self.config.epsilon_w).reciprocal()
            self._weights = inverse / inverse.sum(-1, keepdim=True)
            if not torch.isfinite(self._weights).all() or (self._weights <= 0).any():
                self._weights = None
                raise FloatingPointError("Invalid cross-modal reconstruction errors or epsilon_w")
        return self._weights

    @torch.no_grad()
    def modality_weights(self):
        """Return a copy of the fixed (n, 2) observed weights in RNA, ATAC order."""
        self._check()
        return self._observed_weights().cpu().numpy().copy()

    def _spot_latent(self, z, mode):
        if not self.data.paired:
            return z
        rna, atac = z.chunk(2, dim=-2)
        if mode == "integrated":
            w = self._observed_weights().to(z.dtype)
            return w[:, :1] * rna + w[:, 1:] * atac
        return rna if mode == "rna" else atac

    def _cache(self, name):
        if name not in self.references:
            raise ValueError("reference must be 'cell_lines' or 'single_cells'")
        transform = self.network.transforms[name]
        queries = transform.queries(self.anchor, self.position, self.edges)
        return ReferenceCache(transform, queries, self.references[name])

    def _reconstruct(self, view, mode, repeat):
        """S75 and S93–S96. Recompute latent blocks for each reference intervention."""
        z, _, _ = self.network.shared.sample(view, self._inference_rng(2, repeat), matched=True)
        rng = self._inference_rng(3, repeat)
        if not self.data.paired:
            return self._decode_reverse(z, rng)
        paired = self._post(self._spot_latent(z, mode), rng)
        rna, atac = paired.chunk(2, dim=-2)
        if mode == "integrated":
            # The last axis is now 2G, so the MAE/RMS reduction uses both assays.
            return torch.cat((rna, atac), dim=-1)
        return rna if mode == "rna" else atac

    def _changes(self, baseline, batches, mode, repeats, metric):
        """Match each reverse noise realization across all perturbations and baseline."""
        if metric not in ("mae", "rms"):
            raise ValueError("metric must be 'mae' or 'rms'")
        repeats = positive_int(repeats, "repeats")
        base = [self._reconstruct(baseline, mode, b) for b in range(repeats)]
        changes = []
        for views in batches:
            value = 0
            for b, x in enumerate(base):
                diff = self._reconstruct(views, mode, b) - x
                value = value + (
                    diff.abs().mean(-1) if metric == "mae" else diff.square().mean(-1).sqrt()
                )
            changes.append((value / repeats).cpu().numpy())
        return np.concatenate(changes).T

    def _background(self, reference, baseline):
        if isinstance(baseline, str):
            if baseline == "mean":
                return reference.mean(0)
            if baseline == "zero":
                return reference.new_zeros(reference.shape[1])
            raise ValueError("baseline must be 'mean', 'zero' or a reference feature vector")
        value = self._tensor(baseline)
        if value.shape != reference.shape[1:] or not torch.isfinite(value).all():
            raise ValueError("baseline needs one finite value per reference feature")
        return value

    @torch.no_grad()
    def influence(
        self,
        reference,
        *,
        indices=None,
        mode="auto",
        baseline="mean",
        batch_size=4,
        repeats=1,
        metric="mae",
    ):
        """Return a spot-by-reference influence matrix with one perturbed row per run.

        References are 'cell_lines' or 'single_cells'. Each Monte Carlo repeat matches
        both the posterior noise and the reverse increments to its own baseline.
        Optional integer indices restrict perturbations, preserving the full
        reference context and the requested column order.
        """
        self._check()
        batch_size = positive_int(batch_size, "batch_size")
        mode = self._resolve_mode(mode)
        cache = self._cache(reference)
        matrix = cache.reference
        target = self._background(matrix, baseline)
        if indices is None:
            rows = torch.arange(len(matrix), device=self.device)
        else:
            selected = np.asarray(indices)
            if (
                selected.ndim != 1
                or not selected.size
                or selected.dtype.kind not in "iu"
                or selected.min() < 0
                or selected.max() >= len(matrix)
                or len(np.unique(selected)) != len(selected)
            ):
                raise ValueError("Expected distinct in-range integer reference indices")
            rows = torch.as_tensor(selected.astype(np.int64), device=self.device)
        changed = (matrix[rows] != target).any(dim=1)
        if not changed.any():
            return np.zeros((self.data.n_spots, len(rows)), dtype=np.float32)

        def perturbations():
            for ids in rows.split(batch_size):
                yield cache.replace(ids, target.expand(len(ids), -1))

        scores = self._changes(cache.baseline(), perturbations(), mode, repeats, metric)
        scores[:, ~changed.cpu().numpy()] = 0.0
        return scores

    @torch.no_grad()
    def embedding(self, *, mode="auto"):
        """Return one observed embedding per spot after cross-slice MNN correction."""
        self._check()
        mode = self._resolve_mode(mode)
        z = self._spot_latent(self._observed_latent(), mode)
        z = correct_latent(z, self.data.slices, self.config.cross_neighbors)
        return z.cpu().numpy().copy()

    def predict(
        self,
        responses,
        cell_types,
        *,
        n_domains,
        mode="auto",
        baseline="mean",
        batch_size=4,
        repeats=1,
        metric="mae",
    ) -> Prediction:
        """Infer sensitivity, cell-type contributions and domains in the original spot order."""
        self._check()
        n_domains = positive_int(n_domains, "n_domains")
        if n_domains > self.data.n_spots:
            raise ValueError("n_domains cannot exceed the number of spots")
        # Check both annotation axes before doing the expensive perturbations.
        drug_sensitivity(np.ones((1, len(self.data.cell_lines))), responses)
        cell_contributions(np.ones((1, len(self.data.single_cells))), cell_types)
        args = dict(
            mode=mode,
            baseline=baseline,
            batch_size=batch_size,
            repeats=repeats,
            metric=metric,
        )
        hd = self.influence("cell_lines", **args)
        hc = self.influence("single_cells", **args)
        p, names = cell_contributions(hc, cell_types)
        z = self.embedding(mode=mode)
        domains = KMeans(
            n_clusters=n_domains, random_state=int(self.config.seed), n_init=10
        ).fit_predict(z)
        weights = self.modality_weights() if self.data.paired else None
        return Prediction(drug_sensitivity(hd, responses), p, names, domains, z, hd, hc, weights)

    @torch.no_grad()
    def joint_sensitivity(
        self,
        masks=None,
        pairs=None,
        *,
        joint_operator=None,
        mode="auto",
        baseline="mean",
        batch_size=4,
        repeats=1,
        metric="mae",
    ):
        """Return (spot-by-pair molecular change, zero-based drug index pairs).

        S88 accepts a joint_operator(reference_copy, first, second) that returns
        the jointly perturbed cell-line tensor. Alternatively, supply per-drug
        masking fractions, acting simultaneously on deviations from baseline.
        """
        self._check()
        batch_size = positive_int(batch_size, "batch_size")
        mode = self._resolve_mode(mode)
        ref = self.references["cell_lines"]
        if (masks is None) == (joint_operator is None):
            raise ValueError("Provide either masks or a joint_operator")
        if joint_operator is not None:
            if pairs is None or not callable(joint_operator):
                raise ValueError("A callable joint_operator requires explicit pairs")
        else:
            m = self._tensor(masks)
            if (
                m.ndim != 2
                or m.shape[1] != len(ref)
                or not torch.isfinite(m).all()
                or (m < 0).any()
                or (m > 1).any()
            ):
                raise ValueError("Provide a drug-by-cell-line mask with fractions in [0, 1]")
            if pairs is None:
                pairs = combinations(range(len(m)), 2)
            target = self._background(ref, baseline)
        ij = np.array(list(pairs))
        if (
            ij.ndim != 2
            or ij.shape[1] != 2
            or ij.dtype.kind not in "iu"
            or (ij < 0).any()
            or (masks is not None and (ij >= len(m)).any())
            or (ij[:, 0] == ij[:, 1]).any()
            or len(np.unique(np.sort(ij, axis=1), axis=0)) != len(ij)
        ):
            raise ValueError("Provide distinct unordered pairs of valid drug indices")
        transform = self.network.transforms["cell_lines"]
        queries = transform.queries(self.anchor, self.position, self.edges)
        changed = []

        def perturbations():
            for start in range(0, len(ij), batch_size):
                batch = ij[start : start + batch_size]
                if joint_operator is None:
                    a, b = torch.as_tensor(batch, device=self.device, dtype=torch.long).T
                    fractions = 1 - (1 - m[a]) * (1 - m[b])
                    perturbed = ref + fractions[..., None] * (target - ref)
                else:
                    perturbed = []
                    for first, second in batch:
                        value = joint_operator(ref.clone(), int(first), int(second))
                        value = torch.as_tensor(value, device=ref.device, dtype=ref.dtype)
                        if value.shape != ref.shape or not torch.isfinite(value).all():
                            raise ValueError("joint_operator must return a finite reference matrix")
                        perturbed.append(value)
                    perturbed = torch.stack(perturbed)
                changed.append((perturbed != ref).any(dim=(-1, -2)))
                yield transform.transfer(queries, perturbed)

        base = transform.transfer(queries, ref)
        scores = self._changes(base, perturbations(), mode, repeats, metric)
        scores[:, ~torch.cat(changed).cpu().numpy()] = 0.0
        return scores, ij

    @classmethod
    def load(cls, path, data: SpatialData, *, device="cpu"):
        """Restore an inference checkpoint with its original ordered molecular inputs."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != 2:
            raise ValueError("This example requires a format 2 SpaDIB checkpoint.")
        if saved["fingerprint"] != _fingerprint(data):
            raise ValueError("Checkpoint format or ordered input data do not match")
        config = {f.name: saved["config"][f.name] for f in fields(Config)}
        model = cls(data, Config(**config), device=device)
        model.network.load_state_dict(saved["state"])
        model.network.requires_grad_(False)
        model.network.eval()
        model._loaded = True
        return model
