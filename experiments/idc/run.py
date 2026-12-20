"""Generate IDC maps from the three fitted models."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")

import figure_maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from fast_idc import fast_influence
from fig_domains import predict
from scipy import sparse
from threadpoolctl import threadpool_limits

from spadib import SpaDIB, SpatialData, cell_contributions, drug_sensitivity

HERE = Path(__file__).resolve().parent


@dataclass
class Slide:
    ids: pd.Index
    xy: np.ndarray
    diameter: float


def _arrays(name):
    with np.load(HERE / "data" / name, allow_pickle=False) as archive:
        return dict(archive)


def _scale(x, arrays, key):
    x = np.ascontiguousarray(x, dtype=np.float32)
    return np.clip((x - arrays[key + "_mean"]) / arrays[key + "_sd"], -5.0, 5.0)


def inputs():
    a = _arrays("idc.npz")
    slide = Slide(pd.Index(a["spot"], name="spot"), a["xy"], float(a["diameter"]))
    if not slide.ids.is_unique or len(slide.ids) != 4727 or a["rna"].shape != (4727, 3000):
        raise ValueError("Expected 4,727 unique Visium spots and 3,000 genes")
    if len(np.unique(a["genes"])) != 3000 or list(a["drugs"]) != list(figure_maps.DRUGS):
        raise ValueError("Check IDC gene and compound identifiers")
    if set(a["cell_types"]) != set(figure_maps.CELLS) or a["lnIC50"].shape != (680, 3):
        raise ValueError("Check the six cell populations and cell-line responses")
    for field, count in (("cell", 5857), ("line", 680)):
        if len(a[field]) != count or len(np.unique(a[field])) != count:
            raise ValueError(f"Unexpected {field} identifiers")
    for key in ("cell_lines", "single_cells"):
        a[key] = _scale(a[key], a, key)
    w = sparse.load_npz(HERE / "data" / "neighbors_10.npz")
    if w.shape != (len(slide.ids), len(slide.ids)):
        raise ValueError("Check spatial neighborhood indices")
    return a, slide, w


def tissue(a, w, task, alpha):
    # Spatial pooling is performed on inputs only. Diffusion uses its own graph.
    x = a["rna"]
    if task == "domains":
        counts = np.rint(np.expm1(x) * (a["depth"][:, None] / 1e4)).astype(np.int32)
        x = a["log_counts_lookup"][counts]
        x = x + alpha * (w @ x) - a["domain_mean"]
    else:
        x = _scale((x + alpha * (w @ x)) / (1 + alpha), a, task)
    return SpatialData(
        x, a["xy"], a["cell_lines"], a["single_cells"], slices=np.zeros(len(x), dtype=np.int64)
    )


@torch.no_grad()
def infer(task, a, w, draws, cfg, device):
    data = tissue(a, w, task, cfg["pooling"][task])
    model = SpaDIB.load(HERE / "weights" / f"{task}.pt", data, device=device)
    if model.observed.device != device or next(model.network.parameters()).device != device:
        raise RuntimeError(f"{task} was not initialized on {device}")
    eps = torch.as_tensor(draws[task + "_eps"], device=device)
    if task == "domains":
        # Use the stored posterior noise for reproducible latent sampling.
        mu, logvar = model.network.shared.posterior(model.observed)
        z = mu + (0.5 * logvar).exp() * eps
        return predict(z.cpu().numpy(), cfg["clustering"])

    noise = torch.as_tensor(draws[task + "_noise"], device=device)
    branch = "single_cells" if task == "cells" else "cell_lines"
    influence = fast_influence(model, branch, eps, noise)
    if task == "cells":
        scores, names = cell_contributions(influence, a["cell_types"])
        values = pd.DataFrame(scores, columns=names).loc[:, list(figure_maps.CELLS)].to_numpy()
        if (values < 0).any() or not np.allclose(values.sum(axis=1), 1):
            raise ValueError("Invalid cell-type contributions")
        return values
    return drug_sensitivity(influence, np.exp(-a["lnIC50"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda or cuda:1")
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "results",
        help="Output directory for CSV tables and PNG figures",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The IDC example requires a CUDA-capable GPU and a CUDA build of PyTorch.")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError):
        parser.error("Use a CUDA device such as cuda or cuda:1.")
    if device.type != "cuda" or (
        device.index is not None and device.index >= torch.cuda.device_count()
    ):
        parser.error("Select an available CUDA device.")
    device = torch.device(
        "cuda", torch.cuda.current_device() if device.index is None else device.index
    )
    args.out.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    tasks = [
        ("domains", "domains", ["domain"], figure_maps.domains),
        ("cells", "cell_types", figure_maps.CELLS, figure_maps.cell_types),
        ("drugs", "drug_sensitivity", figure_maps.DRUGS, figure_maps.drug_maps),
    ]
    with torch.cuda.device(device), threadpool_limits(limits=1):
        torch.set_num_threads(1)
        a, slide, w = inputs()
        draws = _arrays("noise.npz")
        hardware = torch.cuda.get_device_name(device)
        print(f"IDC | {len(slide.ids):,} spots | {device} | {hardware}", flush=True)
        for task, stem, columns, plot in tasks:
            values = infer(task, a, w, draws, cfg, device)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite values for {task}")
            frame = pd.DataFrame(values, index=slide.ids, columns=columns)
            fig = plot(slide, frame["domain"] if task == "domains" else frame)
            frame.to_csv(args.out / f"{stem}.csv", float_format="%.12g")
            fig.savefig(args.out / f"{stem}.png", dpi=300, facecolor="white")
            plt.close(fig)
            print(f"{stem}  {frame.shape}", flush=True)
    print(f"Saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
