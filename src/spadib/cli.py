"""Run inference with saved weights and the corresponding aligned input arrays."""

import argparse
from pathlib import Path

import numpy as np

from .data import SpatialData
from .model import SpaDIB
from .readout import cell_contributions


def _names(archive, key, n):
    ids = archive[key] if key in archive else np.arange(n)
    if ids.shape != (n,) or np.unique(ids).size != n:
        raise ValueError(f"{key} must contain {n} unique identifiers")
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        type=Path,
        help="NPZ with rna, coords, cell_lines, single_cells, responses and cell_types",
    )
    parser.add_argument("output", type=Path, help="New .npz prediction file")
    parser.add_argument("--domains", type=int, required=True, help="Number of spatial domains")
    parser.add_argument("--weights", type=Path, required=True, help="Matching .pt checkpoint")
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Perturbations per inference batch"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=["auto", "rna", "atac", "integrated"], default="auto")
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a new output path ending in .npz")

    with np.load(args.inputs, allow_pickle=False) as arrays:
        required = {"rna", "coords", "cell_lines", "single_cells", "responses", "cell_types"}
        if missing := required.difference(arrays.files):
            parser.error("Missing arrays: " + ", ".join(sorted(missing)))
        data = SpatialData(
            **{
                k: arrays[k]
                for k in ("rna", "coords", "cell_lines", "single_cells", "slices", "atac", "links")
                if k in arrays
            }
        )
        responses, labels = arrays["responses"], arrays["cell_types"]
        if (
            responses.ndim != 2
            or responses.shape[0] != len(data.cell_lines)
            or labels.ndim not in (1, 2)
            or labels.shape[0] != len(data.single_cells)
        ):
            parser.error("Check the reference axes of responses and cell_types")
        try:
            cell_contributions(np.ones((1, len(data.single_cells))), labels)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        if args.mode in ("atac", "integrated") and not data.paired:
            parser.error("The requested mode requires ATAC gene scores")
        spot_ids = _names(arrays, "spot_ids", data.n_spots)
        drugs = _names(arrays, "drug_names", responses.shape[1])
    model = SpaDIB.load(args.weights, data, device=args.device)
    result = model.predict(
        responses, labels, n_domains=args.domains, mode=args.mode, batch_size=args.batch_size
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(
            handle,
            spot_ids=spot_ids,
            coords=data.coords,
            slices=data.slices,
            drug_names=drugs,
            sensitivity=result.sensitivity,
            contributions=result.contributions,
            cell_types=result.cell_types,
            domains=result.domains,
            embedding=result.embedding,
            **({"modality_weights": result.modality_weights} if data.paired else {}),
        )
    print(f"Saved {data.n_spots} spots and {len(drugs)} drugs to {args.output}")


if __name__ == "__main__":
    main()
