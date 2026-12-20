# SpaDIB

This example uses three pretrained SpaDIB models to predict spatial domains, cell-type contributions and drug sensitivity in one breast cancer tissue section. The repository includes the input data and model weights for 4,727 Visium spots.

[View the example notebook](experiments/idc/SpaDIB_IDC.ipynb) to see the maps and summary tables without running any code.

## Run the example

Use Python 3.12 and a CUDA-capable GPU. Install a CUDA-enabled build of PyTorch 2.8.0 first. The example was tested with CUDA 12.8. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python experiments/idc/run.py
```

Use `--device cuda:1` to select a different GPU or `--out my_results` to change the output directory. The script locates the bundled inputs and models relative to its own directory.

## Outputs

Each run writes three CSV files and three PNG maps to `experiments/idc/results/` by default. A repeat run replaces files with the same names. CSV rows follow the original Visium barcode order.

| File stem | Output | Figure |
| --- | --- | --- |
| `domains` | Ten spatial domains from the observed latent representation | 2f |
| `cell_types` | Contributions normalized over the six reference cell populations at each spot | 2k |
| `drug_sensitivity` | Sensitivity to ICL1100013, FTY-720 and AZ20 | 2e |

Predictions may differ from the figure. Numerical libraries and GPU hardware can affect floating-point results.

## Included data

- [idc.npz](experiments/idc/data/idc.npz) contains tissue and reference expression, spatial coordinates, ordered identifiers, cell annotations, measured log IC50 values and preprocessing constants.
- [neighbors_10.npz](experiments/idc/data/neighbors_10.npz) contains the input pooling matrix. The spatial diffusion graph uses six nearest neighbors.
- [noise.npz](experiments/idc/data/noise.npz) fixes the Gaussian draws used in posterior sampling and the projected noise in the reverse bridge. Each reference perturbation uses the same draws as its baseline.
- [config.json](experiments/idc/config.json) specifies the input pooling coefficients and the Leiden settings for the ten domains.

The [three checkpoints](experiments/idc/weights/) are tied to these inputs and their original row order. The example loads them for inference. No model fitting is required.
