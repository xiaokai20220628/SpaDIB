"""Plot IDC domains, cell-type contributions and drug sensitivities."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection
from matplotlib.colors import (
    BoundaryNorm,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
)
from matplotlib.lines import Line2D

DOMAIN_COLORS = (
    "#A6275B",
    "#D53F81",
    "#F262A9",
    "#F7A2CA",
    "#5273AF",
    "#7392C3",
    "#8FA6D5",
    "#BCCDE6",
    "#E7BC5E",
    "#85CA6C",
)
SENSITIVITY = LinearSegmentedColormap.from_list(
    "sensitivity",
    (
        "#3E9998",
        "#46A6A2",
        "#54B5AD",
        "#70C2B9",
        "#9BCEC9",
        "#BFDCD7",
        "#EBEBEA",
        "#E4CBDF",
        "#DBACD3",
        "#D292C8",
        "#C977BD",
        "#BE5DB5",
        "#B447AA",
    ),
)
CONTRIBUTION = LinearSegmentedColormap.from_list(
    "contribution",
    (
        "#5256A6",
        "#4A6FB0",
        "#4C8DB1",
        "#5AABA4",
        "#6DC69A",
        "#85D397",
        "#A1DC92",
        "#BCE48B",
        "#D7EC8A",
        "#E6F29A",
        "#F4F7A4",
        "#F4E28A",
        "#F4CC73",
        "#F4B063",
        "#F49255",
        "#F1734D",
        "#EA5545",
        "#D7434C",
        "#C73153",
        "#AB2250",
        "#8F1F48",
    ),
)
DRUGS = ("ICL1100013", "FTY-720", "AZ20")
CELLS = (
    "CAFs",
    "Macrophage",
    "Normal Epithelial",
    "Cancer Epithelial",
    "Endothelial",
    "Plasmablasts",
)
CELL_TITLES = (
    "CAFs",
    "Macrophages",
    "Normal epithelial",
    "Cancer epithelial",
    "Endothelial",
    "Plasma (plasmablasts)",
)
INK = "#343438"
PANEL = 3.15
GUTTER = 0.19
PAD = 0.11
HEADER = 0.38
FOOTER = 0.82


def _aligned(slide, scores):
    if not scores.index.is_unique or not slide.ids.is_unique or len(scores) != len(slide.ids):
        raise ValueError("Expected one value per Visium barcode")
    frame = scores.loc[slide.ids]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("All model scores must be finite")
    return frame


def _panels(slide, titles, values, cmap, norm, columns=3):
    x, y = np.asarray(slide.xy, dtype=float).T
    if not np.isfinite(slide.xy).all() or len(x) != len(values):
        raise ValueError("Invalid Visium coordinates")
    # Scale the marker diameter without moving spot centers.
    size = slide.diameter * 1.49
    width = columns * PANEL + (columns - 1) * GUTTER + 2 * PAD
    rows = len(titles) // columns
    height = rows * (PANEL + HEADER) + FOOTER + (rows - 1) * 0.06
    fig = plt.figure(figsize=(width, height), facecolor="white")
    radius = max(np.ptp(x), np.ptp(y)) / 2 + size * 1.23
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    for i, title in enumerate(titles):
        row, col = divmod(i, columns)
        left = PAD + col * (PANEL + GUTTER)
        bottom = height - (row + 1) * (PANEL + HEADER) - row * 0.06
        ax = fig.add_axes((left / width, bottom / height, PANEL / width, PANEL / height))
        ax.set(
            xlim=(cx - radius, cx + radius),
            ylim=(cy + radius, cy - radius),
            aspect="equal",
            xticks=[],
            yticks=[],
        )
        for edge in ax.spines.values():
            edge.set(color=INK, linewidth=0.65)
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=6)
        dots = EllipseCollection(
            [size],
            [size],
            [0],
            units="xy",
            offsets=slide.xy,
            offset_transform=ax.transData,
            cmap=cmap,
            norm=norm,
            linewidths=0,
        )
        dots.set_array(values[:, i])
        ax.add_collection(dots)
    return fig, dots


def _colorbar(fig, dots, label, ticks):
    w, h = fig.get_size_inches()
    bar = fig.colorbar(
        dots,
        cax=fig.add_axes((0.5 - 1.85 / w, 0.365 / h, 3.7 / w, 0.12 / h)),
        orientation="horizontal",
        ticks=ticks,
    )
    bar.outline.set(linewidth=0.55, edgecolor=INK)
    bar.ax.tick_params(labelsize=9, colors=INK, length=2, width=0.6, pad=3)
    fig.text(0.5, 0.625 / h, label, fontsize=10, color=INK, ha="center", va="center")


def domains(slide, labels):
    """Plot the ten predicted domains in legend order."""
    values = _aligned(slide, labels).to_numpy()
    if set(values) != set(range(1, 11)):
        raise ValueError("IDC requires domains numbered 1 to 10")
    fig, _ = _panels(
        slide,
        ["SpaDIB clusters"],
        values[:, None],
        ListedColormap(DOMAIN_COLORS),
        BoundaryNorm(np.arange(0.5, 11), 10),
        columns=1,
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            markeredgewidth=0,
            color=c,
            linestyle="none",
            markersize=8.5,
            label=f"C{i}",
        )
        for i, c in enumerate(DOMAIN_COLORS, 1)
    ]
    # Matplotlib fills legend columns first. Arrange entries so rows read C1–C5 and C6–C10.
    fig.legend(
        handles=[handles[i] for i in (0, 5, 1, 6, 2, 7, 3, 8, 4, 9)],
        loc="center",
        bbox_to_anchor=(0.5, 0.5 * FOOTER / fig.get_figheight()),
        ncol=5,
        frameon=False,
        handlelength=0.85,
        handletextpad=0.3,
        columnspacing=0.95,
        labelspacing=0.65,
        fontsize=9.5,
        labelcolor=INK,
    )
    return fig


def cell_types(slide, scores):
    """Use the same 0–0.5 scale for all cell types."""
    values = _aligned(slide, scores).loc[:, list(CELLS)].to_numpy(dtype=float)
    if np.any(values < 0) or not np.allclose(values.sum(axis=1), 1):
        raise ValueError("Contributions must be normalized across the six populations")
    fig, dots = _panels(slide, CELL_TITLES, values, CONTRIBUTION, Normalize(0, 0.5, clip=True))
    _colorbar(
        fig,
        dots,
        "Cell-type contribution normalized across six populations",
        [0, 0.25, 0.5],
    )
    return fig


def drug_maps(slide, sensitivity):
    """Standardize within each drug only for display. Keep the raw values in the CSV."""
    values = _aligned(slide, sensitivity).loc[:, list(DRUGS)].to_numpy(dtype=float)
    sd = values.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("Each drug needs a variable spatial sensitivity profile")
    z = (values - values.mean(axis=0)) / sd
    fig, dots = _panels(slide, DRUGS, z, SENSITIVITY, Normalize(-3, 3, clip=True))
    _colorbar(fig, dots, "Predicted drug sensitivity (within-drug z-score)", np.arange(-3, 4))
    return fig
