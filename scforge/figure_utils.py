"""
Journal-quality figure utilities for the ScForge downstream pipeline.

Enforces Nature/Science-standard plotting conventions:
  - Arial/Helvetica font, 7pt labels
  - Colorblind-safe palettes
  - No top/right spines
  - Both .pdf (vector) and .png (300 DPI) output
  - Companion CSV with underlying data
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from scforge.config import (
    CELL_TYPE_ORDER,
    FIG_FULL_WIDTH_IN,
    FIG_SINGLE_COL_IN,
    FIG_1P5_COL_IN,
)

# ============================================================================
# MATPLOTLIB RCPARAMS -- Nature standard
# ============================================================================

JOURNAL_RC: dict[str, Any] = {
    # Font
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "legend.title_fontsize": 7,
    # Lines
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.0,
    # Spines
    "axes.spines.top": False,
    "axes.spines.right": False,
    # Grid
    "axes.grid": False,
    # Figure
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    # PDF backend
    "pdf.fonttype": 42,   # TrueType fonts in PDF (editable in Illustrator)
    "ps.fonttype": 42,
    # SVG
    "svg.fonttype": "none",
}


def set_journal_style() -> None:
    """Apply journal-quality rcParams globally."""
    mpl.rcParams.update(JOURNAL_RC)


# ============================================================================
# COLOR PALETTES
# ============================================================================

# Okabe-Ito colorblind-safe palette (8 colors)
OKABE_ITO = [
    "#E69F00", "#56B4E9", "#009E73", "#F0E442",
    "#0072B2", "#D55E00", "#CC79A7", "#000000",
]

# Extended palette for many categories (28 colors, colorblind-friendly design)
EXTENDED_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
    "#AEC7E8", "#FFBB78", "#98DF8A", "#FF9896", "#C5B0D5",
    "#C49C94", "#F7B6D2", "#C7C7C7",
]

# HNSCC cell-type specific palette (consistent across all figures)
HNSCC_PALETTE: dict[str, str] = {
    "Epithelial_Tumor":            "#E15759",
    "T_cell":                      "#4E79A7",
    "CD4_T_cell":                  "#76B7B2",
    "CD8_T_cell":                  "#59A14F",
    "Treg":                        "#B07AA1",
    "Exhausted_CD8":               "#FF9DA7",
    "NK_cell":                     "#9C755F",
    "B_cell":                      "#EDC948",
    "Plasma_cell":                 "#F0E442",
    "Myeloid_general":             "#F28E2B",
    "cDC1":                        "#FF7F0E",
    "cDC2":                        "#FFBB78",
    "pDC":                         "#FF9896",
    "Macrophage":                  "#D55E00",
    "Inflammatory_Macrophage_SPP1": "#D62728",
    "Monocyte":                    "#8C564B",
    "Mast_cell":                   "#E377C2",
    "CAF_general":                 "#17BECF",
    "myoCAF":                      "#AEC7E8",
    "iCAF_POSTN":                  "#1F77B4",
    "iCAF_CXCL8":                  "#C5B0D5",
    "Endothelial":                 "#2CA02C",
    "Lymphatic_Endothelial":       "#98DF8A",
    "Pericyte":                    "#BAB0AC",
    # Catch-alls
    "Unknown":                     "#7F7F7F",
    "Unresolved":                  "#BCBD22",
    "Low_quality":                 "#C7C7C7",
}

# Coarse palette
COARSE_PALETTE: dict[str, str] = {
    "Epithelial": "#E15759",
    "T_cell":     "#4E79A7",
    "NK":         "#9C755F",
    "B_cell":     "#EDC948",
    "Myeloid":    "#F28E2B",
    "Mast":       "#E377C2",
    "Fibroblast": "#17BECF",
    "Endothelial": "#2CA02C",
    "Pericyte":   "#BAB0AC",
    "Unknown":    "#7F7F7F",
}

# Confidence palette
CONFIDENCE_PALETTE: dict[str, str] = {
    "high":          "#2CA02C",
    "medium":        "#EDC948",
    "single_method": "#1F77B4",  # lone unopposed voter (NOT "low" = a real multi-method conflict)
    "low":           "#FF7F0E",
    "unresolved":    "#D62728",
}

# Diverging colormap for comparisons
DIVERGING_CMAP = "RdBu_r"
SEQUENTIAL_CMAP = "YlOrRd"
EXPRESSION_CMAP = "magma"


def get_cell_type_colors(cell_types: list[str]) -> list[str]:
    """Return colors for a list of cell types, falling back to EXTENDED_PALETTE."""
    colors = []
    fallback_idx = 0
    for ct in cell_types:
        if ct in HNSCC_PALETTE:
            colors.append(HNSCC_PALETTE[ct])
        elif ct in COARSE_PALETTE:
            colors.append(COARSE_PALETTE[ct])
        else:
            colors.append(EXTENDED_PALETTE[fallback_idx % len(EXTENDED_PALETTE)])
            fallback_idx += 1
    return colors


# ============================================================================
# SAVE FIGURE HELPER
# ============================================================================

def save_fig(
    fig: plt.Figure,
    output_dir: str | Path,
    name: str,
    data: pd.DataFrame | None = None,
    data_name: str | None = None,
) -> None:
    """
    Save figure as both PDF and PNG; optionally save companion CSV.

    Parameters
    ----------
    fig:        matplotlib Figure
    output_dir: directory under which figures/ will be created
    name:       filename stem (without extension)
    data:       optional DataFrame with underlying plot data
    data_name:  filename stem for companion CSV (defaults to `name`)
    """
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = fig_dir / f"{name}.pdf"
    png_path = fig_dir / f"{name}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)

    if data is not None:
        stats_dir = Path(output_dir) / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        csv_stem = data_name or name
        data.to_csv(stats_dir / f"{csv_stem}.csv", index=True)


def save_stats(
    df: pd.DataFrame,
    output_dir: str | Path,
    name: str,
    compressed: bool = False,
) -> None:
    """Save a statistics DataFrame to the stats/ subdirectory."""
    stats_dir = Path(output_dir) / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    if compressed:
        df.to_csv(stats_dir / f"{name}.csv.gz", index=True, compression="gzip")
    else:
        df.to_csv(stats_dir / f"{name}.csv", index=True)


def save_json(
    data: dict,
    output_dir: str | Path,
    name: str,
) -> None:
    """Save a dict as JSON to the stats/ subdirectory."""
    stats_dir = Path(output_dir) / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    with open(stats_dir / f"{name}.json", "w") as f:
        json.dump(data, f, indent=2, default=str)


# ============================================================================
# COMMON PLOT UTILITIES
# ============================================================================

def despine(ax: plt.Axes) -> None:
    """Remove top and right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def annotate_n(ax: plt.Axes, n: int, x: float = 0.98, y: float = 0.98) -> None:
    """Add n= annotation to top-right of axis."""
    ax.text(x, y, f"n={n:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=6, color="#555555")


def add_pvalue(ax: plt.Axes, x1: float, x2: float, y: float,
               pval: float, dy: float = 0.02) -> None:
    """Draw a bracket with p-value between two positions."""
    if pval < 0.001:
        label = "***"
    elif pval < 0.01:
        label = "**"
    elif pval < 0.05:
        label = "*"
    else:
        label = "ns"
    h = dy * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.75, c="black")
    ax.text((x1 + x2) / 2, y + h, label, ha="center", va="bottom", fontsize=6)


def stacked_bar(
    data: pd.DataFrame,
    palette: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    xlabel: str = "",
    ylabel: str = "Proportion",
    title: str = "",
    legend: bool = True,
) -> plt.Axes:
    """
    Draw a stacked bar chart from a DataFrame where rows are groups and
    columns are categories (proportions or counts).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(FIG_FULL_WIDTH_IN, 2.5))

    if palette:
        colors = [palette.get(c, "#7F7F7F") for c in data.columns]
    else:
        colors = EXTENDED_PALETTE[: len(data.columns)]

    bottom = np.zeros(len(data))
    for col, color in zip(data.columns, colors):
        ax.bar(range(len(data)), data[col].values, bottom=bottom,
               color=color, label=col, width=0.8, edgecolor="none")
        bottom += data[col].fillna(0).values

    ax.set_xticks(range(len(data)))
    ax.set_xticklabels(data.index, rotation=90, fontsize=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    despine(ax)

    if legend:
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left",
                  frameon=False, fontsize=5, ncol=1)
    return ax


def confusion_heatmap(
    cm: pd.DataFrame,
    ax: plt.Axes | None = None,
    title: str = "",
    fmt: str = ".0f",
    normalize: bool = True,
) -> plt.Axes:
    """Draw a confusion matrix heatmap."""
    if ax is None:
        n = len(cm)
        size = max(3.0, n * 0.35)
        _, ax = plt.subplots(figsize=(size, size))

    if normalize:
        cm_plot = cm.div(cm.sum(axis=1), axis=0).fillna(0)
        vmin, vmax = 0, 1
    else:
        cm_plot = cm
        vmin, vmax = None, None

    sns.heatmap(
        cm_plot,
        ax=ax,
        cmap="Blues",
        vmin=vmin, vmax=vmax,
        annot=True, fmt=fmt,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"shrink": 0.6},
        annot_kws={"size": 5},
    )
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(ax.get_xlabel(), fontsize=7)
    ax.set_ylabel(ax.get_ylabel(), fontsize=7)
    ax.tick_params(labelsize=5)
    return ax
