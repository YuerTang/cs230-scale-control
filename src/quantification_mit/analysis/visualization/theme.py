"""Consistent matplotlib and plotly theming for publication-quality figures.

Provides a unified visual style across all plots with sensible defaults
for academic publications and presentations.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

RESEARCH_THEME: Dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "figure.figsize": (8, 6),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
}

COLOR_PALETTES: Dict[str, List[str]] = {
    "default": [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ],
    "cool": [
        "#0077BB",
        "#33BBEE",
        "#009988",
        "#EE7733",
        "#CC3311",
        "#EE3377",
        "#BBBBBB",
    ],
    "warm": [
        "#E69F00",
        "#F0E442",
        "#D55E00",
        "#CC79A7",
        "#56B4E9",
        "#009E73",
        "#0072B2",
    ],
    "sequential": [
        "#f7fbff",
        "#deebf7",
        "#c6dbef",
        "#9ecae1",
        "#6baed6",
        "#4292c6",
        "#2171b5",
        "#084594",
    ],
}

_original_rcparams: Dict[str, Any] = {}


def apply_theme(theme: Optional[Dict[str, Any]] = None) -> None:
    """Apply the research theme to matplotlib.

    Args:
        theme: Optional custom theme dict. Uses RESEARCH_THEME if None.
    """
    global _original_rcparams
    _original_rcparams = dict(plt.rcParams)

    if theme is None:
        theme = RESEARCH_THEME

    plt.rcParams.update(theme)


def reset_theme() -> None:
    """Reset matplotlib to original rcParams."""
    global _original_rcparams
    if _original_rcparams:
        plt.rcParams.update(_original_rcparams)


def get_color_palette(
    name: str = "default",
    n_colors: Optional[int] = None,
) -> List[str]:
    """Get a color palette.

    Args:
        name: Palette name ("default", "cool", "warm", "sequential").
        n_colors: Number of colors to return (cycles if needed).

    Returns:
        List of hex color strings.
    """
    palette = COLOR_PALETTES.get(name, COLOR_PALETTES["default"])
    if n_colors is None:
        return palette

    result = []
    for i in range(n_colors):
        result.append(palette[i % len(palette)])
    return result


def save_figure(
    fig: plt.Figure,
    path: Path,
    formats: Optional[List[str]] = None,
    dpi: int = 300,
    transparent: bool = False,
) -> List[Path]:
    """Save figure in multiple formats.

    Args:
        fig: Matplotlib figure.
        path: Base path (without extension).
        formats: List of formats (default: ["pdf", "png"]).
        dpi: Resolution for raster formats.
        transparent: Whether to use transparent background.

    Returns:
        List of saved file paths.
    """
    if formats is None:
        formats = ["pdf", "png"]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for fmt in formats:
        save_path = path.with_suffix(f".{fmt}")
        fig.savefig(
            save_path,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            transparent=transparent,
        )
        saved_paths.append(save_path)

    return saved_paths


def add_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: Any,
    label: str = "",
    orientation: str = "vertical",
) -> plt.colorbar:
    """Add a colorbar with consistent styling.

    Args:
        fig: Matplotlib figure.
        ax: Axes to attach colorbar to.
        mappable: The mappable (scatter, imshow, etc.).
        label: Colorbar label.
        orientation: "vertical" or "horizontal".

    Returns:
        Colorbar object.
    """
    cbar = fig.colorbar(mappable, ax=ax, orientation=orientation, shrink=0.8)
    if label:
        cbar.set_label(label, fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    return cbar
