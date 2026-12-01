"""Visualization module for publication-quality plots."""

from .theme import (
    RESEARCH_THEME,
    apply_theme,
    reset_theme,
    get_color_palette,
    save_figure,
    add_colorbar,
)
from .trajectory import (
    _plot_traj_3d,
    _set_equal_3d,
    _collect_points_for_equal_3d,
)

__all__ = [
    "RESEARCH_THEME",
    "apply_theme",
    "reset_theme",
    "get_color_palette",
    "save_figure",
    "add_colorbar",
    "_plot_traj_3d",
    "_set_equal_3d",
    "_collect_points_for_equal_3d",
]
