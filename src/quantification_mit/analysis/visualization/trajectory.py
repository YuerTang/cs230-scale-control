"""3D trajectory visualization helpers for matplotlib.

Provides low-level functions used by evaluation/plots.py and evaluation/explorer.py.
"""

from typing import Tuple

import numpy as np


def _plot_traj_3d(ax, X, *, pos_cols=(0, 1, 2), color="blue", lw=2.0, ls="-", label=None):
    """Plot a single (T, D) trajectory in 3D with start/end markers."""
    xyz = np.asarray(X)[:, list(pos_cols)]
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=color, lw=lw, ls=ls, label=label)
    ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], c=color, s=50, marker="o", edgecolor="k", linewidths=0.5)
    ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], c=color, s=50, marker="s", edgecolor="k", linewidths=0.5)


def _set_equal_3d(ax, xs, ys, zs):
    """Set equal aspect ratio for 3D axes."""
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
    if max_range < 1e-8:
        max_range = 1.0
    cx = (x_max + x_min) / 2.0
    cy = (y_max + y_min) / 2.0
    cz = (z_max + z_min) / 2.0
    r = max_range / 2.0
    ax.set_xlim(cx - r, cx + r)
    ax.set_ylim(cy - r, cy + r)
    ax.set_zlim(cz - r, cz + r)


def _collect_points_for_equal_3d(groups, pos_cols):
    """Collect all points from trajectory groups for setting equal 3D aspect ratio."""
    pts = []
    for G in groups:
        if G is None:
            continue
        arr = np.asarray(G)
        if arr.ndim == 3:
            pts.append(arr[..., list(pos_cols)].reshape(-1, 3))
        elif arr.ndim == 2:
            pts.append(arr[:, list(pos_cols)])
    if not pts:
        return np.array([0.0]), np.array([0.0]), np.array([0.0])
    P = np.vstack(pts)
    return P[:, 0], P[:, 1], P[:, 2]
