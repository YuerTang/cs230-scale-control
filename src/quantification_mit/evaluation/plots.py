"""Figure generation for evaluation — no wandb dependency."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantification_mit.analysis.encoding import normalize_latent
from quantification_mit.analysis.visualization.trajectory import (
    _plot_traj_3d, _set_equal_3d, _collect_points_for_equal_3d,
)


def make_z0_scatter_fig(Z, y, title_suffix="", metric_label="Openness"):
    """Create z0 vs task completion scatter plot, returning the figure."""
    z0 = normalize_latent(Z[:, 0].astype(float))
    y_pct = (y * 100.0).astype(float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(z0, y_pct, s=20, alpha=0.6, edgecolors="none")
    ax.set_xlabel("Latent z0 (normalized)")
    ax.set_ylabel(f"{metric_label} (%)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-10, 110)
    ax.set_title(f"Latent z0 vs. {metric_label}{title_suffix}")
    ax.grid(True, linestyle=":", alpha=0.3)
    fig.tight_layout()
    return fig


def make_reconstruction_grid_fig(X_gt, X_rec, MSE_all, n_samples=12,
                                  title="Reconstruction"):
    """Create reconstruction grid: GT (blue) vs reconstructed (red).

    Args:
        X_gt: (N, T, D) ground truth trajectories in original coordinate space.
        X_rec: (N, T, D) reconstructed trajectories in original coordinate space.
        MSE_all: (N,) per-sample MSE values.
        n_samples: Number of samples to show.
        title: Figure suptitle.
    """
    n_samples = min(n_samples, len(X_gt))
    ncols = 3
    nrows = int(np.ceil(n_samples / ncols))
    fig = plt.figure(figsize=(6 * ncols, 5.5 * nrows))
    axs = [fig.add_subplot(nrows, ncols, i + 1, projection="3d")
           for i in range(nrows * ncols)]

    for i in range(n_samples):
        ax = axs[i]
        _plot_traj_3d(ax, X_gt[i], pos_cols=(0, 1, 2), color="blue", lw=2, ls="-", label="GT")
        _plot_traj_3d(ax, X_rec[i], pos_cols=(0, 1, 2), color="red", lw=1.8, ls="--", label="Recon")
        ax.set_title(f"Sample {i} (MSE: {MSE_all[i]:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.grid(True, alpha=0.15)
        if i == 0:
            ax.legend(loc="upper left", fontsize=9)

        # Per-subplot axis scaling so each trajectory fills its plot
        xs, ys, zs = _collect_points_for_equal_3d([X_gt[i], X_rec[i]], (0, 1, 2))
        _set_equal_3d(ax, xs, ys, zs)

    for j in range(n_samples, len(axs)):
        axs[j].axis("off")

    fig.suptitle(f"{title}: GT (blue) vs Reconstructed (red)", y=0.98,
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def make_generation_grid_fig(gen_data, title="Generation", max_gen_show=5):
    """Create generation grid: GT anchor (blue) vs generated (red).

    Args:
        gen_data: Standardized dict with keys:
            - "targets": OrderedDict of {name: {"value": float, "label": str}}
            - "Xg": {name: (M, T, D)} generated trajectories (original space)
            - "X_anchor": {name: (T, D)} anchor GT trajectory (original space)
        title: Figure suptitle.
        max_gen_show: Max generated trajectories to show per target.
    """
    targets = gen_data["targets"]
    Xg = gen_data["Xg"]
    X_anchor = gen_data["X_anchor"]

    names = list(targets.keys())
    n = len(names)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(6 * ncols, 5.5 * nrows))
    axs = [fig.add_subplot(nrows, ncols, i + 1, projection="3d")
           for i in range(nrows * ncols)]

    all_groups = []
    for i, name in enumerate(names):
        ax = axs[i]
        gt = np.asarray(X_anchor[name])
        gen = np.asarray(Xg[name])[:max_gen_show]

        _plot_traj_3d(ax, gt, pos_cols=(0, 1, 2), color="blue", lw=2.2, ls="-", label="GT")
        first = True
        for t in gen:
            _plot_traj_3d(ax, t, pos_cols=(0, 1, 2), color="red", lw=1.6, ls="--",
                          label="Generated" if first else None)
            first = False

        ax.set_title(targets[name]["label"], fontsize=11, fontweight="bold")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.grid(True, alpha=0.15)
        if i == 0:
            ax.legend(loc="upper left", fontsize=9)

        # Per-subplot axis scaling
        local = [gt] + list(gen)
        xs, ys, zs = _collect_points_for_equal_3d(local, (0, 1, 2))
        _set_equal_3d(ax, xs, ys, zs)

    for j in range(n, len(axs)):
        axs[j].axis("off")

    fig.suptitle(f"{title}: GT (blue) vs Generated (red)", y=0.98,
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
