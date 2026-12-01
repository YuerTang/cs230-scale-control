"""Centralized wandb logging — all wandb calls in one place.

The main entry point is `log_evaluation()`. It produces a consistent wandb
dashboard regardless of model type (BetaVAE, CVAE) or environment (MetaWorld,
robosuite, RoboCasa).

Dashboard layout (single subtask):
  1. plots/z0_vs_openness   — scatter plot (BetaVAE only)
  2. plots/reconstruction   — GT vs reconstructed trajectories
  3. plots/generation       — GT anchor vs generated trajectories
  4. explorer               — interactive HTML slider widget
                              (video + openness + trajectory per quantile)

Dashboard layout (composite):
  Same as above, plus:
  5. explorer               — multi-slider composite explorer

Legacy functions (log_metrics, log_video_results, etc.) are kept for backward
compatibility but should NOT be used in new code.
"""

import os
from typing import Dict, List, Optional

from .common import fig_to_pil


def log_evaluation(
    wandb_run,
    *,
    scatter_fig=None,
    recon_fig=None,
    gen_fig=None,
    explorer_html=None,
    prefix: str = "",
):
    """Log all eval artifacts in one clean wandb.log() call.

    This is the ONLY function new code should use for eval logging.
    It produces a consistent, clean wandb dashboard with no clutter.

    Args:
        wandb_run: Active wandb run (or None to skip).
        scatter_fig: matplotlib Figure for z0 vs openness scatter (optional,
                     BetaVAE only — pass None for CVAE).
        recon_fig: matplotlib Figure for reconstruction grid.
        gen_fig: matplotlib Figure for generation grid.
        explorer_html: HTML string from build_explorer_html() with slider,
                       videos, openness, and trajectory plots per quantile.
        prefix: Optional prefix for keys (e.g. "recode", "prior" for CVAE
                multi-mode). Empty string for single-mode.
    """
    if wandb_run is None:
        return
    import wandb

    log_dict = {}
    pfx = f"{prefix}/" if prefix else ""

    if scatter_fig is not None:
        log_dict[f"plots/{pfx}z0_vs_openness"] = wandb.Image(fig_to_pil(scatter_fig))

    if recon_fig is not None:
        log_dict[f"plots/{pfx}reconstruction"] = wandb.Image(fig_to_pil(recon_fig))

    if gen_fig is not None:
        log_dict[f"plots/{pfx}generation"] = wandb.Image(fig_to_pil(gen_fig))

    # Log all plots in one call — one section in wandb dashboard
    if log_dict:
        wandb_run.log(log_dict)

    # Explorer logged separately (HTML artifact)
    if explorer_html is not None:
        key = f"explorer/{prefix}" if prefix else "explorer"
        wandb_run.log({key: wandb.Html(explorer_html)})


def log_training_step(wandb_run, metrics: Dict[str, float]):
    """Log training metrics for one epoch/step.

    Use this for loss curves during training. These are time-series metrics
    and should be called every log_every epochs.

    Expected keys: train/total_loss, train/recon_loss, train/kl_masked,
                   train/rank_loss, train/rank_acc, train/epoch, train/step,
                   and optionally val/* counterparts.
    """
    if wandb_run is None:
        return
    wandb_run.log(metrics)


# ---------------------------------------------------------------------------
# Legacy functions — kept for backward compatibility, do NOT use in new code
# ---------------------------------------------------------------------------

def log_metrics(wandb_run, metrics: Dict[str, float], split_name: str):
    if wandb_run is None:
        return
    for key, value in metrics.items():
        wandb_run.log({f"eval/{split_name}/{key}": value})


def log_figure(wandb_run, fig, key: str):
    if wandb_run is None:
        return
    import wandb
    wandb_run.log({key: wandb.Image(fig_to_pil(fig))})


def log_video(wandb_run, mp4_path: Optional[str], key: str, pd_result=None):
    if wandb_run is None:
        return
    if mp4_path is None or not os.path.isfile(mp4_path):
        return
    import wandb
    wandb_run.log({key: wandb.Video(mp4_path, fps=30, format="mp4")})
    if pd_result is not None:
        wandb_run.log({
            f"{key}/openness": pd_result.openness,
            f"{key}/steps": pd_result.steps,
        })


def log_video_results(wandb_run, video_results: dict, key_prefix: str = "videos"):
    if wandb_run is None:
        return
    for name, (mp4_path, pd_result) in video_results.items():
        log_video(wandb_run, mp4_path, f"{key_prefix}/{name}", pd_result)


def log_composite_video_results(
    wandb_run, composite_results: dict, key_prefix: str = "composite_videos",
):
    if wandb_run is None:
        return
    import wandb
    for key_pair, value in composite_results.items():
        if value is None or value[0] is None:
            continue
        mp4_path, (result_a, result_b) = value
        name_a, name_b = key_pair
        key = f"{key_prefix}/{name_a}_{name_b}"
        if os.path.isfile(mp4_path):
            wandb_run.log({key: wandb.Video(mp4_path, fps=30, format="mp4")})
        if result_a is not None:
            wandb_run.log({
                f"{key}/openness_a": result_a.openness,
                f"{key}/steps_a": result_a.steps,
            })
        if result_b is not None:
            wandb_run.log({
                f"{key}/openness_b": result_b.openness,
                f"{key}/steps_b": result_b.steps,
            })


def log_triple_composite_video_results(
    wandb_run, triple_results: dict, key_prefix: str = "triple_composite_videos",
):
    if wandb_run is None:
        return
    import wandb
    for key_triple, value in triple_results.items():
        if value is None or value[0] is None:
            continue
        mp4_path, (result_a, result_b, result_c) = value
        name_a, name_b, name_c = key_triple
        key = f"{key_prefix}/{name_a}_{name_b}_{name_c}"
        if os.path.isfile(mp4_path):
            wandb_run.log({key: wandb.Video(mp4_path, fps=30, format="mp4")})
        if result_a is not None:
            wandb_run.log({
                f"{key}/openness_a": result_a.openness,
                f"{key}/steps_a": result_a.steps,
            })
        if result_b is not None:
            wandb_run.log({
                f"{key}/openness_b": result_b.openness,
                f"{key}/steps_b": result_b.steps,
            })
        if result_c is not None:
            wandb_run.log({
                f"{key}/openness_c": result_c.openness,
                f"{key}/steps_c": result_c.steps,
            })


def log_html(wandb_run, html: Optional[str], key: str):
    if wandb_run is None or html is None:
        return
    import wandb
    wandb_run.log({key: wandb.Html(html)})


def log_summary(wandb_run, all_metrics: Dict[str, Dict], extra: Optional[Dict] = None):
    if wandb_run is None:
        return
    for split_name, metrics in all_metrics.items():
        for k, v in metrics.items():
            wandb_run.summary[f"{split_name}/{k}"] = v
    if extra:
        for k, v in extra.items():
            wandb_run.summary[k] = v
