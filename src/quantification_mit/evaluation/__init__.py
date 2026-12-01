"""Unified evaluation pipeline for Beta-VAE and CVAE models.

Usage:
    from quantification_mit.evaluation import (
        BetaVAEAdapter, CVAEAdapter,
        compute_split_metrics,
        make_z0_scatter_fig, make_reconstruction_grid_fig, make_generation_grid_fig,
        simulate_videos, build_explorer_html,
        log_metrics, log_figure, log_video_results, log_html, log_summary,
        make_loader,
    )
"""

from .adapters import BetaVAEAdapter, BetaVAEStateAdapter, CVAEAdapter, CVAEStateAdapter
from .metrics import compute_split_metrics
from .plots import make_z0_scatter_fig, make_reconstruction_grid_fig, make_generation_grid_fig
from .simulation import (
    simulate_videos, simulate_gt_videos, simulate_state_replay_videos,
    simulate_composite_videos, simulate_triple_composite_videos,
    # The WBIK lane -- the RoboCasa controller being kept. Replays each row at
    # its NATIVE length, so it must be given one (see contracts.adapt).
    simulate_wbik_videos,
)
from .explorer import build_explorer_html, build_composite_explorer_html, build_triple_composite_explorer_html, build_action_vs_trajectory_html
from .wandb_logger import (
    log_evaluation, log_training_step,
    # Legacy — kept for backward compat, use log_evaluation() in new code
    log_metrics, log_figure, log_video_results, log_composite_video_results,
    log_triple_composite_video_results, log_html, log_summary,
)
from .common import fig_to_pil, make_loader, make_state_loader
