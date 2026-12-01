# scripts/train_conv1d_model.py
"""Training script for Conv1DBetaVAE (1D convolutional VAE for trajectories)."""

# --- Headless rendering setup (must precede any mujoco import) ---
import os, ctypes, pathlib
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
# Conda's libstdc++ is too old for system libOSMesa (needs GLIBCXX_3.4.30).
# Preload the system version so OSMesa's LLVM dependency resolves correctly.
_sys_libstdcpp = pathlib.Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
if _sys_libstdcpp.exists():
    ctypes.CDLL(str(_sys_libstdcpp), mode=ctypes.RTLD_GLOBAL)
# -----------------------------------------------------------------

import base64
import io
import random
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
import wandb

from quantification_mit.checkpoint import (
    CheckpointMeta, save_checkpoint, update_metrics,
)
from quantification_mit.contracts import TrajectorySpec
from quantification_mit.data import Traj3DDataset
from quantification_mit.model import Conv1DBetaVAE
from quantification_mit.data_state import Traj3DStateDataset, Traj3DStateRankDataset
from quantification_mit.trainer import train_vae as train_conv1d_model


def _traj_spec_for(cfg, data_path):
    """Work out what this run's trajectories MEAN, without guessing.

    Anything the config states explicitly wins. Otherwise `door_order` is read
    from the NPZ -- the converter writes it, so it is a fact, not an inference.
    Older NPZs predate the key and simply leave it None; a wrong order fails
    SILENTLY downstream (it returns wrong native lengths), so None is the honest
    answer and never a guess.
    """
    overrides = dict(cfg.get("data", {}).get("traj_spec", {}) or {})
    if "order" not in overrides:
        try:
            d = np.load(data_path, allow_pickle=True)
            if "door_order" in d.files:
                overrides["order"] = str(np.atleast_1d(d["door_order"])[0])
        except Exception:
            pass
    return TrajectorySpec(**overrides)

def _device_from_cfg(s: str):
    if s == "cpu":
        return torch.device("cpu")
    if s == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _infer_TD(npz_path: str):
    """Infer T and D dimensions from the data"""
    d = np.load(npz_path, allow_pickle=True)
    if "trajectories" not in d.files:
        raise KeyError(f"'trajectories' key not found. Found keys: {list(d.files)}")
    trajs = d["trajectories"]
    if trajs.ndim == 3:
        _, T, D = trajs.shape
        return int(T), int(D)
    else:
        raise ValueError(f"Expected 3D trajectories, got shape: {trajs.shape}")

def _safe_model_path(save_dir: str, name_template: str, beta: float, rank_dim: int, 
                     variant: str = "", auto_increment: bool = True) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    base = name_template.format(beta=int(beta), rank_dim=rank_dim)
    if variant:
        base = f"{base}_{variant}"
    path = Path(save_dir) / f"{base}.pt"
    if not auto_increment:
        return str(path)
    k = 1
    while path.exists():
        path = Path(save_dir) / f"{base}_{k}.pt"
        k += 1
    return str(path)

def main(cfg_path="configs/train/conv1d_vae.yaml", no_wandb=False):
    # Load config
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Setup wandb
    use_wandb = not no_wandb
    wcfg = cfg.get("wandb", {})
    stem = Path(cfg["data"]["path"]).stem
    beta_val = cfg['model'].get('beta', 4)
    free_bits_val = float(cfg['train'].get('free_bits', 0.0))
    latent_dim_val = int(cfg['model'].get('latent_dim', 32))
    rank_dim_val = int(cfg['train'].get('rank_dim', 0))
    # Build short, readable run name from data stem
    # Strip suffixes like _t50_train, _t50_val, _t50_test from the stem
    import re
    short_stem = re.sub(r'_t\d+_(train|val|test)$', '', stem)
    name_parts = [short_stem]
    if free_bits_val > 0:
        name_parts.append(f"fb{free_bits_val}")
    if latent_dim_val != 32:
        name_parts.append(f"lat{latent_dim_val}")
    if rank_dim_val != 0:
        name_parts.append(f"rank{rank_dim_val}")
    rank_loss_type_val = cfg['train'].get('rank_loss_type', 'proportional')
    if rank_loss_type_val != "proportional":
        name_parts.append(f"rl-{rank_loss_type_val}")
    run_name = "-".join(name_parts) + "-train"

    # Infer task name from data stem (e.g. "door_open", "window_open", "drawer_close")
    stem_parts = stem.split("_")
    task_tag = f"{stem_parts[0]}-{stem_parts[1]}" if len(stem_parts) >= 2 else stem

    # Build tags
    tags = [task_tag, f"beta{beta_val}", "conv1d"]
    if free_bits_val > 0:
        tags.append(f"fb{free_bits_val}")
    else:
        tags.append("no-fb")
    if latent_dim_val != 32:
        tags.append(f"lat{latent_dim_val}")

    # Allow explicit wandb.name override in config
    if wcfg.get("name"):
        run_name = wcfg["name"]

    if use_wandb:
        wandb.init(
            entity=wcfg.get("entity"),
            project=wcfg.get("project", "quantification-mit"),
            name=run_name,
            config=cfg,
            tags=tags,
            group=wcfg.get("group", None),
        )
        # Use gradient steps as x-axis for all train/val metric charts
        wandb.define_metric("train/step")
        wandb.define_metric("train/*", step_metric="train/step")
        wandb.define_metric("val/*", step_metric="train/step")
    else:
        print("[INFO] wandb disabled (--no_wandb flag)")
    
    # Set seed
    _set_seed(int(cfg.get("seed", 42)))
    device = _device_from_cfg(cfg.get("device", "auto"))
    print(f"Using device: {device}")
    
    # Load data
    dcfg = cfg["data"]
    data_path = str(Path(dcfg["path"]).expanduser())
    batch_size = int(dcfg.get("batch_size", 128))
    num_workers = int(dcfg.get("num_workers", 0))
    shuffle = bool(dcfg.get("shuffle", True))
    
    print(f"[CWD]        {Path.cwd()}")
    print(f"Loading data: {data_path}")
    
    if not Path(data_path).is_file():
        raise FileNotFoundError(f"Data file not found: {data_path}\nFix 'data.path' in {cfg_path}")
    
    # Peek at data
    dpeek = np.load(data_path, allow_pickle=True)
    print(f"[NPZ KEYS]   {list(dpeek.files)}")
    for k in dpeek.files:
        v = dpeek[k]
        shp = getattr(v, "shape", None)
        print(f"  - {k:16s} shape={shp}")
    
    # Create dataset (keeps 3D structure for Conv1D model, always standardized)
    condition_keys = cfg.get("data", {}).get("condition_keys", None)
    # rank_label_separate: openness travels on its own RAW channel instead of being
    # dug out of condition[0] (which is standardized). Required if `openness` is not
    # in condition_keys, and fixes the 30%-of-ranking-pairs loss either way.
    rank_label_separate = bool(cfg.get("data", {}).get("rank_label_separate", False))
    _StateDS = Traj3DStateRankDataset if rank_label_separate else Traj3DStateDataset
    if condition_keys:
        dataset = _StateDS(data_path, condition_keys=condition_keys)
        print(f"[STATE COND] condition_keys={condition_keys}, condition_dim={dataset.condition_dim}")
        print(f"[RANK LABEL] {'separate raw channel' if rank_label_separate else 'condition[0] (LEGACY)'}")
        if not rank_label_separate and "openness" not in condition_keys:
            raise ValueError(
                "condition_keys does not contain 'openness' but rank_label_separate "
                "is false. The trainer would take the ranking label from "
                f"condition[0] = {condition_keys[0]!r}, which is NOT openness. "
                "Set data.rank_label_separate: true.")
    else:
        dataset = Traj3DDataset(data_path)
    train_stats = dataset.get_stats()
    print(f"[STANDARDIZE] Per-dimension mean: {train_stats['mean'].numpy()}")
    print(f"[STANDARDIZE] Per-dimension std:  {train_stats['std'].numpy()}")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    print(f"Dataset size: {len(dataset)}")
    
    # Infer dimensions
    T_data, D_data = _infer_TD(data_path)
    mcfg = cfg["model"]
    T_cfg = mcfg.get("seq_len", "auto")
    D_cfg = mcfg.get("feature_dim", "auto")
    T = T_data if T_cfg == "auto" else int(T_cfg)
    D = D_data if D_cfg == "auto" else int(D_cfg)
    
    if T != T_data or D != D_data:
        print(f"[WARN] Config seq_len/feature_dim = ({T},{D}) but data is ({T_data},{D_data})")
        print(f"       Using data dimensions: ({T_data},{D_data})")
        T, D = T_data, D_data
    
    # Create model
    beta = float(mcfg.get("beta", 4.0))
    condition_dim = int(mcfg.get("condition_dim", 0))
    if condition_keys and condition_dim == 0:
        condition_dim = dataset.condition_dim
    model = Conv1DBetaVAE(
        seq_len=T,
        feature_dim=D,
        latent_dim=int(mcfg.get("latent_dim", 32)),
        beta=beta,
        condition_dim=condition_dim,
    ).to(device)

    # Bake standardization stats into model buffers (saved in checkpoint)
    if condition_keys:
        model.set_stats(train_stats['mean'], train_stats['std'],
                        train_stats.get('cond_mean'), train_stats.get('cond_std'))
    else:
        model.set_stats(train_stats['mean'], train_stats['std'])

    print(f"Model: Conv1DBetaVAE")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Derived once, from objects that already exist -- never hand-written.
    # Written as a `<name>.meta.json` sidecar beside EVERY checkpoint saved
    # below, so evaluation no longer has to be told --condition_keys by hand.
    ckpt_meta = CheckpointMeta.from_training(
        cfg, model, config_path=cfg_path,
        wandb_run=(wandb.run if use_wandb else None),
        traj_spec=_traj_spec_for(cfg, data_path),
    )
    print(f"[META] condition_keys={ckpt_meta.condition_keys} "
          f"traj_spec.order={ckpt_meta.traj_spec.order} "
          f"frame={ckpt_meta.traj_spec.frame}")
    
    # Train parameters
    tcfg = cfg["train"]
    epochs = int(tcfg["epochs"])
    print_every = int(tcfg.get("print_every", 500))
    rank_dim = int(tcfg.get("rank_dim", 0))
    lambda_rank = float(tcfg.get("lambda_rank", 0.0))
    
    if lambda_rank > 0.0 and len(dataset) < 2:
        raise ValueError(f"Ranking enabled (lambda_rank={lambda_rank}) but dataset has only N={len(dataset)} samples.")
    
    # --- Validation dataloader (optional) ---
    val_dataloader = None
    val_data_path = cfg.get("data", {}).get("val_path", None)
    if val_data_path is None:
        # Auto-detect: replace _train.npz with _val.npz
        train_path_str = str(data_path)
        if "_train.npz" in train_path_str:
            candidate = train_path_str.replace("_train.npz", "_val.npz")
            if Path(candidate).is_file():
                val_data_path = candidate
                print(f"Auto-detected val data: {val_data_path}")

    if val_data_path and Path(val_data_path).is_file():
        if condition_keys:
            val_dataset = _StateDS(val_data_path, condition_keys=condition_keys, stats=train_stats)
        else:
            val_dataset = Traj3DDataset(val_data_path, stats=train_stats)
        val_dataloader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        print(f"Validation dataset size: {len(val_dataset)}")
    else:
        print("No validation data found — skipping val tracking.")

    # --- Test dataloader (optional) ---
    test_dataloader = None
    test_data_path = cfg.get("data", {}).get("test_path", None)
    if test_data_path is None:
        test_data_path = str(data_path).replace("_train.npz", "_test.npz")
    if Path(test_data_path).is_file():
        if condition_keys:
            test_dataset = _StateDS(test_data_path, condition_keys=condition_keys, stats=train_stats)
        else:
            test_dataset = Traj3DDataset(test_data_path, stats=train_stats)
        test_dataloader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        print(f"Test dataset size: {len(test_dataset)}")
    else:
        print("No test data found — skipping test evaluation.")

    # Save config
    scfg = cfg.get("save", {})
    save_dir = scfg.get("dir", "models")
    variant = scfg.get("variant", "")
    auto_inc = bool(scfg.get("auto_increment", True))

    num_traj = len(dataset)
    num_batches = len(dataloader)
    train_steps = epochs * num_batches
    prefix = f"{stem}_N{num_traj}_steps{train_steps}_"

    base_template = scfg.get("name_template", "conv1d_beta{beta}_rank{rank_dim}")
    save_name = prefix + base_template.format(beta=int(beta), rank_dim=rank_dim)
    if variant:
        save_name = f"{save_name}_{variant}"

    val_every = int(tcfg.get("val_every", 500))
    log_every = int(tcfg.get("log_every", val_every))
    eval_plot_every = int(tcfg.get("eval_plot_every", 5000))
    eval_video_every = int(tcfg.get("eval_video_every", 20000))

    # --- Build periodic eval callback for visual logging ---
    import sys
    ROOT = Path(__file__).resolve().parent.parent

    from quantification_mit.analysis.encoding import encode_to_Z, encode_mu_batch, normalize_latent
    from quantification_mit.analysis.generation import (
        z0_quantile_targets, prepare_gen_and_anchor_continuous,
    )
    from quantification_mit.analysis.reconstruction import reconstruct_dataset

    def _fig_to_pil(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        img = Image.open(buf).copy()
        buf.close()
        return img

    def _make_recon_grid(model_ref, loader, split_name, epoch):
        """Make reconstruction grid figure for a given split."""
        from quantification_mit.analysis.visualization.trajectory import (
            _plot_traj_3d, _collect_points_for_equal_3d, _set_equal_3d,
        )
        n_recon = 12
        recon_results = reconstruct_dataset(model_ref, loader, device, n_plot=n_recon)
        X_gt_np = np.asarray(recon_results["X"])
        X_rec_np = np.asarray(recon_results["X_recon"])
        MSE_all = recon_results["MSE_all"]
        if X_gt_np.ndim == 2:
            N_r, FD = X_gt_np.shape
            T_r = FD // 6
            X_gt_np = X_gt_np.reshape(N_r, T_r, 6)
            X_rec_np = X_rec_np.reshape(N_r, T_r, 6)
        X_gt_np = model_ref.denormalize(torch.from_numpy(X_gt_np)).numpy()
        X_rec_np = model_ref.denormalize(torch.from_numpy(X_rec_np)).numpy()
        n_show = min(n_recon, len(X_gt_np))
        ncols = 3
        nrows = int(np.ceil(n_show / ncols))
        fig_r = plt.figure(figsize=(6 * ncols, 5.5 * nrows))
        axs_r = [fig_r.add_subplot(nrows, ncols, i + 1, projection="3d")
                  for i in range(nrows * ncols)]
        all_trajs = []
        for i in range(n_show):
            all_trajs.extend([X_gt_np[i], X_rec_np[i]])
        for i in range(n_show):
            ax = axs_r[i]
            _plot_traj_3d(ax, X_gt_np[i], pos_cols=(0,1,2), color="blue", lw=2, ls="-", label="GT")
            _plot_traj_3d(ax, X_rec_np[i], pos_cols=(0,1,2), color="red", lw=1.8, ls="--", label="Recon")
            ax.set_title(f"Sample {i} (MSE: {MSE_all[i]:.4f})", fontsize=11, fontweight="bold")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            ax.grid(True, alpha=0.15)
            if i == 0:
                ax.legend(loc="upper left", fontsize=9)
        for j in range(n_show, len(axs_r)):
            axs_r[j].axis("off")
        xs, ys, zs = _collect_points_for_equal_3d(all_trajs, (0,1,2))
        for ax in axs_r[:n_show]:
            _set_equal_3d(ax, xs, ys, zs)
        fig_r.suptitle(f"Reconstruction ({split_name}) — epoch {epoch}", y=0.98, fontsize=14, fontweight="bold")
        fig_r.tight_layout()
        return fig_r

    def _make_z0_scatter(model_ref, loader, split_name, epoch):
        """Make z0 vs openness scatter for a given split."""
        Z, y = encode_to_Z(model_ref, loader, device)
        z0_norm = normalize_latent(Z[:, 0].astype(float))
        y_pct = (y * 100.0).astype(float)
        fig_s, ax_s = plt.subplots(figsize=(8, 5))
        ax_s.scatter(z0_norm, y_pct, s=20, alpha=0.6, edgecolors="none")
        ax_s.set_xlabel("Latent z0 (normalized)")
        ax_s.set_ylabel("Openness (%)")
        ax_s.set_xlim(-0.05, 1.05); ax_s.set_ylim(-10, 110)
        ax_s.set_title(f"z0 vs Openness ({split_name}) — epoch {epoch}")
        ax_s.grid(True, linestyle=":", alpha=0.3)
        fig_s.tight_layout()
        return fig_s

    def _make_gen_grid(model_ref, loader, n_dataset, split_name, epoch):
        """Make generation grid figure for a given split. Returns (fig, pack, z0_tgts, Xg, X_hl, y_arr)."""
        from quantification_mit.analysis.visualization.trajectory import (
            _plot_traj_3d as _gen_plot_3d,
            _collect_points_for_equal_3d as _gen_collect,
            _set_equal_3d as _gen_set_eq,
        )
        MU, X_arr = encode_mu_batch(loader, model_ref, n_dataset, device, D=D)
        # Collect openness labels for anchor lookup
        # split_batch, not `for _, yb in loader`: on a 3-tuple loader that unpack
        # raises, and on a legacy state loader it yields the whole condition
        # vector where an openness column is wanted for the anchor lookup.
        from quantification_mit.data import split_batch
        y_arr = np.concatenate(
            [split_batch(b, model_ref)[2].numpy() for b in loader])
        from quantification_mit.evaluation.common import EVAL_QUANTILES
        z0_tgts = z0_quantile_targets(MU, dim=0, qs=EVAL_QUANTILES)
        pack = prepare_gen_and_anchor_continuous(
            model=model_ref, Z_tr=MU, Xtr=X_arr, fixed_dim=0,
            z0_targets=z0_tgts, n_gen_per_target=8, D=D,
            device=device, rng_seed=1234,
        )
        Xg = pack["Xg"]
        X_hl = pack["X_hl"]
        for _k in list(Xg.keys()):
            Xg[_k] = model_ref.denormalize(
                torch.from_numpy(np.asarray(Xg[_k]))).numpy()
            X_hl[_k] = model_ref.denormalize(
                torch.from_numpy(np.asarray(X_hl[_k]))).numpy()
        targets = list(z0_tgts.keys())
        n_t = len(targets)
        nrows_g = int(np.ceil(n_t / 3))
        fig_g = plt.figure(figsize=(18, 5.5 * nrows_g))
        axs_g = [fig_g.add_subplot(nrows_g, 3, i + 1, projection="3d") for i in range(nrows_g * 3)]
        all_grp = []
        for i, k in enumerate(targets):
            ax = axs_g[i]
            gt = np.asarray(X_hl[k])
            gen = np.asarray(Xg[k])[:5]
            _gen_plot_3d(ax, gt, pos_cols=(0,1,2), color="blue", lw=2.2, ls="-", label="GT")
            first = True
            for t in gen:
                _gen_plot_3d(ax, t, pos_cols=(0,1,2), color="red", lw=1.6, ls="--",
                             label="Generated" if first else None)
                first = False
            ax.set_title(f"{k} (z0={z0_tgts[k]:.3f})", fontsize=11, fontweight="bold")
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
            ax.grid(True, alpha=0.15)
            if i == 0:
                ax.legend(loc="upper left", fontsize=9)
            all_grp += [gt, gen]
        for j in range(n_t, len(axs_g)):
            axs_g[j].axis("off")
        xs_g, ys_g, zs_g = _gen_collect(all_grp, (0,1,2))
        for ax in axs_g[:n_t]:
            _gen_set_eq(ax, xs_g, ys_g, zs_g)
        fig_g.suptitle(f"Generation ({split_name}) — epoch {epoch}", y=0.98, fontsize=14, fontweight="bold")
        fig_g.tight_layout()
        return fig_g, pack, z0_tgts, Xg, X_hl, y_arr

    def _record_split_videos(split_name, split_data_path, pack, z0_tgts, Xg, epoch, record_fn, task_name,
                             quantiles=None):
        """Record simulation videos for a split. Returns dict of q_name -> (mp4_path, result).

        Args:
            quantiles: List of quantile names to record (e.g. ["q30", "q50", "q70"]).
                       If None, records all available quantiles.
        """
        from quantification_mit.envs.registry import get_object_positions_from_npz
        split_npz = np.load(split_data_path, allow_pickle=True)
        obj_positions = get_object_positions_from_npz(split_npz, task_name)
        meta_seed = split_npz["meta_seed"] if "meta_seed" in split_npz.files else None
        meta_qpos0 = split_npz["meta_qpos0"] if "meta_qpos0" in split_npz.files else None
        meta_qvel0 = split_npz["meta_qvel0"] if "meta_qvel0" in split_npz.files else None

        video_dir_ep = str(ROOT / "experiments" / "videos" / f"beta{int(beta)}" / f"epoch{epoch}" / split_name)
        os.makedirs(video_dir_ep, exist_ok=True)

        if quantiles is None:
            from quantification_mit.evaluation.common import EVAL_QUANTILES
            quantiles = [f"q{int(q*100)}" for q in EVAL_QUANTILES]

        results = {}
        for q_name in quantiles:
            if q_name not in z0_tgts:
                continue
            gen_batch = np.asarray(Xg[q_name])
            anchor_idx = pack["idx_hl"][q_name]
            batch_mean = gen_batch.mean(axis=0)
            dists = np.linalg.norm((gen_batch - batch_mean).reshape(len(gen_batch), -1), axis=1)
            traj = gen_batch[int(np.argmin(dists))]

            obj_pos = obj_positions[anchor_idx] if obj_positions is not None else None
            seed_val = int(meta_seed[anchor_idx]) if meta_seed is not None else 0
            qpos0 = np.asarray(meta_qpos0[anchor_idx]) if meta_qpos0 is not None else None
            qvel0 = np.asarray(meta_qvel0[anchor_idx]) if meta_qvel0 is not None else None

            mp4_path = os.path.join(video_dir_ep, f"{q_name}.mp4")
            # Build task-specific kwargs
            from quantification_mit.envs.registry import get_task_config, TASK_CONFIGS
            task_cfg = get_task_config(task_name) if task_name in TASK_CONFIGS else {}
            is_robosuite = task_cfg.get("env_type") == "robosuite"
            if is_robosuite:
                kw = {"task_name": task_name}
            elif task_name == "door-open":
                kw = {"door_pos": obj_pos}
            else:
                kw = {"obj_pos": obj_pos}
            try:
                result = record_fn(
                    traj, mp4_path, seed=seed_val,
                    qpos0=qpos0, qvel0=qvel0, fps=60, verbose=False, **kw,
                )
                results[q_name] = (mp4_path, result)
                print(f"    Video {split_name}/{q_name}: openness={result.openness:.3f}")
            except Exception as e:
                print(f"    Video {split_name}/{q_name}: FAILED — {e}")
                results[q_name] = (None, None)
        return results

    def _build_explorer_html(split_name, sdata, split_vids, epoch):
        """Build an interactive HTML widget with a z0 percentile slider.

        Shows a 3D trajectory plot (GT anchor + generated) side-by-side with
        the MuJoCo simulation video, plus info cards for z0 value, anchor
        openness, and sim openness. All media is base64-embedded so the
        widget is fully self-contained in wandb.
        """
        from quantification_mit.analysis.visualization.trajectory import (
            _plot_traj_3d as _exp_plot_3d,
        )

        from quantification_mit.evaluation.common import EVAL_QUANTILES
        quantiles = [f"q{int(q*100)}" for q in EVAL_QUANTILES]
        available_qs = [q for q in quantiles if q in sdata["z0_tgts"]]
        if not available_qs:
            return None

        # --- gather per-quantile data ---
        entries = {}
        for q_name in available_qs:
            pct = int(q_name[1:])
            z0_val = sdata["z0_tgts"][q_name]
            anchor_idx = sdata["pack"]["idx_hl"][q_name]
            anchor_open = round(float(sdata["y_arr"][anchor_idx]) * 100, 1)

            # trajectory figure → base64 PNG
            gen_batch = np.asarray(sdata["Xg"][q_name])
            gt = np.asarray(sdata["X_hl"][q_name])
            fig_exp = plt.figure(figsize=(6, 5))
            ax_exp = fig_exp.add_subplot(111, projection="3d")
            _exp_plot_3d(ax_exp, gt, pos_cols=(0, 1, 2),
                         color="#3b82f6", lw=2.2, ls="-", label="GT anchor")
            first = True
            for t in gen_batch[:5]:
                _exp_plot_3d(ax_exp, t, pos_cols=(0, 1, 2),
                             color="#ef4444", lw=1.4, ls="--",
                             label="Generated" if first else None)
                first = False
            ax_exp.set_xlabel("x"); ax_exp.set_ylabel("y"); ax_exp.set_zlabel("z")
            ax_exp.legend(loc="upper left", fontsize=8)
            ax_exp.grid(True, alpha=0.15)
            fig_exp.tight_layout()
            buf = io.BytesIO()
            fig_exp.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode()
            buf.close()
            plt.close(fig_exp)

            # video → base64 MP4
            vid_b64 = None
            sim_open = None
            sim_steps = None
            vid_path, vid_result = split_vids.get(q_name, (None, None))
            if vid_path and os.path.isfile(vid_path):
                with open(vid_path, "rb") as vf:
                    vid_b64 = base64.b64encode(vf.read()).decode()
                if vid_result:
                    sim_open = round(vid_result.openness * 100, 1)
                    sim_steps = vid_result.steps

            entries[pct] = dict(z0=z0_val, anchor=anchor_open,
                                img=img_b64, vid=vid_b64,
                                sim_open=sim_open, sim_steps=sim_steps)

        pcts = sorted(entries.keys())
        default = 50 if 50 in entries else pcts[len(pcts) // 2]

        # --- build HTML fragments ---
        img_tags, vid_tags, info_tags = "", "", ""
        for p in pcts:
            e = entries[p]
            vis = "flex" if p == default else "none"
            img_tags += (
                f'<img id="img-{p}" class="media" '
                f'style="display:{vis}" '
                f'src="data:image/png;base64,{e["img"]}"/>\n')
            if e["vid"]:
                vid_tags += (
                    f'<video id="vid-{p}" class="media" '
                    f'style="display:{vis}" controls loop '
                    f'src="data:video/mp4;base64,{e["vid"]}"></video>\n')
            else:
                vid_tags += (
                    f'<div id="vid-{p}" class="media no-vid" '
                    f'style="display:{vis}">No simulation video</div>\n')

            sim_html = ""
            if e["sim_open"] is not None:
                sim_html = (
                    f'<div class="card accent">'
                    f'<div class="card-label">Sim Openness</div>'
                    f'<div class="card-value">{e["sim_open"]}%</div></div>'
                    f'<div class="card">'
                    f'<div class="card-label">Sim Steps</div>'
                    f'<div class="card-value">{e["sim_steps"]}</div></div>')
            info_tags += (
                f'<div id="info-{p}" class="info-row" '
                f'style="display:{vis}">'
                f'<div class="card">'
                f'<div class="card-label">z\u2080 value</div>'
                f'<div class="card-value">{e["z0"]:.3f}</div></div>'
                f'<div class="card">'
                f'<div class="card-label">Anchor Openness</div>'
                f'<div class="card-value">{e["anchor"]}%</div></div>'
                f'{sim_html}</div>\n')

        ticks = "".join(f'<span class="tick">{p}</span>' for p in pcts)
        pct_js = ",".join(str(p) for p in pcts)

        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:#0d1117;color:#c9d1d9;padding:28px 20px}}
.wrap{{max-width:1100px;margin:0 auto}}
h2{{text-align:center;color:#58a6ff;font-size:22px;margin-bottom:4px}}
.sub{{text-align:center;color:#8b949e;font-size:13px;margin-bottom:28px}}
/* --- slider --- */
.slider-box{{text-align:center;margin-bottom:24px}}
.pct-big{{font-size:48px;font-weight:800;color:#58a6ff;line-height:1.1}}
.pct-big small{{font-size:15px;font-weight:400;color:#8b949e;margin-left:6px}}
input[type=range]{{-webkit-appearance:none;width:82%;height:6px;
  background:#21262d;border-radius:3px;outline:none;margin:14px 0 4px}}
input[type=range]::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;
  height:22px;background:#58a6ff;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(88,166,255,.45)}}
.tick-row{{display:flex;justify-content:space-between;width:82%;margin:0 auto;
  font-size:11px;color:#484f58}}
/* --- media row --- */
.media-row{{display:flex;gap:16px;justify-content:center;align-items:flex-start;
  flex-wrap:wrap;margin-bottom:20px}}
.media{{max-width:500px;width:48%;border-radius:10px;border:1px solid #30363d}}
video.media{{background:#161b22}}
.no-vid{{display:flex;align-items:center;justify-content:center;
  height:320px;color:#484f58;font-size:14px;background:#161b22;border-radius:10px;
  border:1px solid #30363d}}
/* --- info cards --- */
.info-row{{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;
  padding:12px 20px;text-align:center;min-width:130px}}
.card-label{{font-size:11px;color:#8b949e;text-transform:uppercase;
  letter-spacing:.5px;margin-bottom:4px}}
.card-value{{font-size:22px;font-weight:700;color:#c9d1d9}}
.card.accent .card-value{{color:#3fb950}}
</style></head><body>
<div class="wrap">
<h2>Generation Explorer &mdash; {split_name}</h2>
<div class="sub">epoch {epoch} &middot; drag the slider to explore generated
trajectories at different z\u2080 quantiles</div>

<div class="slider-box">
  <div class="pct-big">p<span id="pv">{default}</span><small>z\u2080 percentile</small></div>
  <input type="range" min="{pcts[0]}" max="{pcts[-1]}" step="10"
         value="{default}" oninput="go(this.value)">
  <div class="tick-row">{ticks}</div>
</div>

<div class="media-row">
{img_tags}
{vid_tags}
</div>

<div style="display:flex;justify-content:center">
{info_tags}
</div>

</div>
<script>
var P=[{pct_js}];
function go(v){{
  document.getElementById('pv').textContent=v;
  P.forEach(function(p){{
    var show=p==v;
    ['img-','vid-','info-'].forEach(function(pre){{
      var el=document.getElementById(pre+p);
      if(!el)return;
      el.style.display=show?(el.tagName==='DIV'?'flex':''):'none';
      if(el.tagName==='VIDEO'&&!show)el.pause();
    }});
  }});
}}
</script>
</body></html>"""
        return html

    def periodic_eval(model_ref, epoch, include_video=False):
        """Periodic visual evaluation: reconstruction grid, generation grid,
        and optional simulation videos with generation explorer table.
        Runs on train, val, and test splits."""
        from quantification_mit.evaluation import log_evaluation

        model_ref.eval()
        print(f"\n  [EVAL epoch={epoch}] Generating plots ...")

        # Build loaders for each split
        splits = [("train", DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
                   data_path, len(dataset))]
        if val_dataloader is not None:
            splits.append(("val", val_dataloader, val_data_path, len(val_dataset)))
        if test_dataloader is not None:
            splits.append(("test", test_dataloader, test_data_path, len(test_dataset)))

        # Store generation packs for explorer tables (train + test)
        split_gen_data = {}  # split_name -> {pack, z0_tgts, Xg, X_hl, y_arr}
        all_video_results = {}

        wandb_run = wandb.run if use_wandb else None

        for split_name, loader, split_path, n_ds in splits:
            print(f"  [EVAL] Processing {split_name} split ...")

            # Reconstruction grid
            fig_r = _make_recon_grid(model_ref, loader, split_name, epoch)

            # z0 vs openness scatter
            fig_s = _make_z0_scatter(model_ref, loader, split_name, epoch)

            # Generation grid
            fig_g, pack, z0_tgts, Xg, X_hl, y_arr = _make_gen_grid(
                model_ref, loader, n_ds, split_name, epoch)

            # Store generation data for explorer widgets (all splits)
            split_gen_data[split_name] = {
                "pack": pack, "z0_tgts": z0_tgts,
                "Xg": Xg, "X_hl": X_hl, "y_arr": y_arr,
            }

            # Simulation videos (expensive — only at eval_video_every)
            if include_video:
                print(f"  [EVAL epoch={epoch}] Recording {split_name} simulation videos ...")
                try:
                    from quantification_mit.envs.registry import detect_task_from_npz
                    from quantification_mit.evaluation.common import get_video_recorder
                    task_name = detect_task_from_npz(data_path)
                    record_trajectory_with_pd = get_video_recorder(task_name)

                    # Record all 9 quantiles for all splits (explorer widgets)
                    q_list = None
                    vid_results = _record_split_videos(
                        split_name, split_path, pack, z0_tgts, Xg, epoch,
                        record_trajectory_with_pd, task_name, quantiles=q_list)
                    all_video_results[split_name] = vid_results
                except Exception as e:
                    print(f"  [WARN] Video recording failed for {split_name}: {e}")

            # Build explorer HTML for this split (only when videos are available)
            explorer_html = None
            if include_video:
                sdata = split_gen_data[split_name]
                split_vids = all_video_results.get(split_name, {})
                print(f"  [EVAL epoch={epoch}] Building {split_name} interactive explorer ...")
                try:
                    explorer_html = _build_explorer_html(
                        split_name, sdata, split_vids, epoch)
                except Exception as e:
                    print(f"  [WARN] {split_name} explorer widget failed: {e}")

            # Log all artifacts for this split via log_evaluation()
            log_evaluation(
                wandb_run,
                scatter_fig=fig_s,
                recon_fig=fig_r,
                gen_fig=fig_g,
                explorer_html=explorer_html,
                prefix=split_name,
            )

            plt.close(fig_r)
            plt.close(fig_s)
            plt.close(fig_g)

        model_ref.train()
        print(f"  [EVAL epoch={epoch}] Done.")

    # --- bt/bt_direct: load pair indices and all trajectories ---
    rank_loss_type_str = tcfg.get("rank_loss_type", "pairwise")
    bt_kwargs = {}
    if rank_loss_type_str in ("bt", "bt_direct"):
        import json
        pair_path = dcfg.get("pair_path")
        if not pair_path or not Path(pair_path).is_file():
            raise FileNotFoundError(
                f"bt_direct mode requires 'data.pair_path' in config. Got: {pair_path}")
        with open(pair_path) as f:
            pair_data = json.load(f)
        # Support both flat list and nested {"pairs": [...]} format
        pair_list = pair_data["pairs"] if isinstance(pair_data, dict) else pair_data
        pair_indices = np.array([[p["i"], p["j"]] for p in pair_list], dtype=np.int64)
        print(f"[BT_DIRECT] Loaded {len(pair_indices)} pairs from {pair_path}")
        # Pre-load ALL standardized trajectories (and conditions, if this is a
        # state-conditioned dataset) as tensors for fast indexing
        all_traj = dataset.X  # (N, T, D) standardized
        all_cond = getattr(dataset, "conditions", None)  # (N, C) standardized, or None
        bt_kwargs = {
            "pair_indices": pair_indices,
            "all_trajectories": all_traj,
            "all_conditions": all_cond,
            "bt_pairs_per_step": int(tcfg.get("bt_pairs_per_step", 64)),
            "bt_phase2_epoch": int(tcfg.get("bt_phase2_epoch", 0)),
            "bt_joint_forward": bool(tcfg.get("bt_joint_forward", False)),
        }

    # Train model
    print(f"\nTraining Conv1DBetaVAE for {epochs} epochs...")
    print("=" * 80)

    model, best_ckpt_path = train_conv1d_model(
        model=model,
        dataloader=dataloader,
        beta=beta,
        rank_dim=rank_dim,
        lambda_rank=lambda_rank,
        lr=float(tcfg["lr"]),
        epochs=epochs,
        alpha=float(tcfg["alpha"]),
        min_gap=float(tcfg["min_gap"]),
        use_mu=not bool(tcfg.get("use_z", False)),
        grad_clip=float(tcfg["grad_clip"]),
        kl_warmup_frac=float(tcfg["kl_warmup_frac"]),
        free_bits=free_bits_val,
        rank_loss_type=rank_loss_type_str,
        print_every=print_every,
        device=device,
        log_fn=wandb.log if use_wandb else None,
        log_every=log_every,
        val_dataloader=val_dataloader,
        save_dir=save_dir,
        save_name=save_name,
        val_every=val_every,
        periodic_eval_fn=periodic_eval,
        eval_plot_every=eval_plot_every,
        eval_video_every=eval_video_every,
        meta=ckpt_meta,
        **bt_kwargs,
    )

    print("=" * 80)

    # Save final (last) model — also save as the legacy path for backward compat
    name_template = prefix + base_template
    save_path = _safe_model_path(
        save_dir, name_template, beta, rank_dim,
        variant=variant, auto_increment=auto_inc
    )

    save_checkpoint(model, save_path, ckpt_meta)
    log_data = {"model_path": save_path}
    if best_ckpt_path:
        log_data["best_model_path"] = best_ckpt_path
    if use_wandb:
        wandb.log(log_data)
    print(f"Last model saved to: {save_path}")
    if best_ckpt_path:
        print(f"Best model saved to: {best_ckpt_path}")
    print(f"(info) N={num_traj}, batches/epoch={num_batches}, epochs={epochs}, steps={train_steps}")

    # --- Final evaluation & wandb.summary ---
    print("\n[FINAL EVAL] Computing summary metrics on best checkpoint ...")
    from quantification_mit.trainer import compute_eval_metrics
    eval_model = Conv1DBetaVAE(
        seq_len=T, feature_dim=D,
        latent_dim=int(mcfg.get("latent_dim", 32)),
        beta=beta,
        condition_dim=condition_dim,
    ).to(device)
    ckpt_to_eval = best_ckpt_path if best_ckpt_path and Path(best_ckpt_path).exists() else save_path
    eval_model.load_state_dict(torch.load(ckpt_to_eval, map_location=device, weights_only=True))
    eval_model.eval()

    summary_splits = [
        ("train", DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)),
    ]
    if val_dataloader is not None:
        summary_splits.append(("val", val_dataloader))
    if test_dataloader is not None:
        summary_splits.append(("test", test_dataloader))

    all_metrics = {}
    for split_name, split_loader in summary_splits:
        metrics = compute_eval_metrics(eval_model, split_loader, device)
        if use_wandb:
            for k, v in metrics.items():
                wandb.summary[f"{split_name}/{k}"] = v
        all_metrics.update({f"{split_name}/{k}": v for k, v in metrics.items()})
        print(f"  [SUMMARY] {split_name}: recon_mse={metrics['recon_mse']:.6f} "
              f"z0_pearson={metrics['z0_pearson']:.4f} rank_acc={metrics['rank_accuracy']:.4f}")

    # Fold the scores into the sidecars, so composition can rank checkpoints
    # without loading any of them. No-op for a path that has no sidecar.
    for _p in {ckpt_to_eval, save_path, best_ckpt_path}:
        if _p and Path(_p).exists():
            update_metrics(_p, all_metrics)

    if use_wandb:
        wandb.summary["beta"] = beta
        wandb.summary["task"] = task_tag
        wandb.summary["epochs"] = epochs
        wandb.finish()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/conv1d_vae.yaml", help="Path to config file")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    args = parser.parse_args()
    main(args.config, no_wandb=args.no_wandb)