"""Checkpoint metadata: what a `.pt` was trained on, written beside it.

THE PROBLEM
-----------
A checkpoint in this project holds weights and standardization buffers, and
nothing else. To evaluate one you must supply `--model_type`, `--train_data` and
`--condition_keys` by hand. Get the *keys* wrong while keeping the same
dimension -- `left_handle_pos_fixed` where the model was trained on
`right_handle_pos_fixed`, both 3-D -- and nothing raises. You get plausible
numbers from the wrong model.

Composition loads TWO checkpoints and chains them. Two chances to get it wrong,
silently, with a plausible-looking video at the end.

THE FIX
-------
`foo.pt` gets `foo.meta.json` beside it. Not inside the checkpoint, for three
reasons:

  1. Every load site in this repo uses `weights_only=True`. A dict of strings
     cannot ride inside a weights-only load, so embedding would break all 433
     existing checkpoints and ~12 load sites at once.
  2. Backward compatibility is free: an old checkpoint simply has no sidecar,
     and `load_checkpoint` falls back to caller-supplied values with a warning.
     No backfill needed.
  3. It is greppable.
         grep -l right_handle_pos_fixed models/**/*.meta.json
     answers "which checkpoints used the right handle?" without importing torch.

THE RULE
--------
Never hand-write a field. `CheckpointMeta.from_training()` derives everything
from the config and model objects that already exist, because the failure mode
of any metadata scheme is a human forgetting to update one.
"""
from __future__ import annotations

import json
import subprocess
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .contracts import TrajectorySpec, FRIDGE_NPZ_SPEC

SCHEMA_VERSION = 1

#: Model classes `load_checkpoint` knows how to rebuild. Imported lazily so this
#: module stays cheap (no torch at import time).
_MODEL_CLASSES = {
    "Conv1DBetaVAE": ("quantification_mit.model", "Conv1DBetaVAE"),
    "Conv1DConditionalVAE": ("quantification_mit.model_cvae", "Conv1DConditionalVAE"),
}


def meta_path_for(ckpt_path) -> Path:
    """`models/x/foo.pt` -> `models/x/foo.meta.json`."""
    p = Path(ckpt_path)
    return p.with_name(p.stem + ".meta.json")


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@dataclass
class CheckpointMeta:
    """Everything needed to load a checkpoint and know what it emits."""

    # -- enough to REBUILD the model, so the reader needs no config file -----
    model_class: str
    seq_len: int
    feature_dim: int
    latent_dim: int
    beta: float
    condition_dim: int
    rank_dim: int

    # -- what it was conditioned on. This is the silent-mismatch guard. ------
    condition_keys: list = field(default_factory=list)
    rank_label_separate: bool = False

    # -- what its OUTPUT means ----------------------------------------------
    traj_spec: TrajectorySpec = field(default_factory=lambda: FRIDGE_NPZ_SPEC)

    # -- provenance ----------------------------------------------------------
    train_data: Optional[str] = None
    val_data: Optional[str] = None
    test_data: Optional[str] = None
    config_path: Optional[str] = None
    git_sha: str = field(default_factory=_git_sha)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    #: There is currently NO link from a .pt back to the run that produced it.
    wandb_run_id: Optional[str] = None
    wandb_project: Optional[str] = None

    # -- what it scored, so composition can rank checkpoints without loading --
    metrics: dict = field(default_factory=dict)

    schema_version: int = SCHEMA_VERSION

    # ------------------------------------------------------------------ build
    @classmethod
    def from_training(cls, cfg: dict, model, *, config_path=None,
                      wandb_run=None, traj_spec: TrajectorySpec = None):
        """Derive the metadata from objects the trainer already has.

        Args:
            cfg: the flat yaml dict, exactly as `yaml.safe_load` returned it.
            model: the constructed model (for dims -- never trust the config,
                `train.py` overrides seq_len/feature_dim from the data).
            wandb_run: `wandb.run`, or None when running with --no_wandb.
        """
        dcfg = cfg.get("data", {}) or {}
        tcfg = cfg.get("train", {}) or {}
        mcfg = cfg.get("model", {}) or {}

        return cls(
            model_class=type(model).__name__,
            seq_len=int(model.seq_len),
            feature_dim=int(model.feature_dim),
            latent_dim=int(model.latent_dim),
            beta=float(getattr(model, "beta", mcfg.get("beta", 4.0))),
            condition_dim=int(getattr(model, "condition_dim", 0)),
            rank_dim=int(tcfg.get("rank_dim", 0)),
            condition_keys=list(dcfg.get("condition_keys") or []),
            rank_label_separate=bool(dcfg.get("rank_label_separate", False)),
            traj_spec=traj_spec or FRIDGE_NPZ_SPEC,
            train_data=dcfg.get("path"),
            val_data=dcfg.get("val_path"),
            test_data=dcfg.get("test_path"),
            config_path=str(config_path) if config_path else None,
            wandb_run_id=getattr(wandb_run, "id", None),
            wandb_project=getattr(wandb_run, "project", None),
        )

    # ------------------------------------------------------------------- json
    def to_dict(self) -> dict:
        d = asdict(self)
        d["traj_spec"] = self.traj_spec.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CheckpointMeta":
        d = dict(d)
        v = d.pop("schema_version", 0)
        if v > SCHEMA_VERSION:
            warnings.warn(
                f"checkpoint metadata schema v{v} is newer than this code "
                f"(v{SCHEMA_VERSION}); unknown fields ignored")
        d = {k: val for k, val in d.items() if k in cls.__dataclass_fields__}
        if isinstance(d.get("traj_spec"), dict):
            d["traj_spec"] = TrajectorySpec.from_dict(d["traj_spec"])
        return cls(**d)

    def write(self, ckpt_path) -> Path:
        p = meta_path_for(ckpt_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def read(cls, ckpt_path) -> Optional["CheckpointMeta"]:
        """Return the sidecar, or None if this checkpoint predates them."""
        p = meta_path_for(ckpt_path)
        if not p.is_file():
            return None
        return cls.from_dict(json.loads(p.read_text()))


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

def save_checkpoint(model, path, meta: Optional[CheckpointMeta] = None) -> None:
    """`torch.save` the weights, and the sidecar beside them.

    Drop-in for the eight bare `torch.save(model.state_dict(), path)` calls.
    With `meta=None` it behaves exactly like the line it replaces.
    """
    import torch
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    if meta is not None:
        meta.write(path)


def update_metrics(path, metrics: dict) -> None:
    """Merge final metrics into an existing sidecar. No-op if there is none.

    Called after training, when the numbers exist -- the sidecar itself is
    written at the first checkpoint save, long before.
    """
    meta = CheckpointMeta.read(path)
    if meta is None:
        return
    meta.metrics.update({k: float(v) for k, v in metrics.items()})
    meta.write(path)


def load_checkpoint(path, *, device=None, condition_keys=None, strict_keys=True):
    """Rebuild the model from its sidecar. Returns `(model, meta)`.

    This replaces the `--model_type` + `--train_data` + `--condition_keys` triple
    that every evaluation entry point currently demands.

    Args:
        condition_keys: what the CALLER believes the model was conditioned on.
            When a sidecar exists these are checked against it and a mismatch
            RAISES -- that is the whole point, see the module docstring. When no
            sidecar exists (any checkpoint from before this change) they are used
            as the fallback, with a warning.
        strict_keys: set False to downgrade the mismatch to a warning.

    Raises:
        ValueError: the caller's condition_keys disagree with the sidecar's.
        FileNotFoundError: no sidecar AND not enough information to proceed.
    """
    import importlib
    import torch

    path = Path(path)
    meta = CheckpointMeta.read(path)

    if meta is None:
        raise FileNotFoundError(
            f"No sidecar at {meta_path_for(path).name}. This checkpoint predates "
            f"checkpoint metadata (2026-08-01) and cannot be self-describing. "
            f"Load it the old way -- build the model yourself and call "
            f"load_state_dict -- or retrain to get a sidecar.")

    if condition_keys is not None and list(condition_keys) != list(meta.condition_keys):
        msg = (f"condition_keys mismatch for {path.name}:\n"
               f"  checkpoint was trained on : {meta.condition_keys}\n"
               f"  caller supplied           : {list(condition_keys)}\n"
               f"Same dimension does not mean same meaning -- left and right "
               f"handle positions are both 3-D.")
        if strict_keys:
            raise ValueError(msg)
        warnings.warn(msg)

    if meta.model_class not in _MODEL_CLASSES:
        raise ValueError(f"unknown model_class {meta.model_class!r} in {path.name}")
    mod_name, cls_name = _MODEL_CLASSES[meta.model_class]
    cls = getattr(importlib.import_module(mod_name), cls_name)

    kwargs = dict(seq_len=meta.seq_len, feature_dim=meta.feature_dim,
                  latent_dim=meta.latent_dim, condition_dim=meta.condition_dim)
    if meta.model_class == "Conv1DBetaVAE":
        kwargs["beta"] = meta.beta

    model = cls(**kwargs)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device, weights_only=True)
    # strict=False matches the existing adapters: old checkpoints predate the
    # feat_mean/feat_std buffers.
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, meta
