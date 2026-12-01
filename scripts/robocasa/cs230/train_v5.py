"""Train the unchanged V5 baseline on CS230 synthetic data (thin wrapper around scripts/train.py).

    python scripts/robocasa/cs230/train_v5.py --config configs/robocasa/cs230/v5_synthetic_v1.yaml [--dry-run] [--online]

Adds, without touching scripts/train.py:
  * refuses data paths outside data/cs230/ (no human demos) and any unseen-door rows in train/val
  * records the exact config, seed, dataset hashes (train/val npz + raw manifests), duration
  * tees every logged metric to <out>/curves.jsonl (train + val curves for the report)
wandb runs offline unless --online.
"""
# --- identical process setup to scripts/train.py, BEFORE numpy/torch are imported. Importing numpy first
# and preloading the system libstdc++ afterwards segfaults the first CUDA conv (measured 2026-11-09). ---
import ctypes
import os
import pathlib

# EGL, not train.py's osmesa: this wrapper imports the cs230 package (-> mujoco) before train.py runs, and
# kikai has no libOSMesa. Training never renders; only the libstdc++ preload order matters for the crash.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
_sys_libstdcpp = pathlib.Path("/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
if _sys_libstdcpp.exists():
    ctypes.CDLL(str(_sys_libstdcpp), mode=ctypes.RTLD_GLOBAL)
# ----------------------------------------------------------------------------------------------------
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def sha1(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/robocasa/cs230/v5_synthetic_v1.yaml")
    ap.add_argument("--exp-config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = yaml.safe_load(open(a.config))
    exp = C.load(a.exp_config)
    d = cfg["data"]
    for k in ("path", "val_path"):
        assert os.path.abspath(d[k]).startswith(os.path.join(REPO, "data/cs230")), f"{k}={d[k]} is not cs230 data"
    unseen = set(exp["_split"]["unseen_val"]) | set(exp["_split"]["unseen_test"])
    hashes = {}
    for k in ("path", "val_path"):
        z = np.load(d[k], allow_pickle=True)
        bad = [x for x in z["meta_door"] if str(x) in unseen]
        assert not bad, f"{d[k]} contains unseen-door rows: {bad[:3]}"
        want = "train" if k == "path" else "val_seen"
        assert set(map(str, z["meta_rollout_split"])) == {want}, (k, set(z["meta_rollout_split"]))
        hashes[d[k]] = sha1(d[k])
        print(f"{k}: {d[k]}  rows {len(z['openness'])}  doors {len(set(z['meta_door']))}  sha1 {hashes[d[k]][:12]}")
    raw = exp["paths"]["raw_dir"]
    for s in ("train", "val_seen"):
        mp = os.path.join(raw, f"manifest_{s}.jsonl")
        if os.path.exists(mp):
            hashes[mp] = sha1(mp)
    out = os.path.join(exp["paths"]["out_dir"], "train", cfg["wandb"]["name"])
    print(f"checkpoints -> {cfg['save']['dir']} ; curves/record -> {out}")
    if a.dry_run:
        return
    os.makedirs(out, exist_ok=True)
    shutil.copy(a.config, os.path.join(out, "train_config.yaml"))
    rec = dict(config=a.config, config_sha1=sha1(a.config), seed=cfg.get("seed"), dataset_sha1=hashes,
               dataset_manifest_hash=hashlib.sha1(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
               exp_config_sha1=exp["_config_sha1"], split_sha1=exp["_split_sha1"], started=time.strftime("%F %T"))
    json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)

    if not a.online:
        os.environ.setdefault("WANDB_MODE", "offline")
    spec = importlib.util.spec_from_file_location("v5_train", os.path.join(REPO, "scripts/train.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    curves = open(os.path.join(out, "curves.jsonl"), "a")
    # wandb.init() rebinds the module-level wandb.log to run.log, so patching wandb.log would be
    # overwritten before the first metric. Wrap the Run class method instead: every run.log /
    # wandb.log call after init goes through it.
    from wandb.sdk.wandb_run import Run
    orig_log = Run.log

    def tee(self, data, *args, **kw):
        curves.write(json.dumps({k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                                 for k, v in dict(data).items()}) + "\n")
        curves.flush()
        return orig_log(self, data, *args, **kw)

    Run.log = tee

    # ---- instrumentation + watchdog (logging/safety only: model, loss, data, optimiser untouched) ----
    import torch
    W = dict(norms=[], small=0, big=0, best_val=float("inf"), bad_val=0, best_epoch=None)
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip_logged(params, max_norm, *args, **kw):
        n = orig_clip(params, max_norm, *args, **kw)       # returns the PRE-clip total norm
        v = float(n)
        if not np.isfinite(v):
            raise FloatingPointError(f"[watchdog] non-finite gradient norm {v}")
        W["norms"].append(v)
        W["small"] = W["small"] + 1 if v < 1e-8 else 0
        W["big"] = W["big"] + 1 if v > 1e4 else 0
        if W["small"] >= 500:
            raise FloatingPointError("[watchdog] vanishing gradients: pre-clip norm < 1e-8 for 500 consecutive steps")
        if W["big"] >= 500:
            raise FloatingPointError("[watchdog] exploding gradients: pre-clip norm > 1e4 for 500 consecutive steps")
        return n

    torch.nn.utils.clip_grad_norm_ = clip_logged

    def tee_watch(self, data, *args, **kw):
        data = dict(data)
        if W["norms"]:
            g = np.asarray(W["norms"])
            data.update({"train/grad_norm_mean": float(g.mean()), "train/grad_norm_max": float(g.max()),
                         "train/grad_norm_min": float(g.min())})
            W["norms"].clear()
        for k, v in data.items():
            if isinstance(v, (int, float, np.floating)) and ("loss" in k or "kl" in k) and not np.isfinite(v):
                raise FloatingPointError(f"[watchdog] non-finite {k} = {v}")
        if "val/total_loss" in data:
            v, ep = float(data["val/total_loss"]), int(data.get("train/epoch", 0))
            if v < W["best_val"]:
                W.update(best_val=v, bad_val=0, best_epoch=ep)
            elif ep >= 2000 and v > 2 * W["best_val"]:
                W["bad_val"] += 1
                if W["bad_val"] >= 5:
                    raise FloatingPointError(f"[watchdog] val_seen total loss diverged: {v:.4f} > 2x best "
                                             f"{W['best_val']:.4f} (epoch {W['best_epoch']}) for 5 consecutive checks")
            else:
                W["bad_val"] = 0
        return tee(self, data, *args, **kw)

    Run.log = tee_watch

    # periodic checkpoints every 2000 epochs via the trainer's own periodic callback (train.py leaves it
    # inert for this config: eval_plot_every / eval_video_every = 999999)
    from quantification_mit.checkpoint import save_checkpoint
    orig_train = T.train_conv1d_model

    def train_with_periodic(*args, **kw):
        user_fn, every = kw.get("periodic_eval_fn"), kw.get("eval_plot_every", 999999)
        pdir = os.path.join(kw["save_dir"], "periodic")
        os.makedirs(pdir, exist_ok=True)

        def periodic(model, epoch, include_video=False):
            save_checkpoint(model, os.path.join(pdir, f"{kw['save_name']}_epoch{epoch:05d}.pt"), kw.get("meta"))
            if user_fn is not None and epoch % every == 0:
                user_fn(model, epoch, include_video=include_video)
        kw.update(periodic_eval_fn=periodic, eval_plot_every=2000, eval_video_every=10**9)
        return orig_train(*args, **kw)

    T.train_conv1d_model = train_with_periodic
    t0 = time.time()
    try:
        T.main(a.config, no_wandb=False)
        rec["status"] = "completed"
    except FloatingPointError as e:
        rec["status"] = f"stopped by watchdog: {e}"
        print(rec["status"])
    rec["best_val_seen_total_loss"] = W["best_val"]
    rec["best_val_seen_epoch"] = W["best_epoch"]
    rec.update(duration_s=time.time() - t0, finished=time.strftime("%F %T"))
    json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)
    print("training record:", os.path.join(out, "run.json"))


if __name__ == "__main__":
    main()
