"""Train the anchor-edit model (arm T or TV) from scratch. V5's scripts/train.py path is untouched.

    python scripts/robocasa/cs230/train_anchor_edit.py --config configs/robocasa/cs230/anchor_edit_T_v1.yaml
    python scripts/robocasa/cs230/train_anchor_edit.py --config configs/robocasa/cs230/anchor_edit_TV_v1.yaml
    (--smoke: 16-row overfit check, 8 rows from each of 2 doors, validated on the same rows; writes to <save.dir>/smoke/)

Data = the existing V5 rows (cs230_v1_{train,val_seen}.npz: trajectories (N,50,7), achieved openness, door, seed)
and, for TV, the frozen frame features (frames/cs230_v1_<split>_resnet18.npz, same row order, asserted).
Pairs are formed only within one door AND one split (train pairs from train rows, validation pairs from val_seen
rows). No unseen-door data is loaded.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))


def pre_pull_mask(native_len, pull_start, T=50, rule="strict"):
    """(N, T) bool: True for V5 samples that lie before the pull.
    rule "strict" (default, new runs): both linear-interpolation endpoints are pre-pull, k*(L-1) <= (pull_start-1)*(T-1).
    rule "round" (anchor_edit_*_v2 checkpoints, recorded in their meta): nearest native step < pull_start; this lets the
    boundary sample carry <= 49% of the first pull step (measured on train: 149/1393 rows, mean 0.2 mm, max 1.2 mm)."""
    L = np.asarray(native_len)[:, None]
    k = np.arange(T)[None, :]
    if rule == "strict":
        m = k * (L - 1) <= (pull_start - 1) * (T - 1)
    elif rule == "round":
        m = np.round(np.linspace(0, 1, T)[None, :] * (L - 1)).astype(int) < pull_start
    else:
        raise ValueError(rule)
    assert m.any(1).all() and (~m).any(1).all()
    return m


SUBSET_SALT = "cs230-rollout-subset-v1"


def subset_rollouts(rid, door, n, salt=SUBSET_SALT):
    """Indices of the first n rollouts of every door in sha256(salt|rollout_id) order. Preregistered and nested:
    the n=16 set is contained in the n=64 set. Rows are unique rollouts, so n counts unique rollouts per door."""
    keep = []
    for d in sorted(set(door)):
        idx = np.where(door == d)[0]
        order = sorted(idx, key=lambda i: hashlib.sha256(f"{salt}|{rid[i]}".encode()).hexdigest())
        assert len(order) >= n, f"door {d} has {len(order)} rollouts < {n}"
        keep += order[:n]
    return np.sort(np.array(keep))


def load_labels(path, rid):
    """Replacement ranking labels (data.train_labels / data.val_labels): npz with `rollout_id` and `label`,
    one per row of the split, any order. Used instead of simulator openness for the ranking loss, the
    preferred-anchor choice and (validation split) checkpoint selection."""
    f = np.load(path, allow_pickle=True)
    ids, val = list(map(str, f["rollout_id"])), f["label"].astype(np.float32)
    assert val.ndim == 1 and len(ids) == len(val) == len(set(ids)), f"{path}: need one 1-D label per unique rollout id"
    # the preferred anchor (nearest 0.5) and the eval calibration windows assume the openness unit, 0..1
    assert np.isfinite(val).all() and val.min() >= 0 and val.max() <= 1, f"{path}: labels must be finite and in [0, 1]"
    lab = dict(zip(ids, val))
    missing = [r for r in rid if r not in lab]
    assert not missing, f"{path}: no label for {len(missing)} rows, e.g. {missing[:3]}"
    return np.array([lab[r] for r in rid], dtype=np.float32)


def load_split(path, feat_path, use_vision, unseen_doors, pull_start=None, mask_rule="strict", label_path=None):
    z = np.load(path, allow_pickle=True)
    door = np.array(list(map(str, z["meta_door"])))
    assert not (set(door) & set(unseen_doors)), f"{path} contains unseen doors"
    d = dict(X=z["trajectories"].astype(np.float32), y=z["openness"].astype(np.float32), door=door,
             seed=z["meta_seed"].astype(np.int64), rid=np.array(list(map(str, z["meta_rollout_id"]))))
    if label_path:
        d["y"] = load_labels(label_path, d["rid"])
    if pull_start is not None:
        d["pre_mask"] = pre_pull_mask(z["meta_prefix_len"], pull_start, z["trajectories"].shape[1], mask_rule)
    if use_vision:
        f = np.load(feat_path, allow_pickle=True)
        assert list(map(str, f["rollout_id"])) == list(d["rid"]), f"{feat_path}: row order differs from {path}"
        d["V"], d["v0"] = f["V"], f["v0"]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    import torch

    from quantification_mit.envs.robocasa.cs230 import config as C
    from quantification_mit.model_anchor import AnchorEditVAE
    from quantification_mit.trainer_anchor import PairData, train
    cfg = yaml.safe_load(open(a.config))
    exp = C.load(cfg["experiment_config"])
    man = exp["_split"]
    unseen = list(man["unseen_val"]) + list(man["unseen_test"])
    use_vision = cfg["model"]["arm"] == "TV"
    D = cfg["data"]
    M = cfg["model"]
    traj_ctx = int(M.get("traj_ctx_dim", 0))
    pull_start = sum(int(v) for v in exp["policy"]["phase_steps"].values()) if traj_ctx else None
    mask_rule = M.get("pre_mask_rule", "strict")
    tr = load_split(D["train"], D.get("train_features"), use_vision, unseen, pull_start, mask_rule, D.get("train_labels"))
    va = load_split(D["val"], D.get("val_features"), use_vision, unseen, pull_start, mask_rule, D.get("val_labels"))
    assert set(tr["door"]) <= set(man["train"]) and set(va["door"]) <= set(man["train"])
    if bool(D.get("train_labels")) != bool(D.get("val_labels")):
        print("WARNING: train_labels and val_labels are not both set: the ranking loss and checkpoint selection "
              "use different label sources")
    n_per_door = D.get("rollouts_per_door")          # data-efficiency pilot: cap TRAIN rollouts per door (val untouched)
    if n_per_door:
        sel = subset_rollouts(tr["rid"], tr["door"], int(n_per_door))
        tr = {k: v[sel] for k, v in tr.items()}
    hp = dict(cfg["train"])
    if a.epochs:
        hp["epochs"] = a.epochs
    if a.smoke:
        sel = np.concatenate([np.where(tr["door"] == d)[0][:8] for d in sorted(set(tr["door"]))[:2]])
        tr = {k: v[sel] for k, v in tr.items()}
        va = {k: v for k, v in tr.items()}                      # overfit check: validate on the same rows
        hp.update(epochs=a.epochs or 1500, val_every=100, print_every=250)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = PairData(tr["X"], tr["y"], tr["door"], tr["seed"], tr.get("V"), tr.get("v0"), device=dev,
                          pre_mask=tr.get("pre_mask"))
    val_data = PairData(va["X"], va["y"], va["door"], va["seed"], va.get("V"), va.get("v0"),
                        mean=train_data.mean, std=train_data.std, device=dev, pre_mask=va.get("pre_mask"))
    model = AnchorEditVAE(seq_len=tr["X"].shape[1], feature_dim=tr["X"].shape[2], latent_dim=M["latent_dim"],
                          beta=hp["beta"], vis_dim=512 if use_vision else 0, vis_proj=M.get("vis_proj", 32),
                          ctx_dim=M.get("ctx_dim", 16), traj_ctx_dim=traj_ctx)
    model.set_stats(train_data.mean, train_data.std)
    name = cfg["save"]["name"] + ("_smoke" if a.smoke else "")
    sd = cfg["save"]["dir"] if not a.smoke else os.path.join(cfg["save"]["dir"], "smoke")
    os.makedirs(sd, exist_ok=True)
    prefix = os.path.join(sd, name)
    log_dir = os.path.join(cfg["log_dir"], name)
    os.makedirs(log_dir, exist_ok=True)
    try:
        git = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        git = None
    n_params = sum(p.numel() for p in model.parameters())
    meta = dict(model_class="AnchorEditVAE", arm=M["arm"], seq_len=model.seq_len, feature_dim=model.feature_dim,
                latent_dim=model.latent_dim, traj_ctx_dim=traj_ctx, pull_start_step=pull_start, pre_mask_rule=mask_rule if traj_ctx else None, vis_dim=model.vis_dim, vis_proj=model.vis_proj_dim, ctx_dim=model.ctx_dim,
                n_params=n_params, hp=hp, config=a.config, train_data=D["train"], val_data=D["val"],
                train_features=D.get("train_features") if use_vision else None, n_train=int(train_data.n),
                n_val=int(val_data.n), train_doors=sorted(set(tr["door"])),
                rollouts_per_door=int(n_per_door) if n_per_door else None,
                subset_salt=SUBSET_SALT if n_per_door else None,
                train_rollout_ids=list(map(str, tr["rid"])) if n_per_door else None, git_head=git, smoke=a.smoke,
                privileged_handle_condition=False, train_labels=D.get("train_labels"), val_labels=D.get("val_labels"),
                label_source=D.get("label_source", "simulator openness" if not D.get("train_labels") else "unspecified"))
    json.dump(dict(meta, started=time.strftime("%F %T")), open(os.path.join(log_dir, "train_meta.json"), "w"), indent=1)
    print(f"arm {M['arm']}: {n_params} params; train {train_data.n} rows / {len(set(tr['door']))} doors, "
          f"val {val_data.n} rows; epochs {hp['epochs']} x {int(np.ceil(train_data.n / hp['batch_size']))} steps")
    res = train(model, train_data, val_data, hp, prefix, meta, os.path.join(log_dir, "curves.jsonl"), dev)
    json.dump(dict(res, checkpoint_best=prefix + "_best.pt", checkpoint_last=prefix + "_last.pt",
                   finished=time.strftime("%F %T")), open(os.path.join(log_dir, "run.json"), "w"), indent=1)
    print(json.dumps(res))
    if res["status"] != "completed":
        sys.exit(res["status"])


if __name__ == "__main__":
    main()
