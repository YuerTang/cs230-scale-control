"""Load the CS230 experiment config + door split manifest, and derive seeds / targets from them."""
import hashlib
import json
import os

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
DEFAULT_CONFIG = os.path.join(REPO, "configs/robocasa/cs230/experiment_v1.yaml")

ROLLOUT_SPLITS = ("pilot", "train", "val_seen", "test_seen", "unseen_val", "unseen_test")
# which door-level split each rollout-level split may draw doors from
DOOR_SPLIT_OF = {"pilot": "train", "train": "train", "val_seen": "train", "test_seen": "train",
                 "unseen_val": "unseen_val", "unseen_test": "unseen_test"}
GRID_SPLITS = ("test_seen", "unseen_val", "unseen_test")


def load(path=None):
    path = path or DEFAULT_CONFIG
    cfg = yaml.safe_load(open(path))
    man_path = cfg["split_manifest"]
    if not os.path.isabs(man_path):
        man_path = os.path.join(REPO, man_path)
    cfg["_split"] = yaml.safe_load(open(man_path))
    cfg["_config_path"] = path
    cfg["_config_sha1"] = file_sha1(path)
    cfg["_split_sha1"] = file_sha1(man_path)
    return cfg


def file_sha1(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def short(door):
    return door.replace("Refrigerator", "R")


def door_split(cfg, door):
    return cfg["_split"]["doors"][door]["split"]


def doors_for(cfg, rollout_split):
    s = cfg["_split"]
    if rollout_split == "pilot":
        return list(cfg["pilot"]["doors"])
    key = DOOR_SPLIT_OF[rollout_split]
    return list(s[key])


def all_doors(cfg):
    s = cfg["_split"]
    return list(s["train"]) + list(s["unseen_val"]) + list(s["unseen_test"])


def door_slot(cfg, door):
    """Stable small integer per door (index in the sorted 17-model list)."""
    return sorted(cfg["_split"]["doors"]).index(door)


def seed_for(cfg, rollout_split, door, k):
    lo, hi = cfg["seeds"][rollout_split]
    s = lo + door_slot(cfg, door) * 10000 + k
    assert lo <= s < hi, (rollout_split, door, k, s)
    return int(s)


def sample_target(cfg, rng, k):
    """Mixture target for train / val_seen. k<exact_endpoints_per_door -> exact 0.0 / 1.0."""
    g = cfg["generation"]
    if k < g["exact_endpoints_per_door"]:
        return [0.0, 1.0][k % 2]
    u = rng.uniform()
    m = g["mixture"]
    if u < m["uniform"]:
        return float(rng.uniform(0.0, 1.0))
    if u < m["uniform"] + m["low"]:
        return float(rng.uniform(*g["low_range"]))
    return float(rng.uniform(*g["high_range"]))


def plan_cases(cfg, rollout_split, doors=None, n=None):
    """List of dicts (door, k, seed, target) for a rollout split. Deterministic."""
    doors = doors or doors_for(cfg, rollout_split)
    allowed = set(doors_for(cfg, rollout_split))
    for d in doors:
        assert d in allowed, f"{d} is not a {DOOR_SPLIT_OF[rollout_split]} door; refusing {rollout_split}"
    cases = []
    for d in doors:
        if rollout_split == "pilot":
            tg = cfg["pilot"]["targets"]
            reps = cfg["pilot"]["seeds_per_target"]
            for ti, t in enumerate(tg):
                for r in range(reps):
                    k = ti * 10 + r
                    cases.append(dict(door=d, k=k, seed=seed_for(cfg, "pilot", d, k), target=float(t)))
        elif rollout_split in GRID_SPLITS:
            reps = cfg["eval_seeds_per_target"]
            for ti, t in enumerate(cfg["eval_grid"]):
                for r in range(reps):
                    k = ti * 10 + r
                    cases.append(dict(door=d, k=k, seed=seed_for(cfg, rollout_split, d, k), target=float(t)))
        else:
            cnt = n if n is not None else cfg["generation"][
                "train_rollouts_per_door" if rollout_split == "train" else "val_seen_rollouts_per_door"]
            for k in range(cnt):
                seed = seed_for(cfg, rollout_split, d, k)
                t = sample_target(cfg, np.random.default_rng([seed, 1]), k)
                cases.append(dict(door=d, k=k, seed=seed, target=float(t)))
    return cases


def rollout_id(rollout_split, door, k, seed):
    return f"{rollout_split}-{short(door)}-k{k:04d}-s{seed}"


def dump_cfg_snapshot(cfg):
    return {k: v for k, v in cfg.items() if not k.startswith("_")} | {
        "config_sha1": cfg["_config_sha1"], "split_sha1": cfg["_split_sha1"]}


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


HELD_OUT_SPLITS = ("test_seen", "unseen_test")


def require_frozen(cfg, split, confirmed):
    """Held-out splits may be evaluated only after the protocol freeze (<out_dir>/FROZEN.json) and with an explicit flag."""
    if split in HELD_OUT_SPLITS:
        p = os.path.join(cfg["paths"]["out_dir"], "FROZEN.json")
        if not (confirmed and os.path.exists(p)):
            raise SystemExit(f"refusing {split}: needs --i-confirm-frozen AND {p}")


def check_split_doors(cfg, split, doors):
    """The unseen-test door may appear only in the unseen_test split; every other split must not contain it."""
    doors = set(map(str, doors))
    test = set(cfg["_split"]["unseen_test"])
    if split == "unseen_test":
        assert doors == test, f"unseen_test must contain exactly {sorted(test)}, got {sorted(doors)}"
    elif split == "test_seen":
        assert doors == set(cfg["_split"]["train"]), "test_seen must contain exactly the training doors"
    else:
        assert not (doors & test), f"{split} contains the unseen-test door"
