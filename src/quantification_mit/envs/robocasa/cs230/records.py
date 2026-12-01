"""Rollout storage: one <id>.json (scalars, params, geometry, outcome) + <id>.npz (every series).

Raw and unresampled: every sim step is kept (including approach and the 40-step hold).
A rollout is never dropped: failures are written exactly like successes, and the manifest
lists every attempted case, including ones whose files are missing (status "missing").
"""
import glob
import json
import os

import numpy as np

from . import config as C


def paths(raw_dir, rollout_split, rid):
    d = os.path.join(raw_dir, rollout_split)
    return os.path.join(d, rid + ".json"), os.path.join(d, rid + ".npz")


def save(raw_dir, rollout_split, rid, rec, S, cfg):
    jp, npzp = paths(raw_dir, rollout_split, rid)
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    private = [k for k in rec if k.startswith("_")]
    assert not private, f"in-memory-only keys must not be saved: {private}"
    rec = dict(rec, rollout_id=rid, rollout_split=rollout_split,
               door_split=C.door_split(cfg, rec["door"]), config_version=cfg["version"],
               config_sha1=cfg["_config_sha1"], split_sha1=cfg["_split_sha1"],
               has_series=S is not None)
    if S is not None:
        arrs = {k: (np.asarray(v, dtype="U12") if k == "phase" else np.asarray(v)) for k, v in S.items()}
        tmp = npzp + ".tmp.npz"
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, npzp)
    tmp = jp + ".tmp"
    with open(tmp, "w") as f:
        json.dump(C.jsonable(rec), f, indent=1)
    os.replace(tmp, jp)                     # json last: its presence marks the rollout complete
    return jp


def done(raw_dir, rollout_split, rid):
    return os.path.exists(paths(raw_dir, rollout_split, rid)[0])


def load_rec(raw_dir, rollout_split, rid):
    return json.load(open(paths(raw_dir, rollout_split, rid)[0]))


def load_series(raw_dir, rollout_split, rid):
    return dict(np.load(paths(raw_dir, rollout_split, rid)[1]))


def build_manifest(cfg, raw_dir, rollout_split, cases):
    """One row per PLANNED case (attempted or not). Written to <raw_dir>/manifest_<split>.jsonl."""
    rows = []
    for c in cases:
        rid = C.rollout_id(rollout_split, c["door"], c["k"], c["seed"])
        if done(raw_dir, rollout_split, rid):
            r = load_rec(raw_dir, rollout_split, rid)
            rows.append(dict(rollout_id=rid, status="done", door=r["door"], door_split=r["door_split"],
                             rollout_split=rollout_split, seed=r["seed"], k=c["k"],
                             requested_openness=r["requested_openness"],
                             achieved_openness=r.get("achieved_openness"), success=r["success"],
                             failure=r["failure"], reason=r.get("reason"), handle_kept=r.get("handle_kept"),
                             usable=r.get("usable"), runtime_s=r.get("runtime_s"), has_series=r["has_series"]))
        else:
            rows.append(dict(rollout_id=rid, status="missing", door=c["door"],
                             door_split=C.door_split(cfg, c["door"]), rollout_split=rollout_split,
                             seed=c["seed"], k=c["k"], requested_openness=c["target"]))
    mp = os.path.join(raw_dir, f"manifest_{rollout_split}.jsonl")
    os.makedirs(raw_dir, exist_ok=True)
    with open(mp, "w") as f:
        for r in rows:
            f.write(json.dumps(C.jsonable(r)) + "\n")
    return mp, rows


def read_manifest(raw_dir, rollout_split):
    mp = os.path.join(raw_dir, f"manifest_{rollout_split}.jsonl")
    return [json.loads(line) for line in open(mp)] if os.path.exists(mp) else []


def all_records(raw_dir):
    out = []
    for jp in sorted(glob.glob(os.path.join(raw_dir, "*", "*.json"))):
        out.append(json.load(open(jp)))
    return out
