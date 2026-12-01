"""Pre-training freeze: hash every input of the V5 baseline run and assert the agreed invariants.

    python scripts/robocasa/cs230/freeze_dataset.py [--expect-train 1393 --expect-val 208]

Writes <out_dir>/train/PRETRAIN_FREEZE.json (refuses to overwrite). Asserts:
  * train / val_seen V5 row counts equal the expected numbers
  * the train and val_seen NPZs contain only train doors, only their own rollout split, and no
    unseen-val / unseen-test door rows; the V5 training config points only at data/cs230/ files
  * scripts/train.py has no init-from-checkpoint path (its only torch.load reloads its own best ckpt)
  * the unseen-test door has no simulated records, no raw dir, and 0 data references (from a fresh
    dataset_report.py run)
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    os.chdir(REPO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--train-config", default="configs/robocasa/cs230/v5_synthetic_v1.yaml")
    ap.add_argument("--expect-train", type=int, default=1393)
    ap.add_argument("--expect-val", type=int, default=208)
    a = ap.parse_args()
    cfg = C.load(a.config)
    od = cfg["paths"]["out_dir"]
    out = os.path.join(od, "train", "PRETRAIN_FREEZE.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists; refusing to overwrite a freeze")
    tc = yaml.safe_load(open(a.train_config))
    raw, vdir = cfg["paths"]["raw_dir"], cfg["v5"]["data_dir"]
    man = cfg["_split"]
    unseen = set(man["unseen_val"]) | set(man["unseen_test"])

    # ---- row counts + split purity
    counts = {}
    for key, want_split, want in (("path", "train", a.expect_train), ("val_path", "val_seen", a.expect_val)):
        p = tc["data"][key]
        assert os.path.abspath(p).startswith(os.path.join(REPO, "data/cs230")), f"{key}={p} not cs230 data"
        z = np.load(p, allow_pickle=True)
        n = len(z["openness"])
        assert n == want, f"{p}: {n} rows, expected {want}"
        assert set(map(str, z["meta_rollout_split"])) == {want_split}, (p, set(z["meta_rollout_split"]))
        assert not (set(map(str, z["meta_door"])) & unseen), f"{p} has unseen-door rows"
        assert set(map(str, z["meta_door"])) <= set(man["train"])
        assert z["trajectories"].shape[1:] == (cfg["v5"]["seq_len"], 7)
        counts[want_split] = dict(rows=n, doors=len(set(map(str, z["meta_door"]))), npz=p)
    assert not str(tc["data"].get("test_path", "")).endswith(("_test.npz",)) or not os.path.exists(tc["data"]["test_path"])

    # ---- no human data / checkpoint
    train_src = open("scripts/train.py").read()
    loads = [ln.strip() for ln in train_src.splitlines() if "torch.load(" in ln]
    human = dict(train_config_data_paths=[tc["data"][k] for k in ("path", "val_path", "test_path")],
                 train_config_keys=sorted(tc.keys()),
                 init_checkpoint_keys=[k for k in json.dumps(tc).split('"') if re.search(r"init|pretrain|resume|ckpt", k)],
                 train_py_torch_load_lines=loads)
    assert not human["init_checkpoint_keys"], human["init_checkpoint_keys"]
    assert len(loads) == 1 and "ckpt_to_eval" in loads[0], loads   # post-training reload of its own _best

    # ---- unseen-test door (fresh scan)
    subprocess.run([sys.executable, "scripts/robocasa/cs230/dataset_report.py"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rep = json.load(open(os.path.join(od, "dataset_report.json")))
    r039 = dict(data_references=rep["r039_hits"], simulated=rep["r039_simulated"],
                name_only_mentions=rep["r039_name_only_mentions"])
    assert not r039["data_references"] and r039["simulated"]["records"] == 0 and not r039["simulated"]["unseen_test_raw_dirs"]

    # ---- hashes
    files = {}
    for p in ([a.config, cfg["split_manifest"], a.train_config, "scripts/train.py", "src/quantification_mit/trainer.py",
               "src/quantification_mit/model.py", "src/quantification_mit/loss.py", "src/quantification_mit/data_state.py",
               "scripts/resample.py"]
              + sorted(glob.glob("src/quantification_mit/envs/robocasa/cs230/*.py"))
              + sorted(glob.glob("scripts/robocasa/cs230/*.py"))
              + sorted(glob.glob(os.path.join(raw, "manifest_*.jsonl")))
              + sorted(glob.glob(os.path.join(vdir, f"{cfg['version']}_*.npz")))
              + [os.path.join(vdir, f"{cfg['version']}_stats.json")]):
        files[p] = sha256(p)
    rec = dict(frozen_at=time.strftime("%F %T"), purpose="inputs of the V5 synthetic baseline training run",
               row_counts=counts, preprocessing=cfg["v5"], v5_train_config=tc, human_data_check=human,
               unseen_test_door=dict(door=man["unseen_test"][0], **r039), sha256=files,
               combined_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1)
    print(f"train rows {counts['train']['rows']} ({counts['train']['doors']} doors), val_seen rows "
          f"{counts['val_seen']['rows']}; human-data check {human['train_py_torch_load_lines']}; "
          f"{man['unseen_test'][0]}: {len(r039['data_references'])} data refs, {r039['simulated']['records']} records")
    print(f"hashed {len(files)} files, combined sha256 {rec['combined_sha256'][:16]} -> {out}")


if __name__ == "__main__":
    main()
