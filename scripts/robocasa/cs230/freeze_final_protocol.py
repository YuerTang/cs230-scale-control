"""Freeze the CS230 final evaluation protocol before the held-out splits are touched.

    python scripts/robocasa/cs230/freeze_final_protocol.py --approved-by "author, 2026-12-01" NAME [NAME ...]

Writes <out_dir>/FROZEN.json once (refuses to overwrite): the protocol text, the checkpoints to be evaluated with their
sha256, the configs and evaluation scripts with their sha256, and the git commit. eval_anchor_edit.py and
eval_retrieval_baseline.py refuse test_seen / unseen_test, and run_rollouts.py / build_v5_dataset.py refuse unseen_test,
until this file exists. scripts/launchers/cs230_final_test.sh re-checks every sha256 before evaluating.
Known earlier use of test_seen: the laboratory baseline model was evaluated on it once on 2026-11-09 (eval_ladder,
outputs/cs230/cs230_v1/eval/v5_synthetic_v1); none of the models frozen here was.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402

PROTOCOL = dict(
    methods="unedited anchor; retrieval (visual / measured labels); direct conditional prediction (visual / measured); "
            "ranking + lookup (visual = proposed / measured); no ranking loss + visual lookup",
    model_settings="no cross-reconstruction loss (lambda_pair 0); final-epoch checkpoint (<name>_last.pt); standard "
                   "window-median lookup; visual methods use VLM labels for training and lookup",
    seeds=[42, 43, 44],
    splits=dict(test_seen="14 training doors x 11 requests (0.0..1.0), one anchor per door from the test_seen rollouts",
                unseen_test="door R039, 33 scripted reference rollouts generated after this freeze, 11 requests, one anchor"),
    success="|achieved - requested| <= 0.10 after the hold AND handle held; every failure counts",
    anchor_rule="eval_anchor_edit.choose_anchors: scripted success, measured openness closest to 0.5, lowest seed on ties",
    rule="run once; report every number; no method, hyper-parameter, checkpoint or lookup change after these results")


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
    ap.add_argument("--approved-by", required=True)
    ap.add_argument("names", nargs="+", help="runs under models/cs230/final_v1/")
    a = ap.parse_args()
    cfg = C.load(a.config)
    out = os.path.join(cfg["paths"]["out_dir"], "FROZEN.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists; refusing to overwrite a freeze")
    test = cfg["_split"]["unseen_test"][0]
    raw = os.path.join(cfg["paths"]["raw_dir"], "unseen_test")
    assert not os.path.exists(raw) and not os.path.exists(os.path.join(cfg["v5"]["data_dir"], f"{cfg['version']}_unseen_test.npz")), \
        "unseen-test data already exists: the freeze must come first"
    want = sorted(f"{v}_s{sd}" for sd in PROTOCOL["seeds"] for v in ("direct_visual", "direct_exact", "nopair_visual", "nopair_rank", "nopair_norank"))
    assert sorted(a.names) == want, f"the freeze must name exactly the launcher's checkpoints: {want}"
    ck = {}
    for n in a.names:
        p = f"models/cs230/final_v1/{n}/{n}_last.pt"
        meta = json.load(open(p.replace(".pt", ".meta.json")))
        assert meta["hp"]["lambda_pair"] == 0.0 and meta["epoch"] == meta["hp"]["epochs"], n
        ck[n] = dict(path=p, sha256=sha256(p), epoch=meta["epoch"], seed=meta["hp"]["seed"], lambda_rank=meta["hp"]["lambda_rank"],
                     train_labels=meta.get("train_labels") or "simulator", config_sha256=sha256(meta["config"]))
    files = ["scripts/robocasa/cs230/eval_anchor_edit.py", "scripts/robocasa/cs230/eval_retrieval_baseline.py",
             "scripts/launchers/cs230_final_test.sh", "src/quantification_mit/envs/robocasa/cs230/config.py",
             "src/quantification_mit/envs/robocasa/cs230/opener.py", "src/quantification_mit/model_anchor.py",
             "scripts/robocasa/cs230/eval_ladder.py", "scripts/robocasa/cs230/train_anchor_edit.py",
             "scripts/robocasa/cs230/run_rollouts.py", "scripts/robocasa/cs230/build_v5_dataset.py",
             "src/quantification_mit/envs/robocasa/cs230/v5_adapter.py", "src/quantification_mit/envs/robocasa/cs230/records.py",
             "src/quantification_mit/envs/robocasa/whole_body_ik.py", "src/quantification_mit/trainer_anchor.py",
             a.config, cfg["split_manifest"], "data/cs230/cs230_v1/cs230_v1_train.npz", "data/cs230/cs230_v1/cs230_v1_test_seen.npz",
             "data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz"]
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(frozen_at=time.strftime("%F %T %Z"), approved_by=a.approved_by, protocol=PROTOCOL, unseen_test_door=test,
                   checkpoints=ck, files={f: sha256(f) for f in files}, git_commit=git,
                   note="working tree has uncommitted CS230 files; the sha256 values above identify the exact contents"),
              open(out, "w"), indent=1)
    print("wrote", out, "-", len(ck), "checkpoints")


if __name__ == "__main__":
    main()
