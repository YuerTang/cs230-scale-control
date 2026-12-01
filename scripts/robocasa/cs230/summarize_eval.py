"""Summarise the evaluation ladder + training run into one JSON (the single source for the eval page).

    python scripts/robocasa/cs230/summarize_eval.py --run v5_synthetic_v1 --train-run cs230_v5_synthetic_v1

Metrics per lane (oracle / recon / anchor / gen) and split (test_seen, unseen_val):
  MAE, bias, success (|o - target| <= success_tol and handle held), Pearson, contact-loss rate
  (failure == contact_lost), not-held rate (any case without the handle at the end), failure counts.
  target: oracle / recon -> the scripted reference's achieved openness (they reproduce one rollout);
          anchor / gen   -> the requested o*.  `vs_requested` repeats every lane against the requested o*.
Breakdowns: per door, per target (grid value), and below vs above the door's scripted-oracle ceiling
(ceiling = max achieved openness over the door's handle-held scripted rollouts, door_ceilings.json;
'above' = requested o* > ceiling).
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402

LANES = ("oracle", "recon", "anchor", "gen")


def metrics(rows, tol, key="target"):
    if not rows:
        return None
    t = np.array([r[key] for r in rows], float)
    a = np.array([np.nan if r["achieved"] is None else r["achieved"] for r in rows], float)
    ok = np.isfinite(a)
    kept = np.array([bool(r.get("handle_kept")) for r in rows])
    succ = kept & ok & (np.abs(np.nan_to_num(a) - t) <= tol + 1e-12)
    e = a[ok] - t[ok]
    fails = {}
    for r in rows:
        fails[r["failure"] or "none"] = fails.get(r["failure"] or "none", 0) + 1
    pear = (float(np.corrcoef(t[ok], a[ok])[0, 1]) if ok.sum() > 2 and np.std(a[ok]) > 0 and np.std(t[ok]) > 0 else None)
    return dict(n=len(rows), n_with_outcome=int(ok.sum()),
                mae=float(np.abs(e).mean()) if ok.any() else None, bias=float(e.mean()) if ok.any() else None,
                success_rate=float(succ.mean()), pearson=pear,
                contact_loss_rate=float(np.mean([r["failure"] == "contact_lost" for r in rows])),
                not_held_rate=float(1 - kept.mean()), failures=fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", required=True)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--splits", default="test_seen,unseen_val")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    od = cfg["paths"]["out_dir"]
    ed = os.path.join(od, "eval", a.run)
    tol = cfg["success_tol"]
    ceil = json.load(open(os.path.join(od, "door_ceilings.json")))
    out = dict(run=a.run, success_tol=tol, settle_steps=cfg["settle_steps"],
               claim=("Same-door, anchor-conditioned scale editing: V5 generation takes the door, timing and the other 31 "
                      "latent values from a same-door anchor and changes only z0. R066 is a one-anchor unseen-door case "
                      "study, not zero-shot door-independent generalisation."),
               ceilings={d: v["max_achieved_kept"] for d, v in ceil.items()}, splits={})
    for split in a.splits.split(","):
        rows = [json.loads(x) for x in open(os.path.join(ed, f"{split}.jsonl"))]
        for r in rows:
            r["ceiling"] = ceil.get(r["door"], {}).get("max_achieved_kept")
            r["above_ceiling"] = bool(r["ceiling"] is not None and r["requested"] > r["ceiling"] + 1e-9)
        S = {}
        for lane in LANES:
            R_ = [r for r in rows if r["lane"] == lane]
            if not R_:
                continue
            S[lane] = dict(
                all=metrics(R_, tol), vs_requested=metrics(R_, tol, "requested"),
                per_door={d: metrics([r for r in R_ if r["door"] == d], tol) for d in sorted({r["door"] for r in R_})},
                per_target={f"{t:.1f}": metrics([r for r in R_ if abs(r["requested"] - t) < 1e-6], tol)
                            for t in cfg["eval_grid"]},
                below_ceiling=metrics([r for r in R_ if not r["above_ceiling"]], tol),
                above_ceiling=metrics([r for r in R_ if r["above_ceiling"]], tol))
        rj = os.path.join(ed, f"{split}_run.json")
        run_info = json.load(open(rj)) if os.path.exists(rj) else None
        if run_info:
            run_info.pop("cache_key", None)
        cal = os.path.join(ed, f"{split}_calibration.json")
        out["splits"][split] = dict(n_reference_cases=len({r["ref_id"] for r in rows if r["lane"] == "oracle"}),
                                    lanes=S, calibration=json.load(open(cal)) if os.path.exists(cal) else None,
                                    run_info=run_info,
                                    rows=[{k: r.get(k) for k in ("lane", "door", "ref_id", "requested", "target", "achieved",
                                                                 "handle_kept", "failure", "above_ceiling", "anchor_id",
                                                                 "track_err_cm", "z0")} for r in rows])
    # training
    td = os.path.join(od, "train", a.train_run)
    cur = [json.loads(x) for x in open(os.path.join(td, "curves.jsonl"))]
    run = json.load(open(os.path.join(td, "run.json")))
    tr = [c for c in cur if "train/recon_loss" in c]
    va = [c for c in cur if "val/total_loss" in c]
    gk = [c["train/grad_norm_max"] for c in tr if "train/grad_norm_max" in c]
    out["training"] = dict(
        status=run.get("status"), duration_s=run.get("duration_s"), best_val_seen_epoch=run.get("best_val_seen_epoch"),
        best_val_seen_total_loss=run.get("best_val_seen_total_loss"), dataset_manifest_hash=run.get("dataset_manifest_hash"),
        epochs_logged=len(tr), last_epoch=tr[-1]["train/epoch"] if tr else None,
        grad_norm_max_range=[float(min(gk)), float(max(gk))] if gk else None,
        curves=dict(epoch=[c["train/epoch"] for c in tr], train_total=[c["train/total_loss"] for c in tr],
                    train_recon=[c["train/recon_loss"] for c in tr], train_kl=[c["train/kl_masked"] for c in tr],
                    train_rank=[c["train/rank_loss"] for c in tr], lr=[c["train/lr"] for c in tr],
                    grad_mean=[c.get("train/grad_norm_mean") for c in tr], grad_max=[c.get("train/grad_norm_max") for c in tr],
                    val_epoch=[c["train/epoch"] for c in va], val_total=[c["val/total_loss"] for c in va],
                    val_recon=[c["val/recon_loss"] for c in va], val_kl=[c["val/kl_masked"] for c in va]))
    fz = os.path.join(od, "train", "PRETRAIN_FREEZE.json")
    if os.path.exists(fz):
        F = json.load(open(fz))
        out["freeze"] = dict(combined_sha256=F["combined_sha256"], row_counts=F["row_counts"], frozen_at=F["frozen_at"])
    lk = os.path.join(ed, "latent_kl.json")
    if os.path.exists(lk):
        out["latent"] = json.load(open(lk))   # latent_kl.py: raw per-dim KL + z0 diagnostics
    p = os.path.join(ed, "eval_summary.json")
    json.dump(C.jsonable(out), open(p, "w"))
    for split, v in out["splits"].items():
        for lane, m in v["lanes"].items():
            x = m["all"]
            print(f"{split:10s} {lane:7s} n={x['n']:3d} MAE {x['mae']:.3f} bias {x['bias']:+.3f} succ {x['success_rate']:.2f} "
                  f"r {x['pearson'] if x['pearson'] is None else round(x['pearson'], 3)} contact-loss {x['contact_loss_rate']:.2f}")
    print("training:", {k: out["training"][k] for k in ("status", "best_val_seen_epoch", "best_val_seen_total_loss", "duration_s", "last_epoch")})
    print("wrote", p)


if __name__ == "__main__":
    main()
