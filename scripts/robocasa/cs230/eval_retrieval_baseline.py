"""Nearest-neighbour trajectory retrieval baseline (no learning), executed through the same WBIK simulator, anchors,
targets and success rule as eval_anchor_edit.py. Never touches the unseen-test door.

    python scripts/robocasa/cs230/eval_retrieval_baseline.py --split val_seen --run retrieval_v1 \
        --lane retrieval_exact --lane retrieval_visual=data/cs230/cs230_v1/visual_labels/..._train.npz
    (--rollouts_per_door N: library = the same nested training subset the reduced-data models use)

Given one anchor demonstration of a door and a requested openness o*:
  1. door match: the training door whose mean grasp position (end-effector position at the anchor's / rows' last
     pre-pull sample, robot base frame) is closest to the anchor's grasp position. No door identity, fixture
     state or openness of the anchor is used.
  2. within that door's training rows, take the row whose LABEL is closest to o* (ties: grasp position closest
     to the anchor's). Labels: simulator openness (lane without a file) or a label file (visual labels).
  3. execute that stored training trajectory unchanged, at its own native length, in the anchor's scene.
The library is the training split only: for an unseen door no demonstration of that door can be retrieved.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--split", required=True, choices=["unseen_val", "val_seen", "test_seen", "unseen_test"])
    ap.add_argument("--i-confirm-frozen", action="store_true",
                    help="required for the held-out splits (test_seen, unseen_test), together with <out_dir>/FROZEN.json")
    ap.add_argument("--run", required=True)
    ap.add_argument("--lane", action="append", required=True, help="NAME or NAME=labels.npz (rollout_id, label)")
    ap.add_argument("--rollouts_per_door", type=int, default=None)
    ap.add_argument("--targets", default=",".join(f"{x / 10:.1f}" for x in range(11)))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry_run", action="store_true", help="build the jobs, print the door matches, exit before simulation")
    a = ap.parse_args()
    os.chdir(REPO)
    import eval_ladder as EL
    from scipy.spatial.transform import Rotation as Rot
    from eval_anchor_edit import choose_anchors, metrics
    from train_anchor_edit import SUBSET_SALT, load_labels, pre_pull_mask, subset_rollouts
    cfg = C.load(a.config)
    tol, vd = cfg["success_tol"], cfg["v5"]["data_dir"]
    od = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, f"anchor_edit_{a.split}_summary.json")):
        sys.exit(f"REFUSING: {od} already holds results for {a.split}; use a separate --run")
    targets = [float(x) for x in a.targets.split(",")]
    assert len({f"{t:.1f}" for t in targets}) == len(targets), "targets must be distinct at 0.1 resolution"
    C.require_frozen(cfg, a.split, a.i_confirm_frozen)
    z = np.load(os.path.join(vd, f"{cfg['version']}_{a.split}.npz"), allow_pickle=True)
    tr = np.load(os.path.join(vd, f"{cfg['version']}_train.npz"), allow_pickle=True)
    unseen = set(cfg["_split"]["unseen_val"]) | set(cfg["_split"]["unseen_test"])
    C.check_split_doors(cfg, a.split, z["meta_door"])
    assert not (set(map(str, tr["meta_door"])) & unseen), "library must contain training doors only"
    anchors = choose_anchors(z, tol)
    ap_path = os.path.join(od, f"anchors_{a.split}.json")
    if os.path.exists(ap_path):
        assert json.load(open(ap_path))["anchors"] == anchors, "preregistered anchors changed"
    else:
        json.dump(dict(rule="same rule as eval_anchor_edit.choose_anchors", split=a.split, anchors=anchors,
                       written=time.strftime("%F %T")), open(ap_path, "w"), indent=1)
    pull_start = sum(int(v) for v in cfg["policy"]["phase_steps"].values())
    T = tr["trajectories"].shape[1]
    rid = np.array(list(map(str, tr["meta_rollout_id"])))
    door = np.array(list(map(str, tr["meta_door"])))
    keep = np.arange(len(rid))
    if a.rollouts_per_door:
        keep = subset_rollouts(rid, door, a.rollouts_per_door)
    X, door_k, rid_k, L = tr["trajectories"][keep].astype(np.float64), door[keep], rid[keep], tr["meta_prefix_len"][keep]
    g_tr = pre_pull_mask(L, pull_start, T, "strict").sum(1) - 1            # last pre-pull sample
    grasp_tr = X[np.arange(len(X)), g_tr, :3]
    doors = sorted(map(str, set(door_k)))
    door_grasp = np.stack([grasp_tr[door_k == d].mean(0) for d in doors])
    jobs, prov = [], {}
    for spec in a.lane:
        name, _, lab_path = spec.partition("=")
        y = (load_labels(lab_path, list(rid)) if lab_path else tr["openness"]).astype(float)[keep]
        prov[name] = dict(method="nearest-neighbour retrieval from the training library (no learning)",
                          labels=lab_path or "simulator openness", n_library=int(len(keep)),
                          rollouts_per_door=a.rollouts_per_door, subset_salt=SUBSET_SALT if a.rollouts_per_door else None,
                          door_match="closest mean grasp position (base frame)", matches={})
        for d, an in anchors.items():
            i = an["row"]
            ga = z["trajectories"][i, pre_pull_mask([an["native_len"]], pull_start, T, "strict")[0].sum() - 1, :3].astype(np.float64)
            dm = doors[int(np.argmin(np.linalg.norm(door_grasp - ga, axis=1)))]
            prov[name]["matches"][d] = dm
            rows = np.where(door_k == dm)[0]
            for t in targets:
                j = min(rows, key=lambda r: (round(abs(y[r] - t), 6), float(np.linalg.norm(grasp_tr[r] - ga))))
                src = keep[j]
                # same start pose up to reset noise (measured: base < 2e-6 m, home orientation < 1 mrad)
                dR = (Rot.from_quat(tr["R_home_quat_xyzw"][src]).inv() * Rot.from_quat(z["R_home_quat_xyzw"][i])).magnitude()
                assert np.allclose(tr["base_pos"][src], z["base_pos"][i], atol=1e-5) and \
                    np.allclose(tr["base_quat_xyzw"][src], z["base_quat_xyzw"][i], atol=1e-5) and dR < 2e-3, \
                    "library row from another start pose"
                jobs.append(dict(door=d, ref_id=f"{an['rollout_id']}|o{t:.1f}", seed=an["seed"], target=t, requested=t,
                                 ref_achieved=None, base_pos=z["base_pos"][i].tolist(),
                                 base_quat_xyzw=z["base_quat_xyzw"][i].tolist(),
                                 R_home_quat_xyzw=z["R_home_quat_xyzw"][i].tolist(), n_steps=int(L[j]),
                                 anchor_id=an["rollout_id"], lane=name, row=X[j].tolist(), retrieved_id=str(rid_k[j]),
                                 retrieved_door=dm, retrieved_label=float(y[j])))
        prov[name]["n_doors_matched_to_themselves"] = int(sum(k == v for k, v in prov[name]["matches"].items()))
    print(f"{len(jobs)} WBIK replays ({len(anchors)} anchors x {len(targets)} targets x {len(a.lane)} lanes)", flush=True)
    if a.dry_run:
        for n_, p_ in prov.items():
            print(n_, "matched own door", p_["n_doors_matched_to_themselves"], "/", len(anchors), p_["matches"])
        return
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(EL._replay, [(a.config, j) for j in jobs]))
    for r in res:
        r["success"] = bool(r["handle_kept"] and r["achieved"] is not None and abs(r["achieved"] - r["requested"]) <= tol + 1e-12)
    with open(os.path.join(od, f"anchor_edit_{a.split}.jsonl"), "w") as fh:
        for r in res:
            fh.write(json.dumps(C.jsonable(r)) + "\n")
    summ = dict(split=a.split, targets=targets, success_tol=tol, anchors=anchors, provenance=prov, wall_s=time.time() - t0, models={})
    for name in prov:
        R_ = [r for r in res if r["lane"] == name]
        summ["models"][name] = dict(all=metrics(R_, tol),
                                    per_target={f"{t:.1f}": [dict(door=r["door"], achieved=r["achieved"], failure=r["failure"],
                                                                  handle_kept=r["handle_kept"], success=r["success"])
                                                             for r in R_ if abs(r["requested"] - t) < 1e-9] for t in targets},
                                    per_door={d: metrics([r for r in R_ if r["door"] == d], tol) for d in anchors})
        x = summ["models"][name]["all"]
        print(f"{a.split:10s} {name:18s} n={x['n']:3d} MAE {x['mae']:.3f} success {x['n_success']}/{x['n']} "
              f"matched-own-door {prov[name]['n_doors_matched_to_themselves']}/{len(anchors)} failures {x['failures']}")
    json.dump(C.jsonable(summ), open(os.path.join(od, f"anchor_edit_{a.split}_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
