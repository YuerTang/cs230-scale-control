"""Hard checks on the raw rollouts and V5 NPZs. Exit code 1 if any gate fails.

    python scripts/robocasa/cs230/check_pipeline.py [--splits pilot] [--npz-tag pilot]

Gates (Phase 5 / Phase 7 / final verification):
  frame        base-frame row -> contracts.adapt -> world == executed world path (native, < 1e-5 m,
               < 1e-5 rad); hinge-frame copy -> world (< 1e-6 m); handle_pos_base round trip
  init_state   base pose, arm/torso/finger qpos, door angles, site pose identical across ALL rollouts
  complete     every planned case has a record; every record has the required fields; series
               lengths agree; failed rollouts carry a failure category + reason
  no_crash     no 'unknown' (exception) failures
  midrange     handle retained on >= 80 % of targets in [0.3, 0.7] (pilot: the 0.5 cases)
  leakage      no rollout id in two splits; no seed shared by incompatible splits; unseen doors have
               zero train/val_seen rows; geometric duplicates never cross door-level splits;
               rollout-level split <-> door-level split consistency; seeds inside their ranges
  npz          V5 NPZ rows only from the expected doors/splits; duplicate rows reported
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import v5_adapter as V  # noqa: E402

REQUIRED = ["rollout_id", "door", "door_split", "rollout_split", "seed", "requested_openness", "success",
            "failure", "reason", "last_valid_phase", "handle_kept", "usable", "params", "runtime_s",
            "config_version", "config_sha1", "split_sha1"]
REQUIRED_OK = ["achieved_openness", "requested_angle_rad", "final_angle_rad", "geometry", "init_state", "frames",
               "row_end_step", "n_steps"]
SERIES = ["phase", "cmd_pos", "cmd_quat", "act_pos", "act_quat", "grip_cmd", "finger_q", "hinge_angle", "openness",
          "handle_dist", "finger1_contact", "finger2_contact", "arm_fridge_contacts", "cmd_pos_hinge",
          "act_pos_hinge", "cmd_pos_base", "act_pos_base"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default=None, help="rollout splits to check (default: all present)")
    ap.add_argument("--npz-tag", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    raw_dir = cfg["paths"]["raw_dir"]
    splits = a.splits.split(",") if a.splits else [s for s in C.ROLLOUT_SPLITS if REC.read_manifest(raw_dir, s)]
    res = defaultdict(dict)
    fails = []

    def gate(name, ok, detail):
        res[name] = dict(ok=bool(ok), detail=detail)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            fails.append(name)

    recs, series_ok, frame_err = [], 0, defaultdict(float)
    inits = []
    missing, incomplete, no_reason = [], [], []
    for s in splits:
        man = REC.read_manifest(raw_dir, s)
        for m in man:
            if m["status"] != "done":
                missing.append(m["rollout_id"])
                continue
            r = REC.load_rec(raw_dir, s, m["rollout_id"])
            recs.append(r)
            req = REQUIRED + (REQUIRED_OK if r["has_series"] else [])
            miss = [k for k in req if k not in r]
            if miss:
                incomplete.append((r["rollout_id"], miss))
            if not r["success"] and not r.get("reason"):
                no_reason.append(r["rollout_id"])
            if r.get("init_state"):
                inits.append((r["rollout_id"], r["init_state"]))
            if r["has_series"]:
                S = REC.load_series(raw_dir, s, r["rollout_id"])
                lens = {k: len(S[k]) for k in SERIES if k in S}
                if set(lens) != set(SERIES) or len(set(lens.values())) != 1 or lens["phase"] != r["n_steps"]:
                    incomplete.append((r["rollout_id"], f"series {lens}"))
                else:
                    series_ok += 1
                if r.get("row_end_step"):
                    e = V.frame_roundtrip_error(r, S)
                    for k, v in e.items():
                        frame_err[k] = max(frame_err[k], v)
    gate("complete", not missing and not incomplete and not no_reason,
         f"{len(recs)} records, {series_ok} with full series; missing {len(missing)}, incomplete {incomplete[:3]}, "
         f"failed-without-reason {no_reason[:3]}")
    fe = dict(frame_err)
    gate("frame", fe and fe["pos_m"] < 1e-5 and fe["rot_rad"] < 1e-5 and fe["hinge_m"] < 1e-6 and fe["handle_base_m"] < 1e-6,
         {k: f"{v:.2e}" for k, v in fe.items()})
    if inits:
        # Joint states are written directly and must match EXACTLY. Base / site poses are derived through
        # robocasa's set_robot_to_position (matrix inverse of the spawn anchor), which leaves floating-point
        # residue of a few micrometres on doors whose default spawn differs (R077: 1.9e-6 m); 1e-5 (10 um)
        # is the pose tolerance.
        ref = inits[0][1]
        worst = {"joint": (0.0, None), "pose": (0.0, None)}
        for rid, I in inits:
            for k, kind in (("arm_qpos", "joint"), ("torso_qpos", "joint"), ("finger_qpos", "joint"),
                            ("base_pos", "pose"), ("base_quat_xyzw", "pose"), ("site_pos", "pose"), ("site_quat_xyzw", "pose")):
                if I[k] is None:
                    continue
                dlt = float(np.abs(np.subtract(I[k], ref[k])).max())
                if dlt > worst[kind][0]:
                    worst[kind] = (dlt, (rid, k))
            dlt = max(abs(I["right_door_q"] - ref["right_door_q"]), abs((I["left_door_q"] or 0) - (ref["left_door_q"] or 0)))
            if dlt > worst["joint"][0]:
                worst["joint"] = (dlt, (rid, "door_q"))
        gate("init_state", worst["joint"][0] <= 1e-9 and worst["pose"][0] <= 1e-5,
             f"{len(inits)} rollouts; joints (arm, torso, fingers, doors) max dev {worst['joint'][0]:.1e} (tol 1e-9) "
             f"at {worst['joint'][1]}; base/site pose max dev {worst['pose'][0]:.1e} (tol 1e-5) at {worst['pose'][1]}")
    crashes = [r["rollout_id"] for r in recs if r["failure"] in ("unknown", "environment_load_failure")]
    gate("no_crash", not crashes, f"{len(crashes)} crash/unknown records {crashes[:5]}")
    mid = [r for r in recs if 0.3 <= r["requested_openness"] <= 0.7]
    kept = sum(1 for r in mid if r["handle_kept"])
    gate("midrange", mid and kept / len(mid) >= 0.8, f"handle kept on {kept}/{len(mid)} targets in [0.3, 0.7]")

    # ---------------- leakage
    by_id = defaultdict(set)
    seeds = defaultdict(set)
    probs = []
    for r in recs:
        by_id[r["rollout_id"]].add(r["rollout_split"])
        seeds[r["seed"]].add(r["rollout_split"])
        lo, hi = cfg["seeds"][r["rollout_split"]]
        if not lo <= r["seed"] < hi:
            probs.append(f"seed {r['seed']} outside {r['rollout_split']} range")
        want = C.DOOR_SPLIT_OF[r["rollout_split"]]
        if r["door_split"] != want:
            probs.append(f"{r['rollout_id']}: door split {r['door_split']} in rollout split {r['rollout_split']}")
    probs += [f"id {i} in {s}" for i, s in by_id.items() if len(s) > 1]
    probs += [f"seed {sd} shared by {s}" for sd, s in seeds.items() if len(s) > 1]
    man = cfg["_split"]
    unseen = set(man["unseen_val"]) | set(man["unseen_test"])
    leaked = [r["rollout_id"] for r in recs if r["door"] in unseen and r["rollout_split"] in ("train", "val_seen", "pilot")]
    probs += [f"unseen door used for training/pilot: {x}" for x in leaked]
    door_split = {d: v["split"] for d, v in man["doors"].items()}
    for dup, keep in man["excluded_duplicates"].items():
        used = [r["rollout_id"] for r in recs if r["door"] == dup]
        if used:
            probs.append(f"excluded duplicate {dup} (of {keep}) was simulated: {used[:3]}")
    if any(door_split[d].startswith("unseen") for d in man["train"]):
        probs.append("a train door is marked unseen")
    gate("leakage", not probs, f"{len(recs)} records over splits {splits}; problems: {probs[:6]}")

    # ---------------- npz
    vdir = cfg["v5"]["data_dir"]
    tag = a.npz_tag or cfg["version"]
    hashes = defaultdict(set)
    nprob = []
    for s in splits:
        p = os.path.join(vdir, f"{tag}_{s}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        for d, rs, ds, h in zip(z["meta_door"], z["meta_rollout_split"], z["meta_door_split"], z["meta_row_hash"]):
            if rs != s or ds != C.DOOR_SPLIT_OF[s]:
                nprob.append(f"{p}: row from {rs}/{ds}")
            hashes[str(h)].add(s)
        if s in ("train", "val_seen") and any(str(d) in unseen for d in z["meta_door"]):
            nprob.append(f"{p}: unseen door rows")
    cross = [h for h, ss in hashes.items() if len(ss) > 1]
    if hashes:
        gate("npz", not nprob and not cross, f"{sum(1 for _ in hashes)} unique rows; cross-split identical rows {len(cross)}; {nprob[:3]}")
    out = a.out or os.path.join(cfg["paths"]["out_dir"], f"checks_{'_'.join(splits)}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(splits=splits, gates=res, failed=fails), open(out, "w"), indent=1)
    print("wrote", out)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
