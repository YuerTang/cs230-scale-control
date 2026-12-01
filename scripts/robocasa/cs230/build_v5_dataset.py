"""Convert raw scripted rollouts into V5 NPZs, and/or summarise the dataset.

    python scripts/robocasa/cs230/build_v5_dataset.py --splits train,val_seen,test_seen,unseen_val
    python scripts/robocasa/cs230/build_v5_dataset.py --splits pilot --tag pilot      # smoke-test data
    python scripts/robocasa/cs230/build_v5_dataset.py --summary [--dry-run]

Output: <v5.data_dir>/cs230_v1_<split>.npz with the keys the V5 trainer reads
(trajectories (N,50,7), openness, right_handle_pos_base) plus provenance (meta_rollout_id,
meta_door, meta_seed, requested_openness, meta_prefix_len, base pose, R_home).
Only `usable` rollouts (grasped, handle never lost, no crash) become rows; every other rollout
stays in the raw manifest. Labels = simulator-measured achieved openness.
Normalisation statistics are computed from the TRAIN npz only (`--splits` must include train,
or stats are read from an existing train npz) and written to stats.json; the V5 trainer
(scripts/train.py) recomputes the same statistics from the train file and applies them to val.
File names deliberately avoid `_test.npz` so scripts/train.py's test-file auto-detection never
picks up a held-out split.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import v5_adapter as V  # noqa: E402


def npz_path(cfg, split, tag=None):
    return os.path.join(cfg["v5"]["data_dir"], f"{tag or cfg['version']}_{split}.npz")


def build(cfg, split, tag=None, dry=False):
    raw_dir = cfg["paths"]["raw_dir"]
    if split == "unseen_test" and not os.path.exists(os.path.join(cfg["paths"]["out_dir"], "FROZEN.json")):
        sys.exit("refusing to build unseen_test before FROZEN.json exists")
    man = REC.read_manifest(raw_dir, split)
    rows, meta = [], defaultdict(list)
    skipped = Counter()
    for m in man:
        if m["status"] != "done":
            skipped["missing"] += 1
            continue
        if not m.get("usable"):
            skipped[m.get("failure") or "unusable"] += 1
            continue
        rec = REC.load_rec(raw_dir, split, m["rollout_id"])
        S = REC.load_series(raw_dir, split, m["rollout_id"])
        row, raw = V.v5_row(rec, S, T=cfg["v5"]["seq_len"])
        rows.append(row)
        G, I = rec["geometry"], rec["init_state"]
        meta["openness"].append(rec["achieved_openness"])
        meta["requested_openness"].append(rec["requested_openness"])
        meta["right_handle_pos_base"].append(G["handle_pos_base"])
        meta["base_pos"].append(I["base_pos"])
        meta["base_quat_xyzw"].append(I["base_quat_xyzw"])
        meta["R_home_quat_xyzw"].append(S["act_quat"][0])
        meta["meta_prefix_len"].append(len(raw))
        meta["meta_rollout_id"].append(rec["rollout_id"])
        meta["meta_door"].append(rec["door"])
        meta["meta_door_split"].append(rec["door_split"])
        meta["meta_rollout_split"].append(split)
        meta["meta_seed"].append(rec["seed"])
        meta["meta_success"].append(bool(rec["success"]))
        meta["meta_failure"].append(rec["failure"] or "")
        meta["meta_row_hash"].append(hashlib.sha1(np.round(raw, 5).tobytes()).hexdigest())
    out = dict(trajectories=np.asarray(rows, dtype=np.float32).reshape(-1, cfg["v5"]["seq_len"], 7),
               frame=np.array("base"), config_version=np.array(cfg["version"]),
               config_sha1=np.array(cfg["_config_sha1"]), split_sha1=np.array(cfg["_split_sha1"]))
    for k, v in meta.items():
        out[k] = np.asarray(v, dtype=np.float32) if k in ("openness", "requested_openness", "right_handle_pos_base",
                                                          "base_pos", "base_quat_xyzw", "R_home_quat_xyzw") \
            else np.asarray(v)
    print(f"{split}: {len(rows)} rows from {len(man)} planned; not converted: {dict(skipped)}")
    p = npz_path(cfg, split, tag)
    if not dry:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, **out)
        print("  wrote", p)
    return out


def train_stats(train):
    X = train["trajectories"].astype(np.float64)
    c = train["right_handle_pos_base"].astype(np.float64)
    return dict(mean=X.reshape(-1, X.shape[-1]).mean(0).tolist(),
                std=X.reshape(-1, X.shape[-1]).std(0, ddof=1).tolist(),
                cond_mean=c.mean(0).tolist(), cond_std=c.std(0, ddof=1).tolist(), n_rows=int(len(X)),
                computed_from="train split only")


def summary(cfg, dry=False):
    raw_dir = cfg["paths"]["raw_dir"]
    out = {}
    hashes = defaultdict(list)
    lines = ["# CS230 synthetic dataset summary", "",
             f"config `{cfg['version']}` sha1 {cfg['_config_sha1'][:10]}, split sha1 {cfg['_split_sha1'][:10]}", ""]
    for split in C.ROLLOUT_SPLITS:
        man = REC.read_manifest(raw_dir, split)
        if not man:
            continue
        done = [m for m in man if m["status"] == "done"]
        per_door = defaultdict(Counter)
        tgt, ach, lens = [], [], []
        geo = defaultdict(list)
        for m in done:
            per_door[m["door"]]["attempted"] += 1
            per_door[m["door"]]["valid" if m.get("usable") else "failed"] += 1
            per_door[m["door"]]["success"] += int(bool(m.get("success")))
            tgt.append(m["requested_openness"])
            if m.get("usable"):
                ach.append(m["achieved_openness"])
            rec = REC.load_rec(raw_dir, split, m["rollout_id"])
            if rec.get("row_end_step"):
                lens.append(rec["row_end_step"])
            G = rec.get("geometry") or {}
            for k in ("hinge_to_handle_m", "handle_z", "door_width_m"):
                if G.get(k) is not None:
                    geo[k].append(G[k])
            if rec.get("has_series") and m.get("usable"):
                S = REC.load_series(raw_dir, split, m["rollout_id"])
                h = hashlib.sha1(np.round(V.raw_row(rec, S), 5).tobytes()).hexdigest()
                hashes[h].append(m["rollout_id"])
        fails = Counter(m.get("failure") or "none" for m in done)
        bins = np.linspace(0, 1, 11)
        out[split] = dict(planned=len(man), attempted=len(done), missing=len(man) - len(done),
                          valid=sum(1 for m in done if m.get("usable")),
                          failed=sum(1 for m in done if not m.get("usable")),
                          success=sum(1 for m in done if m.get("success")),
                          failures=dict(fails), per_door={d: dict(c) for d, c in per_door.items()},
                          target_hist=np.histogram(tgt, bins)[0].tolist(),
                          achieved_hist=np.histogram(ach, bins)[0].tolist(),
                          native_len=dict(min=int(min(lens)), max=int(max(lens)), mean=float(np.mean(lens))) if lens else None,
                          geometry_ranges={k: [float(min(v)), float(max(v))] for k, v in geo.items()})
        s = out[split]
        lines += [f"## {split}", "",
                  f"planned {s['planned']} · attempted {s['attempted']} · valid {s['valid']} · failed {s['failed']} · "
                  f"success (|err|<=tol, handle held) {s['success']} · missing {s['missing']}", "",
                  f"failures: {s['failures']}", "",
                  f"native row length: {s['native_len']}", "",
                  f"geometry ranges: {s['geometry_ranges']}", "",
                  "| openness bin | " + " | ".join(f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(10)) + " |",
                  "|---|" + "---|" * 10,
                  "| requested | " + " | ".join(map(str, s["target_hist"])) + " |",
                  "| achieved (valid) | " + " | ".join(map(str, s["achieved_hist"])) + " |", "",
                  "| door | attempted | valid | failed | success |", "|---|---|---|---|---|"]
        lines += [f"| {d} | {c.get('attempted', 0)} | {c.get('valid', 0)} | {c.get('failed', 0)} | {c.get('success', 0)} |"
                  for d, c in sorted(s["per_door"].items())] + [""]
    dups = {h: ids for h, ids in hashes.items() if len(ids) > 1}
    out["duplicates"] = dict(n_groups=len(dups), groups=list(dups.values())[:50])
    lines += [f"## duplicates", "", f"{len(dups)} groups of identical (5-decimal) native rows: "
              f"{list(dups.values())[:10]}", ""]
    od = cfg["paths"]["out_dir"]
    print("\n".join(lines))
    if not dry:
        os.makedirs(od, exist_ok=True)
        json.dump(C.jsonable(out), open(os.path.join(od, "dataset_summary.json"), "w"), indent=1)
        open(os.path.join(od, "dataset_summary.md"), "w").write("\n".join(lines))
        print("wrote", os.path.join(od, "dataset_summary.{json,md}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--tag", default=None, help="output name prefix (default: config version)")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = C.load(a.config)
    if a.splits:
        built = {s: build(cfg, s, a.tag, a.dry_run) for s in a.splits.split(",")}
        # stats only from train (or from pilot when explicitly tagged for a smoke test): never overwrite
        # the train stats file from another split.
        src = "train" if "train" in built else ("pilot" if ("pilot" in built and a.tag) else None)
        if src and len(built[src]["trajectories"]):
            st = train_stats(built[src])
            st["computed_from"] = f"{src} split only"
            print("normalisation stats from", src, ":", {k: np.round(v, 4).tolist() if isinstance(v, list) else v for k, v in st.items()})
            if not a.dry_run:
                p = os.path.join(cfg["v5"]["data_dir"], f"{a.tag or cfg['version']}_stats.json")
                json.dump(st, open(p, "w"), indent=1)
                print("  wrote", p)
    if a.summary:
        summary(cfg, a.dry_run)


if __name__ == "__main__":
    main()
