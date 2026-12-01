"""Pre-training dataset report (scripted rollouts only; no model involved).

    python scripts/robocasa/cs230/dataset_report.py [--splits train,val_seen,test_seen,unseen_val]

Writes <out_dir>/dataset_report.md + dataset_report.json + fig_data_*.png. Items:
attempted/valid/failed per door x split; requested-vs-achieved coverage; counts near 0 and 1;
per-door scripted MAE / bias / handle retention / failure categories; per-door trajectory statistics
with outlier flags; seed ranges (configured and observed); duplicate + leakage results (from
check_pipeline json); R066 absent from train/val_seen rows; R039 absent from data/manifests/outputs;
rotvec wrap check on every V5 NPZ; manifest completeness; V5 row counts.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402

FLAG_RETENTION = 0.85     # door flagged if handle retention below this ...
FLAG_GAP = 0.10           # ... or this far below the median door


REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def hist10(vals):
    """0.1-wide bins by INTEGER index (no float edges): v in [k/10, (k+1)/10), last bin closed at 1.0."""
    h = [0] * 10
    for v in vals:
        h[min(int(np.floor(round(float(v) * 10, 9))), 9)] += 1
    return h


def main():
    os.chdir(REPO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default="train,val_seen,test_seen,unseen_val")
    a = ap.parse_args()
    cfg = C.load(a.config)
    raw, od, vdir = cfg["paths"]["raw_dir"], cfg["paths"]["out_dir"], cfg["v5"]["data_dir"]
    splits = a.splits.split(",")
    tol = cfg["success_tol"]
    J = dict(splits=splits)
    L = ["# CS230 dataset report (pre-training)", "",
         f"config `{cfg['version']}` sha1 {cfg['_config_sha1'][:10]} · split manifest sha1 {cfg['_split_sha1'][:10]}", "",
         "> **Experiment claim.** V5 generation takes the door, the timing and the other 31 latent values from a "
         "same-door anchor and changes only z0. The evaluation measures **same-door, anchor-conditioned scale editing**. "
         "On an unseen door it is a **one-anchor adaptation case study, not zero-shot door-independent generalisation**.", ""]

    # ---------------- manifests + records
    recs = {}
    man_info = {}
    for s in splits:
        man = REC.read_manifest(raw, s)
        planned = C.plan_cases(cfg, s)
        man_info[s] = dict(manifest_rows=len(man), planned_default=len(planned),
                           done=sum(m["status"] == "done" for m in man),
                           missing=sum(m["status"] != "done" for m in man))
        recs[s] = [REC.load_rec(raw, s, m["rollout_id"]) for m in man if m["status"] == "done"]
    J["manifests"] = man_info
    L += ["## 1. Manifest completeness", "", "| split | planned (default plan) | manifest rows | done | missing |", "|---|---|---|---|---|"]
    L += [f"| {s} | {v['planned_default']} | {v['manifest_rows']} | {v['done']} | {v['missing']} |" for s, v in man_info.items()]
    L += ["", "Partial runs merge into the full plan: a `--door Refrigerator084 --max-cases 3` train run left the train "
          "manifest at 1400 rows (3 done, 1397 missing) before the full run filled it. The manifest is always built from "
          "the split's full default plan (`run_rollouts.py`), so it cannot shrink.", ""]

    # ---------------- per door x split
    L += ["## 2. Attempted / valid / failed per door and split", "",
          "usable = handle grasped and never lost, no crash: becomes a V5 row with its measured label, INCLUDING reach_limit / "
          "scale_error rollouts. lost = not usable (contact_lost etc.). success = usable and |achieved − requested| ≤ "
          f"{tol}.", "", "| door | " + " | ".join(f"{s} att/usable/lost" for s in splits) + " |", "|---|" + "---|" * len(splits)]
    doors = sorted(set(r["door"] for s in splits for r in recs[s]))
    tab = {}
    for d in doors:
        cells = []
        for s in splits:
            R_ = [r for r in recs[s] if r["door"] == d]
            v = sum(r["usable"] for r in R_)
            cells.append(f"{len(R_)}/{v}/{len(R_) - v}" if R_ else "–")
            tab.setdefault(d, {})[s] = dict(attempted=len(R_), valid=v, failed=len(R_) - v)
        L.append(f"| {C.short(d)} | " + " | ".join(cells) + " |")
    J["per_door_split"] = tab

    # ---------------- per-door scripted quality (all splits pooled) + trajectory stats
    allr = [r for s in splits for r in recs[s]]
    L += ["", "## 3. Per-door scripted-policy quality (all generated splits pooled)", "",
          "Error = achieved − requested, over rollouts that kept the handle. Retention = handle kept / attempted.", "",
          "| door | split | n | retention | MAE | bias | success | failures | native len (mean) | pull track err cm (mean) | grasp finger width cm (median) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    per = {}
    for d in doors:
        R_ = [r for r in allr if r["door"] == d]
        kept = [r for r in R_ if r["usable"]]
        e = np.array([r["achieved_openness"] - r["requested_openness"] for r in kept]) if kept else np.array([np.nan])
        ei = np.array([r["achieved_openness"] - r["requested_openness"] for r in kept
                       if 0.1 <= r["requested_openness"] <= 0.9]) if kept else np.array([np.nan])
        fails = Counter(r["failure"] or "none" for r in R_)
        nl = [r["row_end_step"] for r in R_ if r.get("row_end_step")]
        te = [r["track_err_pull_cm"] for r in R_ if r.get("track_err_pull_cm") is not None]
        gw = [100 * r["grasp"]["finger_width_m"] for r in R_ if r.get("grasp")]
        per[d] = dict(split=C.door_split(cfg, d), n=len(R_), retention=len(kept) / max(len(R_), 1),
                      mae=float(np.nanmean(np.abs(e))), bias=float(np.nanmean(e)),
                      bias_interior=float(np.nanmean(ei)) if len(ei) else None,
                      success=sum(r["success"] for r in R_) / max(len(R_), 1), failures=dict(fails),
                      native_len=float(np.mean(nl)) if nl else None, track_err_cm=float(np.mean(te)) if te else None,
                      grasp_width_cm=float(np.median(gw)) if gw else None)
    med_ret = float(np.median([v["retention"] for v in per.values()]))
    for d, v in per.items():
        flags = []
        if v["retention"] < FLAG_RETENTION or v["retention"] < med_ret - FLAG_GAP:
            flags.append("low retention")
        v["flags"] = flags
        L.append(f"| {C.short(d)} | {v['split']} | {v['n']} | {v['retention']:.2f} | {v['mae']:.3f} | {v['bias']:+.3f} | "
                 f"{v['success']:.2f} | {v['failures']} | {v['native_len']:.0f} | {v['track_err_cm']:.2f} | "
                 f"{v['grasp_width_cm']:.1f} |" + (f" **{', '.join(flags)}**" if flags else ""))
    # trajectory-stat outliers (robust z across doors)
    for key in ("mae", "track_err_cm", "native_len"):
        vals = np.array([per[d][key] for d in doors], float)
        med, mad = np.median(vals), np.median(np.abs(vals - np.median(vals))) + 1e-9
        for d, x in zip(doors, vals):
            if abs(x - med) / (1.4826 * mad) > 3.5:
                per[d]["flags"].append(f"{key} outlier ({x:.3f} vs median {med:.3f})")
    cp = os.path.join(od, "door_ceilings.json")
    ceil = json.load(open(cp)) if os.path.exists(cp) else {}
    for d in per:
        c = ceil.get(d, {})
        per[d].update(obstruction_openness=c.get("obstruction_openness"), obstruction_geoms=c.get("obstruction_geoms"),
                      max_achieved_kept=c.get("max_achieved_kept"),
                      high_target_success=f"{c.get('n_requested_ge_0p9_success')}/{c.get('n_requested_ge_0p9')}" if c else None)
        if c.get("max_achieved_kept") is not None and c["max_achieved_kept"] < 0.95:
            per[d]["flags"].append(f"openness ceiling {c['max_achieved_kept']:.3f}"
                                   + (f" (door hits {c['obstruction_geoms'][0]} at {c['obstruction_openness']:.3f})"
                                      if c.get("obstruction_openness") else ""))
    J["per_door"] = per
    J["door_ceilings_file"] = cp if ceil else None
    flagged = {d: v["flags"] for d, v in per.items() if v["flags"]}
    L += ["", f"Flagged doors (retention < {FLAG_RETENTION}, or > {FLAG_GAP} below the median {med_ret:.2f}, or a robust-z > 3.5 "
          f"outlier in MAE / tracking error / native length): **{flagged if flagged else 'none'}**", ""]

    # ---------------- coverage
    L += ["## 4. Requested vs achieved coverage", ""]
    cov = {}
    fig, axs = plt.subplots(1, len(splits), figsize=(3.6 * len(splits), 3.6), sharey=True)
    for ax, s in zip(np.atleast_1d(axs), splits):
        R_ = recs[s]
        t = np.array([r["requested_openness"] for r in R_])
        ach = np.array([r["achieved_openness"] if r.get("achieved_openness") is not None else np.nan for r in R_])
        kept = np.array([bool(r["usable"]) for r in R_])
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.scatter(t[kept], ach[kept], s=6, alpha=0.5, color="#C9502E", label="handle held")
        ax.scatter(t[~kept], ach[~kept], s=14, facecolors="none", edgecolors="#3D3D3A", label="not held")
        ax.set_title(f"{s} (n={len(R_)})", fontsize=10)
        ax.set_xlabel("requested")
        ax.grid(alpha=0.3)
        va = ach[kept]
        cov[s] = dict(n=len(R_), n_usable=int(kept.sum()),requested_lt_0p1=int((t < 0.1).sum()), requested_eq_0=int((t == 0).sum()),
                      requested_gt_0p9=int((t > 0.9).sum()), requested_eq_1=int((t == 1).sum()),
                      achieved_valid_lt_0p1=int((va < 0.1).sum()), achieved_valid_gt_0p9=int((va > 0.9).sum()),
                      achieved_valid_gt_0p95=int((va > 0.95).sum()), achieved_valid_max=float(np.nanmax(va)) if len(va) else None,
                      requested_hist=hist10(t), achieved_valid_hist=hist10(va))
        assert sum(cov[s]["requested_hist"]) == len(R_) and sum(cov[s]["achieved_valid_hist"]) == len(va), s
    np.atleast_1d(axs)[0].set_ylabel("achieved openness (after hold)")
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(od, "fig_data_coverage.png"), dpi=120)
    plt.close(fig)
    J["coverage"] = cov
    L += ["![](fig_data_coverage.png)", "",
          "**This shows** requested vs simulator-measured openness for every scripted rollout, one panel per split "
          "(dashed = exact; hollow = handle not held). Points on the diagonal mean the scripted label matches the request.", "",
          "| split | req < 0.1 | req = 0 | req > 0.9 | req = 1 | achieved (valid) < 0.1 | achieved (valid) > 0.9 | > 0.95 | max achieved |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {s} | {c['requested_lt_0p1']} | {c['requested_eq_0']} | {c['requested_gt_0p9']} | {c['requested_eq_1']} | "
          f"{c['achieved_valid_lt_0p1']} | {c['achieved_valid_gt_0p9']} | {c['achieved_valid_gt_0p95']} | {c['achieved_valid_max']:.3f} |"
          for s, c in cov.items()]
    L += ["", "| split | histogram (0.1 bins) requested | achieved (valid) |", "|---|---|---|"]
    L += [f"| {s} | {c['requested_hist']} | {c['achieved_valid_hist']} |" for s, c in cov.items()]

    # ---------------- seeds
    L += ["", "## 5. Seed ranges", "", "| split | configured [lo, hi) | observed min–max | n |", "|---|---|---|---|"]
    sd = {}
    for s in ["pilot"] + splits:
        R_ = recs.get(s) or [REC.load_rec(raw, s, m["rollout_id"]) for m in REC.read_manifest(raw, s) if m["status"] == "done"]
        ss = [r["seed"] for r in R_]
        sd[s] = dict(configured=cfg["seeds"][s], observed=[min(ss), max(ss)] if ss else None, n=len(ss))
        L.append(f"| {s} | {cfg['seeds'][s]} | {sd[s]['observed']} | {len(ss)} |")
    L.append(f"| unseen_test | {cfg['seeds']['unseen_test']} | not generated | 0 |")
    J["seeds"] = sd

    # ---------------- checks json (leakage, duplicates, frame, init)
    cj = os.path.join(od, "checks_" + "_".join(splits) + ".json")
    if os.path.exists(cj):
        G = json.load(open(cj))["gates"]
        J["gates"] = G
        L += ["", "## 6. Gates (scripts/robocasa/cs230/check_pipeline.py)", ""]
        L += [f"- **{k}**: {'PASS' if v['ok'] else 'FAIL'}: {v['detail']}" for k, v in G.items()]
    ds = os.path.join(od, "dataset_summary.json")
    if os.path.exists(ds):
        D = json.load(open(ds))
        J["duplicates"] = D.get("duplicates")
        L += [f"- **duplicate native rows** (5-decimal hash, all generated splits): {D['duplicates']['n_groups']} groups"]

    # ---------------- unseen doors
    unseen_val, unseen_test = cfg["_split"]["unseen_val"][0], cfg["_split"]["unseen_test"][0]
    L += ["", "## 7. Unseen doors", ""]
    npz_doors = {}
    for s in splits:
        p = os.path.join(vdir, f"{cfg['version']}_{s}.npz")
        if os.path.exists(p):
            npz_doors[s] = Counter(map(str, np.load(p, allow_pickle=True)["meta_door"]))
    r066_train = sum(npz_doors.get(s, {}).get(unseen_val, 0) for s in ("train", "val_seen"))
    r066_raw = sum(1 for s in ("train", "val_seen", "test_seen") for r in recs.get(s, []) if r["door"] == unseen_val)
    L.append(f"- **{C.short(unseen_val)} (unseen validation)**: {r066_train} rows in train/val_seen NPZs, {r066_raw} raw rollouts in "
             f"train/val_seen/test_seen; {npz_doors.get('unseen_val', {}).get(unseen_val, 0)} rows only in `unseen_val`.")
    import re
    hits, prose = [], []
    tshort = C.short(unseen_test)
    # DATA reference = a door field, a door-keyed entry, a rollout id, an NPZ meta_door row, a file named after the
    # door or the unseen_test split, or any mention inside a log. Reports that embed the split manifest itself
    # (dataset_report.*, the built HTML pages) are excluded before matching: they name the door by design.
    data_pat = re.compile(r'"door"\s*:\s*"(%s|%s)"|"%s"\s*:|-%s-k\d' % (unseen_test, tshort, unseen_test, tshort))
    for root in ("data/cs230", "outputs/cs230", "models/cs230"):
        for p in glob.glob(os.path.join(REPO, root, "**", "*"), recursive=True):
            if os.path.isdir(p):
                continue
            rel = os.path.relpath(p, REPO)
            base = os.path.basename(p)
            # report pages (local + downloaded published copies) embed the split manifest, which declares the
            # test door by name: they are reports, not data
            if base.startswith(("dataset_report", "PRETRAIN_FREEZE")) or "/_preaudit/" in rel or "/published_check/" in rel:
                continue
            if tshort in base or unseen_test in base or "unseen_test" in base:
                hits.append(rel)
                continue
            if base.endswith(".npz"):
                try:
                    z = np.load(p, allow_pickle=True)
                    if "meta_door" in z.files and unseen_test in set(map(str, z["meta_door"])):
                        hits.append(rel)
                except Exception:  # noqa: BLE001
                    pass
                continue
            if os.path.getsize(p) > 50e6 or not base.endswith((".json", ".jsonl", ".md", ".html", ".log", ".txt", ".csv", ".yaml")):
                continue
            txt = open(p, errors="ignore").read()
            if data_pat.search(txt) or (base.endswith(".log") and (tshort in txt or unseen_test in txt)):
                hits.append(rel)
            elif unseen_test in txt or tshort in txt:
                prose.append(rel)
    sim_recs = [r for s in recs for r in recs[s] if r["door"] == unseen_test]
    raw_dirs = [d for d in glob.glob(os.path.join(REPO, raw, "*")) if os.path.isdir(d) and "unseen_test" in d]
    J["r039_simulated"] = dict(records=len(sim_recs), unseen_test_raw_dirs=[os.path.relpath(d, REPO) for d in raw_dirs])
    J["r039_hits"] = hits
    J["r039_name_only_mentions"] = prose
    L.append(f"- **{tshort} (unseen test)**: searched every file name, every NPZ meta_door, and every JSON/JSONL/MD/HTML/"
             f"LOG/TXT/CSV/YAML file under data/cs230, outputs/cs230, models/cs230 (door fields, door-keyed entries, "
             f"rollout ids, any mention inside a log): **{len(hits)} data references** {hits[:5]}; simulated records "
             f"{len(sim_recs)}, unseen_test raw dirs {J['r039_simulated']['unseen_test_raw_dirs']}. Name-only mentions in prose "
             f"(limitations text, not data): {prose}. It is declared only in configs/robocasa/cs230/door_split_v1.yaml.")
    J["r066_train_rows"] = r066_train

    # ---------------- rotvec wrap + V5 sizes
    L += ["", "## 8. V5 rows (50 steps) and rotation-vector wrap check", "",
          "| npz | rows | doors | |rotvec| max (rad) | max per-sample jump (rad) | rows with jump > 0.3 | label range |",
          "|---|---|---|---|---|---|---|"]
    sizes = {}
    for s in splits:
        p = os.path.join(vdir, f"{cfg['version']}_{s}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        X = z["trajectories"]
        n = np.linalg.norm(X[:, :, 3:6], axis=-1)
        dn = np.linalg.norm(np.diff(X[:, :, 3:6], axis=1), axis=-1)
        sizes[s] = dict(rows=int(len(X)), shape=list(X.shape), doors=len(set(z["meta_door"])),
                        rotvec_max=float(n.max()), jump_max=float(dn.max()), n_jump=int((dn.max(1) > 0.3).sum()))
        L.append(f"| `{os.path.basename(p)}` | {len(X)} | {sizes[s]['doors']} | {n.max():.3f} | {dn.max():.3f} | "
                 f"{sizes[s]['n_jump']} | {z['openness'].min():.3f}–{z['openness'].max():.3f} |")
    J["v5_sizes"] = sizes

    # ---------------- training plan (estimate from the previous V5 run's file timestamps; no model loaded)
    import datetime
    import math
    prior = sorted(glob.glob("models/action_chunk/v5_encoder_holdout4/*_action_chunk_last.pt"))
    plan = dict(command="python scripts/robocasa/cs230/train_v5.py --config configs/robocasa/cs230/v5_synthetic_v1.yaml",
                dry_run="python scripts/robocasa/cs230/train_v5.py --config configs/robocasa/cs230/v5_synthetic_v1.yaml --dry-run",
                train_rows=sizes.get("train", {}).get("rows"), val_rows=sizes.get("val_seen", {}).get("rows"),
                epochs=20000, batch_size=64)
    if prior and plan["train_rows"]:
        meta = json.load(open(prior[0][:-3] + ".meta.json"))
        t0 = datetime.datetime.fromisoformat(meta["created_at"])
        t1 = datetime.datetime.fromtimestamp(os.path.getmtime(prior[0]))
        n_prior = int(os.path.basename(prior[0]).split("_N")[1].split("_")[0])
        sec = (t1 - t0).total_seconds()
        ratio = math.ceil(plan["train_rows"] / 64) / math.ceil(n_prior / 64)
        plan.update(prior_run_rows=n_prior, prior_run_hours=sec / 3600, est_hours=sec * ratio / 3600,
                    basis=(f"previous V5 run (same config, {n_prior} rows, 20k epochs) took {sec/3600:.2f} h from its "
                           f"sidecar created_at to the _last.pt write; scaled by batches/epoch "
                           f"({math.ceil(plan['train_rows']/64)} vs {math.ceil(n_prior/64)}). Shared GPU: treat as +-50 %."))
    J["training_plan"] = plan
    L += ["", "## 9. Proposed training (NOT run)", "", f"- command: `{plan['command']}`",
          f"- rows: train {plan['train_rows']}, val_seen {plan['val_rows']}; 20000 epochs, batch 64",
          f"- estimated time: {plan.get('est_hours', float('nan')):.1f} h. Basis: {plan.get('basis')}"]
    os.makedirs(od, exist_ok=True)
    json.dump(C.jsonable(J), open(os.path.join(od, "dataset_report.json"), "w"), indent=1)
    open(os.path.join(od, "dataset_report.md"), "w").write("\n".join(L))
    print("\n".join(L))
    print("wrote", os.path.join(od, "dataset_report.md"))


if __name__ == "__main__":
    main()
