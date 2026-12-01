"""One table of every simulated lane (read-only over eval summaries + checkpoint metas).
    python analysis/aggregate_all.py [EVAL_RUN ...]   (default: every final_v1_* / retrieval_* run)
Writes results_all.json (list of lanes) and prints a markdown table. Every number is physical execution in simulation:
success = |achieved - requested| <= 0.10 and handle held; failed executions are counted, never dropped."""
import glob
import json
import os
import sys

E_ = "outputs/cs230/cs230_v1/eval"
runs = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(f"{E_}/final_v1_*") + glob.glob(f"{E_}/retrieval_*"))
rows = {}
for run in runs:
    for split in ("val_seen", "unseen_val"):
        p = f"{E_}/{run}/anchor_edit_{split}_summary.json"
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        for name, m in s["models"].items():
            if name.endswith(":unedited") and not name.startswith("nopair_rank_s42:"):
                continue                                  # keep one unedited-anchor reference lane
            pv = s["provenance"][name.split(":")[0]]
            r = rows.setdefault((run, name), dict(run=run, lane=name))
            a = m["all"]
            r[split] = dict(n=a["n"], n_success=a["n_success"], mae=a["mae"], bias=a["bias"], failures=a["failures"],
                            ends_excluded_success=sum(c["success"] for t, cs in m["per_target"].items() if t not in ("0.0", "1.0") for c in cs))
            if "ckpt" in pv:
                meta = json.load(open(pv["ckpt"].replace(".pt", ".meta.json")))
                hp = meta["hp"]
                r.update(kind="unedited anchor" if name.endswith(":unedited") else "direct" if hp.get("direct_condition") else "latent edit",
                         arm=meta["arm"], seed=hp["seed"], lambda_rank=hp["lambda_rank"], lambda_pair=hp["lambda_pair"],
                         alpha=hp["alpha"], min_gap=hp.get("min_gap", 0.0), n_train=meta["n_train"], epoch=meta["epoch"],
                         train_labels=("visual" if "visual_labels" in (meta.get("train_labels") or "") else
                                       os.path.basename(meta["train_labels"]).replace("_train.npz", "") if meta.get("train_labels") else "simulator"),
                         calib_labels=("none" if hp.get("direct_condition") else "visual" if "visual_labels" in str(pv.get("calibration_labels"))
                                       else "simulator" if "simulator" in str(pv.get("calibration_labels")) else
                                       os.path.basename(str(pv.get("calibration_labels"))).replace("_train.npz", "")),
                         calib_rule=(pv.get("calibration_rule") or "")[:24], z0_r=pv.get("train_z0_pearson_vs_simulator_openness"),
                         val_recon=meta.get("val", {}).get("recon"), checkpoint="selected" if meta.get("saved_as") == "best" else "final")
            else:
                r.update(kind="retrieval", arm="-", seed=None, lambda_rank=None, lambda_pair=None, n_train=pv["n_library"],
                         train_labels="-", calib_labels="visual" if "visual_labels" in pv["labels"] else "simulator",
                         calib_rule="nearest label", z0_r=None, val_recon=None, epoch=None, checkpoint="-", alpha=None, min_gap=None)
out = sorted(rows.values(), key=lambda r: (r["kind"], str(r["train_labels"]), str(r["calib_labels"]), r["n_train"], r["lane"]))
json.dump(out, open("analysis/results_all.json", "w"), indent=1)
print("| lane | kind | input | train labels | rank w | edit w | n train | lookup labels | lookup | seed | seen | seen MAE | seen failures | R066 | z0 r | val recon |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in out:
    vs, uv = r.get("val_seen"), r.get("unseen_val")
    if not (vs and uv):
        print(f"| {r['lane']} | incomplete |"); continue
    f = ", ".join(f"{k} {v}" for k, v in vs["failures"].items() if k != "none")
    g = lambda v, fmt: "-" if v is None else format(v, fmt)   # noqa: E731
    print(f"| {r['lane']} | {r['kind']} | {r['arm']} | {r['train_labels']} | {g(r['lambda_rank'], 'g')} | {g(r['lambda_pair'], 'g')} | {r['n_train']} | "
          f"{r['calib_labels']} | {r['calib_rule']} | {r['seed']} | {vs['n_success']}/{vs['n']} | {vs['mae']:.3f} | {f} | {uv['n_success']}/{uv['n']} | "
          f"{g(r['z0_r'], '+.2f')} | {g(r['val_recon'], '.3f')} |")
