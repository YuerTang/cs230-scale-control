"""Reports + figures for the CS230 experiment. Every figure gets a "this shows" caption.

    python scripts/robocasa/cs230/make_report.py pilot                       # Phase 5 pilot report
    python scripts/robocasa/cs230/make_report.py final --run <eval run> --train-run <train name>
    python scripts/robocasa/cs230/make_report.py freeze --ckpt <pt> --run <eval run>   # Phase 11 gate

Outputs under <paths.out_dir>/ : pilot_report.md + pilot_results.json + fig_pilot_*.png,
results.md + results.json + fig_*.png, FROZEN.json.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402

LANE_COL = {"scripted": "#3D3D3A", "oracle": "#3D3D3A", "recon": "#1A9A6E", "gen": "#C9502E", "anchor": "#8B5FA0"}
CLAIM = ("Experiment claim: V5 generation takes the door, the timing (native length) and the other 31 latent "
         "values from a same-door anchor rollout and changes only z0. The evaluation therefore measures "
         "same-door, anchor-conditioned scale editing. On an unseen door (R066 validation, R039 test) it is a "
         "one-anchor adaptation case study, not zero-shot door-independent generalisation.")
LIMITATIONS = [
    CLAIM,
    "Only one unseen validation door (R066) and one unseen test door (R039); door-level results are case studies, not statistical evidence of generalisation.",
    "The scripted controller uses privileged geometry (true hinge and handle pose from the simulator).",
    "Pull-only control (no release-and-push); high openness is reachable in the pilot, but this may not hold for every door.",
    "Synthetic trajectories (one scripted strategy + controlled noise) may not match human trajectory diversity.",
    "V5 is an unchanged baseline; architecture changes are future work.",
    "All rollouts share one kitchen, one base pose and one arm home pose by design.",
]


def fig_save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return os.path.basename(path)


def openness_time_plot(series_list, path, title):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cmap = plt.get_cmap("copper")
    for t, o, label, end in series_list:
        ax.plot(o, color=cmap(0.15 + 0.8 * min(t, 1.0)), lw=1.4, label=label)
        if end is not None and end < len(o):
            ax.plot(end - 1, o[end - 1], "o", ms=4, color=cmap(0.15 + 0.8 * min(t, 1.0)))
    ax.set_xlabel("simulator step")
    ax.set_ylabel("right-door openness")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    return fig_save(fig, path)


def hinge_plot(paths, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    cmap = plt.get_cmap("copper")
    for t, P, label in paths:
        P = np.asarray(P)
        ax.plot(P[:, 0], P[:, 1], color=cmap(0.15 + 0.8 * min(t, 1.0)), lw=1.3)
        ax.plot(P[0, 0], P[0, 1], "k.", ms=3)
    th = np.linspace(0, np.pi / 2, 50)
    for r in sorted(set(round(float(np.hypot(*np.asarray(P)[-1, :2])), 2) for _, P, _ in paths))[:1]:
        pass
    ax.plot([0], [0], "k^", ms=7)
    ax.annotate("hinge", (0, 0), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("hinge x (m): toward closed handle")
    ax.set_ylabel("hinge y (m): opening direction")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=10)
    return fig_save(fig, path)


# ---------------------------------------------------------------- pilot
def pilot(cfg):
    raw = cfg["paths"]["raw_dir"]
    od = cfg["paths"]["out_dir"]
    os.makedirs(od, exist_ok=True)
    man = REC.read_manifest(raw, "pilot")
    rows, series = [], []
    for m in man:
        r = REC.load_rec(raw, "pilot", m["rollout_id"]) if m["status"] == "done" else None
        if r is None:
            rows.append(dict(rollout_id=m["rollout_id"], status="missing"))
            continue
        rows.append(dict(rollout_id=r["rollout_id"], door=r["door"], seed=r["seed"], requested=r["requested_openness"],
                         achieved=r.get("achieved_openness"), scale_error=r.get("scale_error"),
                         handle_kept=r["handle_kept"], success=r["success"], failure=r["failure"], reason=r["reason"],
                         track_err_pull_cm=r.get("track_err_pull_cm"), runtime_s=r["runtime_s"],
                         pull_steps=r["params"]["pull_steps"], profile=r["params"]["profile"],
                         max_openness=r.get("max_openness"), grasp=r.get("grasp")))
        if r.get("has_series"):
            S = REC.load_series(raw, "pilot", r["rollout_id"])
            series.append((r, S))
    per_door = defaultdict(list)
    for r in rows:
        if "door" in r:
            per_door[r["door"]].append(r)
    max_reach = {d: max((x["achieved"] or 0) for x in v if x["handle_kept"]) for d, v in per_door.items()}
    checks = json.load(open(os.path.join(od, "checks_pilot.json"))) if os.path.exists(os.path.join(od, "checks_pilot.json")) else {}
    oracle_p = os.path.join(od, "eval", "pilot_oracle", "pilot_metrics.json")
    oracle = json.load(open(oracle_p))["metrics"]["oracle"]["all"] if os.path.exists(oracle_p) else None

    figs = {}
    for d in sorted(per_door):
        sl = [(r["requested_openness"], S["openness"], f"o*={r['requested_openness']:.1f}", r["row_end_step"])
              for r, S in series if r["door"] == d]
        figs[f"open_{d}"] = openness_time_plot(sl, os.path.join(od, f"fig_pilot_openness_{C.short(d)}.png"),
                                               f"{C.short(d)} pilot: openness vs step (dot = end of pull)")
    hp = [(r["requested_openness"], S["act_pos_hinge"], r["rollout_id"]) for r, S in series]
    figs["hinge"] = hinge_plot(hp, os.path.join(od, "fig_pilot_hinge.png"), "pilot: executed grip-site paths, hinge frame (all doors)")
    res = dict(created=time.strftime("%F %T"), config_sha1=cfg["_config_sha1"], split_sha1=cfg["_split_sha1"],
               n_planned=len(man), n_done=sum(1 for m in man if m["status"] == "done"),
               n_success=sum(1 for r in rows if r.get("success")), max_reachable_openness=max_reach,
               failures=dict(Counter(r.get("failure") or "none" for r in rows if "door" in r)),
               runtime_s=dict(mean=float(np.mean([r["runtime_s"] for r in rows if "runtime_s" in r])),
                              max=float(np.max([r["runtime_s"] for r in rows if "runtime_s" in r]))),
               gates=checks.get("gates"), oracle_replay=oracle, rollouts=rows)
    json.dump(C.jsonable(res), open(os.path.join(od, "pilot_results.json"), "w"), indent=1)
    L = ["# CS230 pilot: scripted opener feasibility", "",
         f"Generated {res['created']} · config `{cfg['version']}` ({cfg['_config_sha1'][:10]}) · split ({cfg['_split_sha1'][:10]})", "",
         f"Doors {', '.join(C.short(d) for d in cfg['pilot']['doors'])} × targets {cfg['pilot']['targets']} × "
         f"{cfg['pilot']['seeds_per_target']} seeds = **{res['n_planned']} planned, {res['n_done']} run, {res['n_success']} success** "
         f"(|o − o*| ≤ {cfg['success_tol']} with the handle held after a {cfg['settle_steps']}-step hold).", "",
         "## Gates", ""]
    for k, v in (checks.get("gates") or {}).items():
        L.append(f"- **{k}**: {'PASS' if v['ok'] else 'FAIL'}: {v['detail']}")
    L += ["", "## Per rollout", "",
          "| rollout | o* | achieved | error | handle kept | failure | pull steps / profile | track err (cm) | runtime (s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["rollout_id"]):
        if "door" not in r:
            L.append(f"| {r['rollout_id']} | missing | | | | | | | |")
            continue
        L.append(f"| {r['rollout_id']} | {r['requested']:.2f} | {r['achieved']:.3f} | {r['scale_error']:+.3f} | "
                 f"{'yes' if r['handle_kept'] else 'no'} | {r['failure'] or '–'} | {r['pull_steps']} / {r['profile']} | "
                 f"{(r['track_err_pull_cm'] or 0):.2f} | {r['runtime_s']:.1f} |")
    L += ["", "## Maximum reachable openness observed (handle held)", ""]
    L += [f"- {C.short(d)}: {v:.3f}" for d, v in sorted(max_reach.items())]
    if oracle:
        L += ["", "## Replay check: reference rows through the eval lane", "",
              f"Each pilot rollout was converted to its V5 row (50 samples), sent back to native length, and "
              f"replayed through WBIK + {cfg['settle_steps']}-step hold: MAE {oracle['mae']:.3f}, bias {oracle['bias']:+.3f}, "
              f"Pearson {oracle['pearson']:.3f}, success {oracle['success_rate']:.2f}, not held {oracle.get('not_held_rate', oracle.get('contact_loss_rate')):.2f}, "
              f"failures {oracle['failures']}. This is the oracle floor of the evaluation ladder: the 50-sample V5 "
              f"representation slightly undershoots high openness."]
    L += ["", "## Figures", ""]
    for d in sorted(per_door):
        L += [f"![]({figs['open_' + d]})", "",
              f"**This shows** right-door openness at every simulator step for the 9 {C.short(d)} pilot rollouts "
              f"(colour = requested openness, light → dark = 0 → 1). The dot marks the end of the pull; the flat tail is "
              f"the {cfg['settle_steps']}-step hold, where the final value is read.", ""]
    L += [f"![]({figs['hinge']})", "",
          "**This shows** every pilot grip-site path in the hinge frame (hinge at the triangle; +x toward the closed handle, "
          "+y the opening direction). Paths start at the robot's home pose (dot), approach the handle, then follow the "
          "hinge arc; the arc length grows with the requested openness.", "",
          "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    open(os.path.join(od, "pilot_report.md"), "w").write("\n".join(L))
    print("wrote", os.path.join(od, "pilot_report.md"))


# ---------------------------------------------------------------- final
def final(cfg, run, train_run):
    od = cfg["paths"]["out_dir"]
    ed = os.path.join(od, "eval", run)
    res = dict(run=run, created=time.strftime("%F %T"))
    L = ["# CS230 milestone: synthetic fridge doors + unchanged V5 baseline", "",
         f"config `{cfg['version']}` ({cfg['_config_sha1'][:10]}), split ({cfg['_split_sha1'][:10]}), eval run `{run}`", ""]
    man = cfg["_split"]
    L += ["## Doors and split", "", "| door | split | hinge→handle r (m) | handle z (m) | door width (m) |", "|---|---|---|---|---|"]
    for d, v in sorted(man["doors"].items()):
        L.append(f"| {C.short(d)} | {v['split']} | {v['r']:.3f} | {v['handle_z']:.3f} | {v['door_width']:.3f} |")
    ds = os.path.join(od, "dataset_summary.json")
    if os.path.exists(ds):
        S = json.load(open(ds))
        res["dataset"] = S
        L += ["", "## Dataset", "", "| rollout split | planned | attempted | valid | failed | success | failures |",
              "|---|---|---|---|---|---|---|"]
        for s, v in S.items():
            if s == "duplicates":
                continue
            L.append(f"| {s} | {v['planned']} | {v['attempted']} | {v['valid']} | {v['failed']} | {v['success']} | {v['failures']} |")
        L.append(f"\nDuplicate native rows: {S['duplicates']['n_groups']} groups.")
    pr = os.path.join(od, "pilot_results.json")
    if os.path.exists(pr):
        P = json.load(open(pr))
        L += ["", "## Pilot", "", f"{P['n_success']}/{P['n_planned']} success; max reachable openness {P['max_reachable_openness']}; "
              f"failures {P['failures']}. Full table: `pilot_report.md`."]
    figs = []
    for split in ("test_seen", "unseen_val", "unseen_test"):
        jp = os.path.join(ed, f"{split}.jsonl")
        mp = os.path.join(ed, f"{split}_metrics.json")
        if not os.path.exists(jp):
            continue
        rows = [json.loads(x) for x in open(jp)]
        M = json.load(open(mp))["metrics"]
        res[split] = M
        lanes = [l for l in ("oracle", "recon", "anchor", "gen") if l in M]
        L += ["", f"## {split}: ladder", "",
              "| lane | n | MAE | bias | success (≤%.2f, held) | Pearson | not held | failures |" % cfg["success_tol"],
              "|---|---|---|---|---|---|---|---|"]
        for l in lanes:
            a = M[l]["all"]
            L.append(f"| {l} | {a['n']} | {a['mae']:.3f} | {a['bias']:+.3f} | {a['success_rate']:.2f} | "
                     f"{(a['pearson'] if a['pearson'] is not None else float('nan')):.3f} | {a['not_held_rate']:.2f} | {a['failures']} |")
        L += ["", f"### {split}: per door", "", "| door | " + " | ".join(f"{l} MAE / bias / succ / r" for l in lanes) + " |",
              "|---|" + "---|" * len(lanes)]
        for d in sorted(M[lanes[0]]["per_door"]):
            cells = []
            for l in lanes:
                a = M[l]["per_door"].get(d) or {}
                cells.append(f"{a.get('mae', float('nan')):.3f} / {a.get('bias', float('nan')):+.3f} / "
                             f"{a.get('success_rate', float('nan')):.2f} / {(a.get('pearson') or float('nan')):.2f}")
            L.append(f"| {C.short(d)} | " + " | ".join(cells) + " |")
        L += ["", f"### {split}: per target bin (MAE)", "", "| o* | " + " | ".join(lanes) + " |", "|---|" + "---|" * len(lanes)]
        for b in sorted(M[lanes[0]]["per_bin"]):
            L.append(f"| {b} | " + " | ".join(f"{(M[l]['per_bin'][b] or {}).get('mae', float('nan')):.3f}" for l in lanes) + " |")
        fig, axs = plt.subplots(1, len(lanes), figsize=(4.2 * len(lanes), 4), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, l in zip(axs, lanes):
            R_ = [r for r in rows if r["lane"] == l and r["achieved"] is not None]
            t = np.array([r["target"] for r in R_]) + np.random.default_rng(0).uniform(-0.012, 0.012, len(R_))
            a = np.array([r["achieved"] for r in R_])
            kept = np.array([r["handle_kept"] for r in R_])
            ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
            ax.scatter(t[kept], a[kept], s=10, color=LANE_COL[l], alpha=0.7, label="handle held")
            ax.scatter(t[~kept], a[~kept], s=14, facecolors="none", edgecolors=LANE_COL[l], label="contact lost")
            ax.set_title(f"{l}: MAE {M[l]['all']['mae']:.3f}", fontsize=10)
            ax.set_xlabel("target (oracle/recon: reference achieved; gen/anchor: requested o*)", fontsize=8)
            ax.grid(alpha=0.3)
        axs[0].set_ylabel("achieved openness")
        axs[0].legend(fontsize=8)
        f = fig_save(fig, os.path.join(od, f"fig_{run}_{split}_scatter.png"))
        L += ["", f"![]({f})", "", f"**This shows** requested vs achieved openness for every {split} case in each lane "
              "(dashed = perfect scale control; hollow = handle lost). Oracle replays the scripted reference, recon "
              "encodes+decodes it, gen changes only z0 on a fixed same-door anchor."]
        for l in lanes:
            R_ = sorted([r for r in rows if r["lane"] == l and r["door"] == sorted(set(r["door"] for r in rows))[0]],
                        key=lambda r: r["target"])
            sl = [(r["target"], r["openness_t"], f"{r['target']:.1f}", None) for r in R_ if r["openness_t"]]
            if sl:
                f = openness_time_plot(sl, os.path.join(od, f"fig_{run}_{split}_{l}_openness.png"),
                                       f"{split} {l}: openness vs step ({C.short(R_[0]['door'])})")
                L += ["", f"![]({f})", "", f"**This shows** door openness over time for every {l} rollout on "
                      f"{C.short(R_[0]['door'])} (colour = requested openness); the tail is the {cfg['settle_steps']}-step hold."]
            hp = [(r["target"], r["traj_hinge"], "") for r in R_ if r.get("traj_hinge")]
            if hp:
                f = hinge_plot(hp, os.path.join(od, f"fig_{run}_{split}_{l}_hinge.png"), f"{split} {l}: executed paths, hinge frame")
                L += ["", f"![]({f})", "", f"**This shows** the executed grip-site paths of the {l} lane in the hinge frame for "
                      f"{C.short(R_[0]['door'])}; longer arcs should go with higher requested openness."]
    if train_run:
        cp = os.path.join(od, "train", train_run, "curves.jsonl")
        if os.path.exists(cp):
            cur = [json.loads(x) for x in open(cp)]
            tr = [(c["train/epoch"], c["train/recon_loss"], c["train/total_loss"]) for c in cur if "train/recon_loss" in c]
            va = [(c.get("train/epoch") or c.get("epoch"), c["val/recon_loss"], c["val/total_loss"]) for c in cur if "val/recon_loss" in c]
            if not tr:
                sys.exit(f"{cp} has no train/recon_loss lines: refusing to draw an empty loss figure")
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
            for k, name in ((1, "recon"), (2, "total")):
                ax[k - 1].plot([x[0] for x in tr], [x[k] for x in tr], label="train", color="#3D3D3A")
                if va and va[0][0] is not None:
                    ax[k - 1].plot([x[0] for x in va], [x[k] for x in va], label="val (seen doors)", color="#C9502E")
                ax[k - 1].set_yscale("log")
                ax[k - 1].set_title(f"{name} loss", fontsize=10)
                ax[k - 1].set_xlabel("epoch")
                ax[k - 1].legend(fontsize=8)
            f = fig_save(fig, os.path.join(od, f"fig_{train_run}_loss.png"))
            L += ["", "## Training", "", f"![]({f})", "", "**This shows** V5 training and seen-door validation loss "
                  "(log scale); the best checkpoint is the one with the lowest validation total loss."]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in LIMITATIONS]
    json.dump(C.jsonable(res), open(os.path.join(od, f"results_{run}.json"), "w"), indent=1)
    open(os.path.join(od, f"results_{run}.md"), "w").write("\n".join(L))
    print("wrote", os.path.join(od, f"results_{run}.md"))


def freeze(cfg, ckpt, run):
    od = cfg["paths"]["out_dir"]
    p = os.path.join(od, "FROZEN.json")
    if os.path.exists(p):
        sys.exit(f"{p} exists; refusing to overwrite a freeze")
    h = lambda f: hashlib.sha1(open(f, "rb").read()).hexdigest()
    tcfg = cfg["v5"]["train_config"]
    rec = dict(frozen_at=time.strftime("%F %T"), checkpoint=ckpt, checkpoint_sha1=h(ckpt),
               checkpoint_rule="lowest seen-door validation total loss (_best.pt)",
               train_config=tcfg, train_config_sha1=h(tcfg), experiment_config_sha1=cfg["_config_sha1"],
               split_sha1=cfg["_split_sha1"], success_tol=cfg["success_tol"], settle_steps=cfg["settle_steps"],
               metrics="MAE, bias, success(|o-o*|<=tol & held), Pearson, contact-loss rate, failure counts",
               eval_run=run, eval_scripts_sha1={f: h(f) for f in sorted(glob.glob("scripts/robocasa/cs230/*.py"))
                                                + sorted(glob.glob("src/quantification_mit/envs/robocasa/cs230/*.py"))})
    json.dump(rec, open(p, "w"), indent=1)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pilot", "final", "freeze"])
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", default=None)
    ap.add_argument("--train-run", default=None)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    if a.what == "pilot":
        pilot(cfg)
    elif a.what == "final":
        final(cfg, a.run, a.train_run)
    else:
        freeze(cfg, a.ckpt, a.run)


if __name__ == "__main__":
    main()
