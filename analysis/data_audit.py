"""Dataset audit for the CS230 report: split-specific preprocessing statistics and trajectory diversity.

Loads ONLY the training rows, seen-door validation rows and the unseen validation door (R066).
The seen-door test split and the unseen test door (R039) are not opened. No simulation.
Positions are in the robot base frame (metres); rows are 50 resampled steps of [pos3, rotvec3, gripper].
"""
import glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, "analysis"); sys.path.insert(0, "scripts/robocasa/cs230")
import style
from train_anchor_edit import subset_rollouts, pre_pull_mask
plt = style.use()
OUT = "analysis"
D = "data/cs230/cs230_v1/cs230_v1_%s.npz"
NAMES = {"train": "training (14 doors)", "val_seen": "seen-door validation", "unseen_val": "unseen validation door"}
FEAT = ["x", "y", "z", "rx", "ry", "rz", "grip"]


def load(s):
    z = np.load(D % s, allow_pickle=True)
    return dict(X=z["trajectories"].astype(np.float32), y=z["openness"].astype(float), L=z["meta_prefix_len"].astype(int),
                door=np.array(list(map(str, z["meta_door"]))), rid=np.array(list(map(str, z["meta_rollout_id"]))),
                c=z["right_handle_pos_base"].astype(float))


S = {s: load(s) for s in NAMES}
tr = S["train"]


def stats(X):                      # exactly what trainer_anchor.PairData computes
    X = torch.as_tensor(X)
    return X.mean(dim=(0, 1)).numpy(), torch.clamp(X.std(dim=(0, 1)), min=1e-8).numpy()


m_full, s_full = stats(tr["X"])
L = ["## Per-split statistics (raw units)\n",
     "| split | rows | doors | openness mean ± sd | duration (s) mean [min, max] | " + " | ".join(f"{f} mean (sd)" for f in FEAT[:3]) + " |",
     "|---|---|---|---|---|---|---|---|"]
J = {"splits": {}, "subsets": {}}
for s, d in S.items():
    m, sd = stats(d["X"])
    zs = (m - m_full) / s_full
    J["splits"][s] = dict(rows=len(d["y"]), doors=len(set(d["door"])), mean=m.tolist(), std=sd.tolist(),
                          shift_in_train_sd=zs.tolist(), sd_ratio=(sd / s_full).tolist())
    L.append(f"| {NAMES[s]} | {len(d['y'])} | {len(set(d['door']))} | {d['y'].mean():.3f} ± {d['y'].std():.3f} | "
             f"{d['L'].mean()/20:.1f} [{d['L'].min()/20:.1f}, {d['L'].max()/20:.1f}] | "
             + " | ".join(f"{m[i]:.3f} ({sd[i]:.3f})" for i in range(3)) + " |")
L += ["", "## Each split after standardising with the training statistics\n",
      "Mean of each standardised feature (0 = same as training) and ratio of its spread to training (1 = same).\n",
      "| split | " + " | ".join(FEAT) + " |", "|---|" + "---|" * 7]
for s in S:
    r = J["splits"][s]
    L.append(f"| {NAMES[s]} | " + " | ".join(f"{a:+.2f} / {b:.2f}" for a, b in zip(r["shift_in_train_sd"], r["sd_ratio"])) + " |")

# statistics actually stored in the checkpoints (full data and reduced subsets)
L += ["", "## Statistics of reduced training subsets (recomputed per subset by the trainer)\n",
      "| demos per door | demos | largest mean shift vs full (in full-data sd) | spread ratio range | matches checkpoint buffers |",
      "|---|---|---|---|---|"]
for n in [2, 3, 5, 10, 18, 30, 50, None]:
    sel = np.arange(len(tr["y"])) if n is None else subset_rollouts(tr["rid"], tr["door"], n)
    m, sd = stats(tr["X"][sel])
    name = "nopair_rank_s42" if n is None else f"nopair_rank_n{n}_s42"
    ck = f"models/cs230/final_v1/{name}/{name}_last.pt"
    ok = "checkpoint missing"
    if os.path.exists(ck):
        sdict = torch.load(ck, map_location="cpu")
        ok = "yes" if (np.allclose(sdict["feat_mean"].numpy(), m, atol=1e-5) and np.allclose(sdict["feat_std"].numpy(), sd, atol=1e-5)) else "NO"
    J["subsets"][str(n or "all")] = dict(demos=len(sel), mean=m.tolist(), std=sd.tolist(), checkpoint_match=ok)
    L.append(f"| {n or 'all'} | {len(sel)} | {np.abs((m - m_full) / s_full).max():.2f} | {(sd / s_full).min():.2f}–{(sd / s_full).max():.2f} | {ok} |")
json.dump(J, open(f"{OUT}/split_stats.json", "w"), indent=1)

# ---- scripted-policy variation actually sampled (training rollouts) ----
P = []
for f in sorted(glob.glob("data/cs230/cs230_v1/raw/train/*.json")):
    j = json.load(open(f))
    if j.get("usable"):
        p = j["params"]
        P.append((j["rollout_id"], p["profile"], p["pull_steps"], p["grasp_offset_m"], p["d_pre_m"], p["lateral_wp_m"], p["roll_deg"]))
pid = {p[0]: p for p in P}
prof = np.array([pid[r][1] for r in tr["rid"]]); pull = np.array([pid[r][2] for r in tr["rid"]])
L += ["", "## Scripted-policy variation actually sampled (training demonstrations)\n", "| factor | values |", "|---|---|"]
L.append("| speed profile | " + ", ".join(f"{k} {int((prof == k).sum())}" for k in sorted(set(prof))) + " |")
for k, i, u in [("pull duration (steps at 20 Hz)", 2, ""), ("grasp offset along handle (cm)", 3, 100), ("pre-grasp distance (cm)", 4, 100),
                ("lateral waypoint offset (cm)", 5, 100), ("wrist roll (deg)", 6, 1)]:
    v = np.array([p[i] for p in P], float) * (u or 1)
    L.append(f"| {k} | {v.min():.1f} to {v.max():.1f}, mean {v.mean():.1f}, sd {v.std():.1f} |")

# ---- diversity numbers: same door, same openness ----
doors = sorted(set(tr["door"]))
pos = tr["X"][:, :, :3].astype(float)


def pdist(idx):
    A = pos[idx]
    d = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)).mean(-1)      # mean pointwise distance, (n, n)
    return d[np.triu_indices(len(idx), 1)]


same, diff = [], []
for d in doors:
    i = np.where(tr["door"] == d)[0]
    for o in np.arange(0.05, 1.0, 0.1):
        k = i[np.abs(tr["y"][i] - o) <= 0.05]
        if len(k) >= 2:
            same += list(pdist(k))
    lo, hi = i[tr["y"][i] < 0.2], i[tr["y"][i] > 0.8]
    A, B = pos[lo], pos[hi]
    diff += list(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)).mean(-1).ravel())
cent = np.stack([pos[tr["door"] == d].mean(0) for d in doors])
between = np.sqrt(((cent[:, None] - cent[None]) ** 2).sum(-1)).mean(-1)[np.triu_indices(len(doors), 1)]
L += ["", "## Trajectory diversity (mean point-to-point distance between two end-effector paths, cm)\n", "| comparison | median | 5th–95th percentile |", "|---|---|---|"]
for k, v in [("same door, openness within 0.05 (speed profile, grasp and approach variation)", same),
             ("same door, openness below 0.2 vs above 0.8 (the scale factor)", diff), ("mean path of different doors", between)]:
    v = np.array(v) * 100
    L.append(f"| {k} | {np.median(v):.1f} | {np.percentile(v, 5):.1f}–{np.percentile(v, 95):.1f} |")
open(f"{OUT}/split_stats.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ---- figure ----
fig, ax = plt.subplots(2, 3, figsize=(17, 10))
tab = plt.cm.tab20(np.arange(14))
a = ax[0, 0]                                             # all doors, top view
for k, d in enumerate(doors):
    for i in np.where(tr["door"] == d)[0][::7]:
        a.plot(tr["X"][i, :, 0], tr["X"][i, :, 1], color=tab[k], lw=0.9, alpha=0.6)
u = S["unseen_val"]
for i in range(0, len(u["y"]), 3):
    a.plot(u["X"][i, :, 0], u["X"][i, :, 1], color=style.INK, lw=1.6, ls="--")
a.set_title("(a) End-effector paths, top view\n14 training doors (colours), unseen door (dashed)"); a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.set_aspect("equal")
a = ax[0, 1]                                             # heights differ by door
for k, d in enumerate(doors):
    for i in np.where(tr["door"] == d)[0][::7]:
        a.plot(tr["X"][i, :, 1], tr["X"][i, :, 2], color=tab[k], lw=0.9, alpha=0.6)
for i in range(0, len(u["y"]), 3):
    a.plot(u["X"][i, :, 1], u["X"][i, :, 2], color=style.INK, lw=1.6, ls="--")
a.set_title("(b) Same paths, side view\nhandle height sets the pull height"); a.set_xlabel("y (m)"); a.set_ylabel("z (m)")
a = ax[0, 2]                                             # speed profiles, one door, near-full openings
d0 = doors[0]; pc = dict(zip(sorted(set(prof)), [style.CLAY, style.OLIVE, style.RUST, style.INK]))
i0 = np.where((tr["door"] == d0) & (tr["y"] > 0.85))[0]
for i in i0:
    t = np.linspace(0, tr["L"][i] / 20, 50)
    a.plot(t, np.linalg.norm(pos[i] - pos[i, 0], axis=1), color=pc[prof[i]], lw=1.5, alpha=0.8)
for k, c in pc.items():
    a.plot([], [], color=c, label=k.replace("_", " "))
a.legend(frameon=False, fontsize=11, title="speed profile", title_fontsize=11)
a.set_title(f"(c) One door, openness above 0.85 ({len(i0)} demos)\nsame outcome, different timing"); a.set_xlabel("time (s)"); a.set_ylabel("distance from start (m)")
a = ax[1, 0]
bins = np.arange(55, 156, 10)
a.hist([pull[prof == k] for k in pc], bins=bins, stacked=True, color=list(pc.values()), edgecolor="white", lw=0.5)
a.set_title("(d) Pull duration by speed profile\n(sampled per demonstration)"); a.set_xlabel("pull duration (steps at 20 Hz)"); a.set_ylabel("demonstrations")
a = ax[1, 1]
b = np.linspace(0, 40, 41)
a.hist(np.array(same) * 100, bins=b, density=True, color=style.OAT, alpha=0.9, label="same door, same openness")
a.hist(np.array(diff) * 100, bins=b, density=True, color=style.CLAY, alpha=0.75, label="same door, small vs large opening")
a.hist(between * 100, bins=b, density=True, color=style.OLIVE, alpha=0.75, label="different doors (mean paths)")
a.legend(frameon=False, fontsize=11); a.set_title("(e) How far apart are two paths?"); a.set_xlabel("mean point-to-point distance (cm)"); a.set_ylabel("density")
a = ax[1, 2]
for s, c in [("train", style.OAT), ("val_seen", style.CLAY), ("unseen_val", style.INK)]:
    a.hist(S[s]["y"], bins=np.linspace(0, 1, 11), density=True, histtype="step" if s != "train" else "stepfilled",
           color=c, lw=2.2, label=f"{NAMES[s]} ({len(S[s]['y'])})")
a.legend(frameon=False, fontsize=11, loc="upper center"); a.set_ylim(0, 3.6)
a.set_title("(f) Achieved openness by split"); a.set_xlabel("achieved openness"); a.set_ylabel("density")
fig.tight_layout()
style.save(fig, f"{OUT}/figs/R1b_trajectory_diversity")
