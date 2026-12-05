"""Figure: is the scale coordinate linear, and does a single global line control the door? (validation data)

Top row    encoded z0 of the 208 seen-validation demonstrations against measured openness, one colour per door,
           with the global line fitted on the training demonstrations (R^2 on validation, spread of per-door slopes).
Bottom row physical execution with z0* = a o* + b (run linear_calib_v1): achieved against requested openness for the
           14 seen doors (colours) and the unseen door R066 (black); grey band = success tolerance 0.10.
Columns: ranking with measured labels, ranking with VLM labels (ours), no ranking loss. Seed 42 is drawn; numbers in
the titles are for seeds 42/43/44. Diagnostic: measured openness is used for plotting only.
    python analysis/figs/fig_linear.py
"""
import collections, json, sys
import numpy as np
sys.path.insert(0, "scripts/robocasa/cs230"); sys.path.insert(0, "analysis")
import style
from eval_anchor_edit import AnchorModel
from train_anchor_edit import load_labels
plt = style.use()
OUT = "analysis/figs"; EV = "outputs/cs230/cs230_v1/eval/linear_calib_v1"
VIS = "data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz"
tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True); va = np.load("data/cs230/cs230_v1/cs230_v1_val_seen.npz", allow_pickle=True)
Xt, Xv, yt, yv = tr["trajectories"].astype(np.float64), va["trajectories"].astype(np.float64), tr["openness"].astype(float), va["openness"].astype(float)
dv = np.array(list(map(str, va["meta_door"]))); doors = sorted(set(dv)); col = dict(zip(doors, plt.cm.tab20(np.arange(14))))
yvis = load_labels(VIS, list(map(str, tr["meta_rollout_id"]))).astype(float)
COLS = [("Ranking, measured labels", "nopair_rank", "_lin", None), ("Ranking, VLM labels (ours)", "nopair_visual", "_lin", yvis), ("No ranking loss (line from VLM labels)", "nopair_norank", "_vislin", yvis)]
rec = {s: collections.defaultdict(list) for s in ("val_seen", "unseen_val")}
for sp in rec:
    for l in open(f"{EV}/anchor_edit_{sp}.jsonl"):
        r = json.loads(l)
        if not r["lane"].endswith(":unedited"): rec[sp][r["lane"]].append(r)
num = {}
fig, ax = plt.subplots(2, 3, figsize=(16.5, 10.5))
for c, (title, stem, suf, ylab) in enumerate(COLS):
    R2, SL, SUC, MAE, R66, FIT = [], [], [], [], [], []
    for seed in (42, 43, 44):
        n = f"{stem}_s{seed}"; M = AnchorModel(f"models/cs230/final_v1/{n}/{n}_last.pt", None)
        enc = lambda X: np.concatenate([M.encode(X[s:s + 256]) for s in range(0, len(X), 256)])[:, 0]
        zt, zv = enc(Xt), enc(Xv); a, b = np.polyfit(yt if ylab is None else ylab, zt, 1)      # the line the evaluation used
        R2.append(1 - ((zv - (a * yv + b)) ** 2).sum() / ((zv - zv.mean()) ** 2).sum())
        sl = np.array([np.polyfit(yv[dv == d], zv[dv == d], 1)[0] for d in doors]); SL.append(sl.std() / abs(sl.mean()))
        rs = rec["val_seen"][n + suf]; SUC.append(sum(bool(r["success"]) for r in rs)); MAE.append(np.mean([abs(r["achieved"] - r["requested"]) for r in rs]))
        u = rec["unseen_val"][n + suf]; R66.append(sum(bool(r["success"]) for r in u))
        ra = np.array([[r["requested"], r["achieved"]] for r in rs]); FIT.append(np.corrcoef(ra[:, 0], ra[:, 1])[0, 1] ** 2)
        if seed == 42:
            t = ax[0, c]
            for d in doors: t.scatter(yv[dv == d], zv[dv == d], s=14, color=col[d], alpha=0.8)
            xx = np.array([0, 1]); t.plot(xx, a * xx + b, color=style.INK, lw=2)
            t.set_xlabel("measured openness"); t.set_ylabel("encoded $z_0$")
            t = ax[1, c]; t.fill_between([0, 1], [-0.1, 0.9], [0.1, 1.1], color=style.OAT, alpha=0.5, lw=0); t.plot([0, 1], [0, 1], color=style.INK, lw=1)
            for r in rs: t.scatter(r["requested"], r["achieved"], s=16, color=col[r["door"]], alpha=0.8)
            t.plot([r["requested"] for r in sorted(u, key=lambda r: r["requested"])], [r["achieved"] for r in sorted(u, key=lambda r: r["requested"])], "o--", color="black", ms=5, lw=1.2, label="unseen door R066")
            t.set_xlabel("requested openness"); t.set_ylabel("achieved openness"); t.set_ylim(-0.05, 1.1); t.legend(frameon=False, fontsize=11, loc="upper left")
    f3 = lambda v, k="{:.2f}": " / ".join(k.format(x) for x in v)
    ax[0, c].set_title(f"{title}\n$R^2$ of one line: {f3(R2)}\nper-door slope spread: {f3(SL)}", fontsize=13)
    ax[1, c].set_title(f"$z_0^*=a\\,o^*+b$: success {f3(SUC, '{:d}')} of 154\nerror {f3(MAE, '{:.3f}')}; R066 {f3(R66, '{:d}')} of 11", fontsize=13)
    num[stem] = dict(title=title, r2_one_line_val=R2, per_door_slope_cv=SL, linear_success_of_154=SUC, linear_mae=MAE, r066_of_11=R66, requested_achieved_r2=FIT)
fig.text(0.008, 0.75, "A  Learned representation", rotation=90, va="center", fontsize=15, fontweight="bold")
fig.text(0.008, 0.27, "B  Physical control", rotation=90, va="center", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0.02, 0, 1, 1)); style.save(fig, f"{OUT}/linear_control")
json.dump(num, open(f"{OUT}/linear_control_EVAL_ONLY.json", "w"), indent=1, default=float); print(json.dumps(num, indent=1, default=float))
