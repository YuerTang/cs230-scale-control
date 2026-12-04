"""Integrated dataset figure for the CS230 report (panels A-E) from recorded data only.

    python analysis/figs/dataset_pipeline.py
    -> dataset_pipeline.{png,pdf}, panels/panel_{A..E}.{png,pdf}, dataset_numbers.json

Reads: training rows, training final frames, raw training rollouts (per-step series and sampled parameters),
the unseen validation door, the door-split geometry file and the generation summary. No simulation, no rendering,
no model, no API call. The seen-door test rows and the unseen test door are not opened (only their row counts
from the generation summary and the test door's geometry from the split file are shown).
Positions: robot base frame, metres.
"""
import glob, io, itertools, json, os, sys
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, "analysis")
import style
plt = style.use()
import matplotlib as mpl
from matplotlib import cm, colors
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

mpl.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.linewidth": 0.9, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "standard"})
OUT = "analysis/figs"
DD = "data/cs230/cs230_v1"
CLAY, OLIVE, RUST, OAT, INK = style.CLAY, style.OLIVE, style.RUST, style.OAT, style.INK
OPEN = colors.LinearSegmentedColormap.from_list("open", [OAT, CLAY, RUST])
short = lambda d: "R" + d[-3:]

# ------------------------------------------------------------------ data
exp = yaml.safe_load(open("configs/robocasa/cs230/experiment_v1.yaml"))
split = yaml.safe_load(open("configs/robocasa/cs230/door_split_v1.yaml"))
tr = np.load(f"{DD}/cs230_v1_train.npz", allow_pickle=True)
y, L = tr["openness"].astype(float), tr["meta_prefix_len"].astype(int)
door = np.array(list(map(str, tr["meta_door"]))); rid = np.array(list(map(str, tr["meta_rollout_id"])))
X = tr["trajectories"].astype(float)
frames = np.load(f"{DD}/frames/cs230_v1_train_frames.npz", allow_pickle=True)
assert list(map(str, frames["rollout_id"])) == list(rid)
uv = np.load(f"{DD}/cs230_v1_unseen_val.npz", allow_pickle=True)
uvf = np.load(f"{DD}/frames/cs230_v1_unseen_val_frames.npz", allow_pickle=True)
REC = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{DD}/raw/train/*.json"))}
usable = [r for r in REC.values() if r["usable"]]
series = lambda r: np.load(f"{DD}/raw/train/{r}.npz", allow_pickle=True)
img = lambda fr, i, k=-1: Image.open(io.BytesIO(fr["frames_jpeg"][i, k]))
# final frame (end of pull) vs outcome measured after the hold, all usable training rollouts
gap = np.array([series(r["rollout_id"])["openness"][r["row_end_step"] - 1] - r["achieved_openness"] for r in usable])
NUM = dict(raw=dict(train=1400, val_seen=210, test_seen=462, unseen_val=33), kept=dict(train=1393, val_seen=208, test_seen=459, unseen_val=33),
           train_discarded={k: sum(1 for r in REC.values() if not r["usable"] and r["failure"] == k) for k in ["contact_lost"]},
           train_kept_but_missed_target=sum(1 for r in usable if not r["success"]),
           native_len=[int(L.min()), int(L.max()), float(L.mean())],
           frame_minus_settled=dict(mean=float(gap.mean()), abs_mean=float(np.abs(gap).mean()), abs_max=float(np.abs(gap).max())),
           request_error_mean=float(np.mean([abs(r["achieved_openness"] - r["requested_openness"]) for r in usable])),
           profiles={k: sum(1 for r in usable if r["params"]["profile"] == k) for k in exp["policy"]["profiles"]})
assert len(REC) == NUM["raw"]["train"] and len(usable) == NUM["kept"]["train"] == len(y)
json.dump(NUM, open(f"{OUT}/dataset_numbers.json", "w"), indent=1)
print(json.dumps(NUM, indent=1))
D0 = "Refrigerator079"
i0 = np.where(door == D0)[0]


class Region:
    """A rectangle of a figure (x0, y0, w, h in figure fractions) that panels draw into with relative coordinates."""

    def __init__(self, fig, rect=(0, 0, 1, 1)):
        self.figure, self.bounds = fig, rect

    def _xy(self, x, y):
        x0, y0, w, h = self.bounds
        return x0 + x * w, y0 + y * h

    def text(self, x, y, s, **kw):
        return self.figure.text(*self._xy(x, y), s, **kw)

    def add_axes(self, r):
        x0, y0, w, h = self.bounds
        return self.figure.add_axes([x0 + r[0] * w, y0 + r[1] * h, r[2] * w, r[3] * h])


def G(f, nr, nc, left, right, top, bottom, **kw):
    """Grid inside a region, with margins given relative to that region."""
    x0, y0, w, h = f.bounds
    return f.figure.add_gridspec(nr, nc, left=x0 + left * w, right=x0 + right * w, bottom=y0 + bottom * h, top=y0 + top * h, **kw)


def title(f, letter, text):
    f.text(0.005, 0.985, letter, fontsize=13, fontweight="bold", va="top", ha="left", color=INK)
    f.text(0.04, 0.975, text, fontsize=9.5, fontweight="bold", va="top", ha="left", color=INK)


def show(ax, im, label=None, sub=None):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6); s.set_color(INK)
    if label:
        ax.set_title(label, fontsize=8, pad=2)
    if sub:
        ax.set_xlabel(sub, fontsize=7.5, labelpad=2)


# ------------------------------------------------------------------ panel A
def panel_A(f):
    title(f, "A", "Object diversity: 16 refrigerator doors, one fixed kitchen and robot pose")
    g = G(f, 1, 4, left=0.012, right=0.70, top=0.83, bottom=0.25, wspace=0.05)
    for k, d in enumerate(["033", "061", "077", "086"]):
        im = Image.open(f"outputs/cs230/cs230_v1/audit/door_R{d}.jpg").crop((60, 22, 480, 420))
        geo = split["doors"][f"Refrigerator{d}"]
        show(f.figure.add_subplot(g[0, k]), im, f"door R{d}", f"{geo['r']*100:.0f} cm from hinge\n{geo['handle_z']:.2f} m high")
    ax = f.add_axes([0.79, 0.26, 0.20, 0.60])
    for d, geo in split["doors"].items():
        s = geo["split"]
        if s.startswith("excluded"):
            continue
        c, m, fc = {"train": (INK, "o", OAT), "unseen_val": (CLAY, "s", CLAY), "unseen_test": (RUST, "D", "none")}[s]
        ax.scatter(geo["r"] * 100, geo["handle_z"], s=26, marker=m, facecolor=fc, edgecolor=c, lw=1.0, zorder=3)
    for lab, (c, m, fc) in {"14 training doors": (INK, "o", OAT), "unseen validation door": (CLAY, "s", CLAY), "unseen test door (sealed)": (RUST, "D", "none")}.items():
        ax.scatter([], [], s=26, marker=m, facecolor=fc, edgecolor=c, lw=1.0, label=lab)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, handletextpad=0.2, borderaxespad=0.1)
    ax.set_xlabel("hinge to handle (cm)"); ax.set_ylabel("handle height (m)"); ax.set_ylim(0.93, 2.0); ax.set_xlim(26.5, 43.5); ax.set_yticks([1.0, 1.2, 1.4])
    f.text(0.36, 0.03, "Same camera for every door. Overlays mark the hinge axis and the handle.", fontsize=7.5, ha="center", color=INK, style="italic")


# ------------------------------------------------------------------ panel D
def panel_D(f):
    title(f, "D", "Scripted generation: 8 factors sampled independently for every rollout")
    g = G(f, 2, 4, left=0.075, right=0.985, top=0.80, bottom=0.27, wspace=0.30, hspace=1.25)
    P = lambda k, s=1.0: np.array([r["params"][k] for r in usable]) * s
    items = [("target openness", np.array([r["requested_openness"] for r in usable]), np.linspace(0, 1, 11), "uniform + extra near 0, 1"),
             ("grasp offset (cm)", P("grasp_offset_m", 100), 10, "uniform −2…2"),
             ("pre-grasp distance (cm)", P("d_pre_m", 100), 10, "uniform 6…12"),
             ("waypoint offset (cm)", P("lateral_wp_m", 100), 10, "uniform −3…3"),
             ("wrist roll (deg)", P("roll_deg"), 10, "uniform −5…5"),
             ("pull duration (steps)", P("pull_steps"), 10, "uniform 60…150")]
    axes = [f.figure.add_subplot(g[i // 4, i % 4]) for i in range(8)]
    for ax, (name, v, b, rule) in zip(axes, items):
        ax.hist(v, bins=b, color=OAT, edgecolor=INK, lw=0.5)
        ax.set_title(name, fontsize=7.8, pad=3); ax.set_xlabel(rule, fontsize=6.8, labelpad=1.5, style="italic"); ax.set_yticks([])
        ax.spines["left"].set_visible(False); ax.tick_params(axis="x", labelsize=6.8, pad=1)
    ax = axes[6]
    pr = NUM["profiles"]
    ax.bar(range(4), list(pr.values()), color=[CLAY, OLIVE, RUST, INK], width=0.7)
    ax.set_xticks(range(4)); ax.set_xticklabels([k.replace("_", "\n") for k in pr], fontsize=6.5); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title("speed profile (equal odds)", fontsize=7.8, pad=3); ax.tick_params(axis="x", pad=1)
    ax = axes[7]
    s0 = series(rid[i0[np.argmax(y[i0])]]); pull = np.array(list(map(str, s0["phase"]))) == "pull"
    c = s0["cmd_pos_base"][pull]; res = (c[1:-1] - 0.5 * (c[2:] + c[:-2])).ravel() * 1000        # second difference isolates the added noise
    ax.hist(res, bins=15, color=OAT, edgecolor=INK, lw=0.5); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title("position noise (mm)", fontsize=7.8, pad=3); ax.set_xlabel("Gaussian, sd 3 mm", fontsize=6.8, labelpad=1.5, style="italic"); ax.tick_params(axis="x", labelsize=6.8, pad=1)
    f.text(0.5, 0.065, "Sampled values of the 1,393 kept training demonstrations (noise: jitter of one recorded pull).\n"
           "Every demonstration is its own simulated rollout (100 per door); none is a crop or copy of another.",
           fontsize=7.2, ha="center", va="center", color=INK, style="italic", linespacing=1.35)


# ------------------------------------------------------------------ panel B
PH = [("approach_wp", "approach", OAT), ("pre_grasp", "pre-grasp", "#9C8F78"), ("approach", "reach", OLIVE), ("grasp", "grasp", INK), ("pull", "pull", CLAY), ("hold", "hold", RUST)]


def panel_B(f):
    title(f, "B", f"Recorded end-effector trajectories (door {short(D0)})")
    g = G(f, 2, 2, left=0.0, right=0.985, top=0.90, bottom=0.11, wspace=0.16, hspace=0.62, width_ratios=[1.25, 1])
    ax = f.figure.add_subplot(g[:, 0], projection="3d")
    pick = [i0[np.argmin(np.abs(y[i0] - t))] for t in np.linspace(0, 1, 9)]
    for i in pick:
        s = series(rid[i]); p = s["act_pos_base"]; ph = np.array(list(map(str, s["phase"])))
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=OPEN(y[i]), lw=1.3)
        gi = np.where(ph == "pull")[0][0]
        ax.scatter(*p[gi], marker="D", s=12, color=INK, depthshade=False); ax.scatter(*p[-1], marker="s", s=14, color=OPEN(y[i]), edgecolor=INK, lw=0.5, depthshade=False)
    ax.scatter(*p[0], marker="o", s=22, color="white", edgecolor=INK, lw=1.0, depthshade=False)
    for m, lab, fc in [("o", "start", "white"), ("D", "grasp", INK), ("s", "end (after hold)", CLAY)]:
        ax.scatter([], [], [], marker=m, s=16, color=fc, edgecolor=INK, lw=0.6, label=lab)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.98), fontsize=7, handletextpad=0.1)
    ax.set_xlabel("x (m)", labelpad=-9); ax.set_ylabel("y (m)", labelpad=-9); ax.set_zlabel("z (m)", labelpad=-9)
    ax.tick_params(labelsize=6, pad=-3); ax.view_init(elev=28, azim=-58); ax.set_box_aspect((1, 1.5, 0.7))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_major_locator(mpl.ticker.MaxNLocator(4)); a.pane.set_alpha(0.0)
    cb = f.figure.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=OPEN), ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, shrink=0.6)
    cb.set_label("achieved openness (9 independent rollouts)", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
    ax = f.figure.add_subplot(g[0, 1])                                # top-down, stages
    s = series(rid[pick[-1]]); p = s["act_pos_base"]; ph = np.array(list(map(str, s["phase"])))
    for key, lab, c in PH:
        m = np.where(ph == key)[0]; m = np.r_[m, min(m[-1] + 1, len(p) - 1)]
        ax.plot(p[m, 0], p[m, 1], color=c, lw=2.0, label=lab, solid_capstyle="round")
    ax.scatter(*p[-1, :2], marker="s", s=22, color=RUST, zorder=4)
    ax.legend(frameon=False, ncol=1, fontsize=6.8, loc="center left", bbox_to_anchor=(1.25, 0.5), handlelength=1.1, labelspacing=0.2, borderaxespad=0.0); ax.set_anchor("W")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)", labelpad=1); ax.set_ylabel("y (m)", labelpad=1); ax.set_title("Top view: stages of one rollout", fontsize=8.2, pad=3)
    ax = f.figure.add_subplot(g[1, 1])                                # same outcome, different motion
    pc = dict(zip(exp["policy"]["profiles"], [CLAY, OLIVE, RUST, INK]))
    same = i0[y[i0] > 0.9]
    for i in same:
        s = series(rid[i]); p = s["act_pos_base"]
        ax.plot(np.arange(len(p)) / 20, np.linalg.norm(p - p[0], axis=1), color=pc[REC[rid[i]]["params"]["profile"]], lw=0.9, alpha=0.85)
    for k, c in pc.items():
        ax.plot([], [], color=c, label=k.replace("_", " "))
    ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.0, labelspacing=0.15, borderaxespad=0.0, ncol=2, columnspacing=0.8)
    ax.set_xlabel("time (s)", labelpad=1); ax.set_ylabel("distance from start (m)", labelpad=1)
    ax.set_title(f"Same outcome (openness > 0.9), {len(same)} rollouts:\ndifferent speed profile, duration, grasp", fontsize=8.2, pad=3)


# ------------------------------------------------------------------ panel C
def panel_C(f):
    title(f, "C", "Physical outcomes: the last camera frame (the only image the VLM sees)")
    g = G(f, 2, 5, left=0.085, right=0.995, top=0.875, bottom=0.085, wspace=0.04, hspace=0.24)
    for k, t in enumerate([0, 0.25, 0.5, 0.75, 1.0]):
        i = i0[np.argmin(np.abs(y[i0] - t))]
        show(f.figure.add_subplot(g[0, k]), img(frames, i).resize((448, 448), Image.LANCZOS), f"openness {y[i]:.2f}")
    others = ["Refrigerator033", "Refrigerator061", "Refrigerator077", "Refrigerator086"]
    for k, d in enumerate(others):
        j = np.where(door == d)[0]; i = j[np.argmin(np.abs(y[j] - 0.5))]
        show(f.figure.add_subplot(g[1, k]), img(frames, i).resize((448, 448), Image.LANCZOS), f"{short(d)}: openness {y[i]:.2f}")
    yu = uv["openness"].astype(float); i = int(np.argmin(np.abs(yu - 0.5)))
    show(f.figure.add_subplot(g[1, 4]), img(uvf, i).resize((448, 448), Image.LANCZOS), f"R066 (unseen): {yu[i]:.2f}")
    f.text(0.036, 0.69, f"one door\n({short(D0)})", fontsize=8, ha="center", va="center", rotation=90, color=INK)
    f.text(0.036, 0.27, "five doors,\nabout half open", fontsize=8, ha="center", va="center", rotation=90, color=INK)
    f.text(0.54, 0.012, "Openness labels are the simulator measurement after the 40-step hold (ground truth, never shown to the VLM).", fontsize=7.5, ha="center", color=INK, style="italic")


# ------------------------------------------------------------------ panel E
def panel_E(f):
    title(f, "E", "Filtering and preprocessing")
    ax = f.add_axes([0.0, 0.0, 1.0, 0.95]); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    R, K = NUM["raw"], NUM["kept"]
    boxes = [(1, 15.5, f"Raw scripted rollouts\n{sum(R.values()):,}", f"train {R['train']:,} · validation {R['val_seen']}\ntest {R['test_seen']} · unseen val. door {R['unseen_val']}", OAT),
             (21, 15.5, f"Validity filter\n{sum(K.values()):,} kept, {sum(R.values()) - sum(K.values())} dropped", "keep if grasped and the grip stays\nwithin 4 cm of the handle (pull + hold)", OAT),
             (41, 15.5, "Resample\n50 steps × 7 channels", f"start to end of pull ({NUM['native_len'][0]}–{NUM['native_len'][1]} steps)\nposition 3 · rotation vector 3 · gripper 1", OAT),
             (61, 15.5, "Normalise", "per-channel mean and sd from the\ntraining rows only, reused for all splits", OAT),
             (81, 18.0, "Processed dataset", f"train {K['train']:,} · validation {K['val_seen']} · test {K['test_seen']}\nunseen validation door {K['unseen_val']}\nunseen test door: 0 now (sealed, 33 planned)", "#E8C9BC")]
    for x, w, head, body, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 17.2), w, 10.6, boxstyle="round,pad=0.25,rounding_size=0.8", fc=c, ec=INK, lw=0.8))
        ax.text(x + w / 2, 25.2, head, ha="center", va="center", fontsize=8, fontweight="bold", color=INK, linespacing=1.15)
        ax.text(x + w / 2, 20.2, body, ha="center", va="center", fontsize=6.7, color=INK, linespacing=1.25)
    for x, w, *_ in boxes[:-1]:
        ax.add_patch(FancyArrowPatch((x + w + 0.5, 22.5), (x + 20 - 0.5, 22.5), arrowstyle="-|>", mutation_scale=9, color=INK, lw=1.0))
    # (1) discarded example
    a = f.add_axes([0.045, 0.15, 0.165, 0.30])
    bad = "train-R046-k0072-s30072"; sb = series(bad); good = [r for r in usable if r["door"] == "Refrigerator046" and r["requested_openness"] > 0.97][0]; sg = series(good["rollout_id"])
    a.plot(np.arange(len(sg["openness"])) / 20, sg["openness"], color=OLIVE, label=f"kept: reaches {good['achieved_openness']:.2f}")
    a.plot(np.arange(len(sb["openness"])) / 20, sb["openness"], color=RUST, label=f"dropped: grip lost, {REC[bad]['achieved_openness']:.2f}")
    a.axvline(REC[bad]["lost_step"] / 20, color=RUST, lw=0.7, ls=":")
    a.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.0, borderaxespad=0.0); a.set_ylim(0, 1.75); a.set_yticks([0, 0.5, 1])
    a.set_xlabel("time (s)", labelpad=1); a.set_ylabel("door openness", labelpad=1); a.set_title("Filter example (door R046, target 1.0)", fontsize=7.8, pad=3)
    # (2) native length
    a = f.add_axes([0.275, 0.15, 0.13, 0.30])
    a.hist(L, bins=np.arange(165, 266, 10), color=OAT, edgecolor=INK, lw=0.5); a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlabel("original length (steps at 20 Hz)", labelpad=1); a.set_title("Before resampling", fontsize=7.8, pad=3)
    # (3) one processed row
    a = f.add_axes([0.455, 0.15, 0.15, 0.30])
    i = i0[np.argmax(y[i0])]
    for k, (c, lab) in enumerate(zip([CLAY, CLAY, CLAY, OLIVE, OLIVE, OLIVE, INK], ["position x, y, z", None, None, "rotation vector", None, None, "gripper command"])):
        v = X[i, :, k]; a.plot((v - v.mean()) / (v.std() + 1e-9) * 0.35 + (6 - k), color=c, lw=1.0, label=lab)
    a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("resampled step (50)", labelpad=1); a.set_title("One processed row: 50 × 7", fontsize=7.8, pad=3)
    a.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.0, labelspacing=0.1, borderaxespad=0.0); a.set_ylim(-0.6, 11.8)
    # (4) frame vs settled outcome
    a = f.add_axes([0.665, 0.15, 0.325, 0.30])
    s = series(rid[i]); ph = np.array(list(map(str, s["phase"]))); t = np.arange(len(ph)) / 20
    a.plot(t, s["openness"], color=INK, lw=1.3)
    for key, lab, c in PH:
        m = np.where(ph == key)[0]; a.axvspan(t[m[0]], t[m[-1]] + 0.05, color=c, alpha=0.28, lw=0)
        a.text((t[m[0]] + t[m[-1]]) / 2, 1.42, lab, ha="center", va="center", fontsize=5.4, rotation=90 if key in ("pre_grasp", "approach", "grasp") else 0, color=INK)
    e = np.where(ph == "pull")[0][-1]
    a.annotate("camera frame\n(end of pull)", (t[e], s["openness"][e]), (t[e] - 4.0, 0.55), fontsize=6.8, ha="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    a.annotate("openness label\n(after hold)", (t[-1], s["openness"][-1]), (t[-1] - 1.0, 0.3), fontsize=6.8, ha="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    a.set_ylim(0, 1.65); a.set_yticks([0, 0.5, 1]); a.set_xlabel("time (s)", labelpad=1); a.set_ylabel("door openness", labelpad=1)
    a.set_title(f"Frame and label are taken 2 s apart (mean gap {NUM['frame_minus_settled']['abs_mean']:.3f}, max {NUM['frame_minus_settled']['abs_max']:.2f} openness)", fontsize=7.8, pad=3)


PANELS = dict(A=(panel_A, (7.2, 2.35)), D=(panel_D, (6.3, 2.35)), B=(panel_B, (6.3, 3.5)), C=(panel_C, (7.2, 3.5)), E=(panel_E, (13.5, 2.9)))
os.makedirs(f"{OUT}/panels", exist_ok=True)
for k, (fn, size) in PANELS.items():
    fig = plt.figure(figsize=size); fn(Region(fig)); style.save(fig, f"{OUT}/panels/panel_{k}")

W, H, gap = 13.6, 9.0, 0.012
fig = plt.figure(figsize=(W, H))
hs = np.array([2.35, 3.5, 2.9]); hs = hs / hs.sum() * (1 - 2 * gap - 2 * 0.004)
y2 = 0.004; y1 = y2 + hs[2] + gap; y0 = y1 + hs[1] + gap
wa = (1 - 0.008 - gap) * 7.2 / 13.5; wd = (1 - 0.008 - gap) * 6.3 / 13.5
RECT = dict(A=(0.004, y0, wa, hs[0]), D=(0.004 + wa + gap, y0, wd, hs[0]), B=(0.004, y1, wd, hs[1]), C=(0.004 + wd + gap, y1, wa, hs[1]), E=(0.004, y2, 0.992, hs[2]))
for k, r in RECT.items():
    fig.patches.append(mpl.patches.Rectangle(r[:2], r[2], r[3], transform=fig.transFigure, fc="white", ec=OAT, lw=1.2, zorder=-5))
    PANELS[k][0](Region(fig, r))
arrow = dict(arrowstyle="-|>", mutation_scale=15, color=CLAY, lw=2.6, transform=fig.transFigure, zorder=30)
xa = 0.004 + wa; xb = 0.004 + wd
fig.patches.append(FancyArrowPatch((xa - 0.006, y0 + hs[0] * 0.5), (xa + gap + 0.006, y0 + hs[0] * 0.5), **arrow))      # A -> D
fig.patches.append(FancyArrowPatch((0.75, y0 + 0.008), (0.75, y0 - gap - 0.008), **arrow))                              # D -> outcomes
fig.patches.append(FancyArrowPatch((0.25, y0 + 0.008), (0.25, y0 - gap - 0.008), **arrow))                              # D -> trajectories
fig.patches.append(FancyArrowPatch((0.5, y1 + 0.008), (0.5, y1 - gap - 0.008), **arrow))                                # -> E
style.save(fig, f"{OUT}/dataset_pipeline")

# ---- compact main-text version: panels A and C only (print width 5.5 in) ----
fig = plt.figure(figsize=(7.6, 5.2))
ha = 0.435
for k, r in dict(A=(0.004, 1 - ha - 0.004, 0.992, ha), C=(0.004, 0.004, 0.992, 1 - ha - 0.02)).items():
    fig.patches.append(mpl.patches.Rectangle(r[:2], r[2], r[3], transform=fig.transFigure, fc="white", ec=OAT, lw=1.0, zorder=-5))
    PANELS[k][0](Region(fig, r))
style.save(fig, f"{OUT}/dataset_main")
