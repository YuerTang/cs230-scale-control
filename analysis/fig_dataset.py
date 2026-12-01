"""Dataset figure from the recorded training rows (no illustration, no simulation). Positions: robot base frame, metres."""
import sys
import numpy as np
sys.path.insert(0, "analysis"); sys.path.insert(0, "scripts/robocasa/cs230")
import style
from train_anchor_edit import pre_pull_mask
plt = style.use()
from matplotlib import cm, colors

tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True)
X, y, L = tr["trajectories"].astype(float), tr["openness"].astype(float), tr["meta_prefix_len"]
door = np.array(list(map(str, tr["meta_door"])))
pre = pre_pull_mask(L, 110, 50, "strict"); g = pre.sum(1) - 1
doors = sorted(set(door)); d0 = doors[0]
cmap = colors.LinearSegmentedColormap.from_list("open", [style.OAT, style.CLAY, style.RUST])
fig = plt.figure(figsize=(17, 9.5))
# (a) one door, top view, coloured by openness
ax = fig.add_subplot(2, 3, 1)
idx = np.where(door == d0)[0]
for i in idx[np.argsort(-y[idx])]:
    ax.plot(X[i, :, 0], X[i, :, 1], color=cmap(y[i]), lw=1.2, alpha=0.8)
ax.set_title(f"(a) One door ({len(idx)} demonstrations), top view"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=cmap), ax=ax, label="achieved openness", fraction=0.046)
# (b) same door, 3-D
ax = fig.add_subplot(2, 3, 2, projection="3d")
for i in idx[np.argsort(-y[idx])][::3]:
    ax.plot(X[i, :, 0], X[i, :, 1], X[i, :, 2], color=cmap(y[i]), lw=1.2, alpha=0.85)
ax.set_title("(b) Same door, 3-D end-effector path"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.tick_params(labelsize=9)
# (c) same openness, different demonstrations
ax = fig.add_subplot(2, 3, 3)
sel = idx[np.abs(y[idx] - 0.5) <= 0.06]
for k, i in enumerate(sel):
    ax.plot(np.linspace(0, L[i] / 20, 50), X[i, :, 1], color=style.INK, alpha=0.55, lw=1.4)
ax.set_title(f"(c) Same openness 0.50 ± 0.06 ({len(sel)} demos)"); ax.set_xlabel("time (s)"); ax.set_ylabel("y (m)")
# (d) openness distribution
ax = fig.add_subplot(2, 3, 4)
ax.hist(y, bins=20, color=style.OAT, edgecolor=style.INK, lw=0.8)
ax.set_title(f"(d) Achieved openness, {len(y)} training demos"); ax.set_xlabel("achieved openness"); ax.set_ylabel("demonstrations")
# (e) duration vs openness (speed profile variation)
ax = fig.add_subplot(2, 3, 5)
ax.scatter(y, L / 20, s=8, color=style.CLAY, alpha=0.45, linewidths=0)
ax.set_title("(e) Duration varies at every openness"); ax.set_xlabel("achieved openness"); ax.set_ylabel("duration (s)")
# (f) grasp position per door
ax = fig.add_subplot(2, 3, 6)
G = X[np.arange(len(X)), g, :3]
for k, d in enumerate(doors):
    m = door == d
    ax.scatter(G[m, 1], G[m, 2], s=8, alpha=0.5, linewidths=0, color=plt.cm.tab20(k))
ax.set_title("(f) Grasp position, 14 training doors"); ax.locator_params(axis="x", nbins=5); ax.set_xlabel("y (m)"); ax.set_ylabel("z (m)")
fig.tight_layout()
style.save(fig, "analysis/figs/R1_dataset")
within = np.mean([np.linalg.norm(G[door == d] - G[door == d].mean(0), axis=1).mean() for d in doors]) * 100
between = np.linalg.norm(np.stack([G[door == d].mean(0) for d in doors]) - G.mean(0), axis=1).mean() * 100
print(f"door {d0}; grasp spread within door {within:.1f} cm, between doors {between:.1f} cm; duration {L.min()/20:.1f}-{L.max()/20:.1f} s")
