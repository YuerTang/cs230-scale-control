"""Method figure for the CS230 report, in the style of the dataset figure.

    python analysis/figs/architecture.py -> architecture.{png,pdf}

A schematic of the method; the two thumbnails (camera frame, trajectory) are real training data.
"""
import io, sys
import numpy as np
from PIL import Image

sys.path.insert(0, "analysis")
import style
plt = style.use()
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

mpl.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "standard", "mathtext.fontset": "dejavusans"})
OUT = "analysis/figs"
CLAY, OLIVE, RUST, OAT, INK = style.CLAY, style.OLIVE, style.RUST, style.OAT, style.INK
F_MODEL, F_LABEL, F_LOSS, F_EXEC = "#E6DFCF", "#F3D8CC", "#FFFFFF", "#DDE3D3"      # model path, visual-label path, loss, execution

tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True)
fr = np.load("data/cs230/cs230_v1/frames/cs230_v1_train_frames.npz", allow_pickle=True)
door = np.array(list(map(str, tr["meta_door"]))); y = tr["openness"].astype(float)
i0 = np.where(door == "Refrigerator079")[0]; k = i0[np.argmin(np.abs(y[i0] - 0.75))]
frame = Image.open(io.BytesIO(fr["frames_jpeg"][k, -1])); row = tr["trajectories"][k].astype(float)

fig = plt.figure(figsize=(10.2, 4.575))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 136); ax.set_ylim(0, 61); ax.axis("off")


def box(x, y, w, h, head, body=None, fc=F_MODEL, ec=INK, lw=0.9, hs=9.2, bs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.9", fc=fc, ec=ec, lw=lw, zorder=3))
    if body:
        ax.text(x + w / 2, y + h * 0.66, head, ha="center", va="center", fontsize=hs, fontweight="bold", color=INK, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=bs, color=INK, zorder=4, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, head, ha="center", va="center", fontsize=hs, fontweight="bold", color=INK, zorder=4, linespacing=1.25)
    return (x, y, w, h)


def arrow(p, q, c=INK, lw=1.2, style_="-|>", cs=None, ls="-", z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style_, mutation_scale=11, color=c, lw=lw, connectionstyle=cs or "arc3", linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0))


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2); Lf = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b, f=0.5: (b[0] + b[2] * f, b[1] + b[3]); B = lambda b, f=0.5: (b[0] + b[2] * f, b[1])


def panel(y0, h, letter, text):
    ax.add_patch(Rectangle((0.6, y0), 134.8, h, fc="white", ec=OAT, lw=1.3, zorder=0))
    ax.text(2.0, y0 + h - 1.3, letter, fontsize=14, fontweight="bold", va="top", color=INK)
    ax.text(5.6, y0 + h - 1.6, text, fontsize=10.5, fontweight="bold", va="top", color=INK)


def thumb(b, kind):
    x, y_, w, h = b
    a = fig.add_axes([(x + 0.8) / 136, (y_ + 0.7) / 61, (h - 1.4) / 136 * (61 / 6.1) / (136 / 13.6), (h - 1.4) / 61], zorder=6)
    if kind == "img":
        a.imshow(frame); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_linewidth(0.5)
    else:
        for c in range(3):
            v = row[:, c]; a.plot((v - v.min()) / (np.ptp(v) + 1e-9) * 0.8 + c, color=CLAY, lw=1.0)
        a.axis("off")


W, H, X = 20.5, 8.2, [4.5, 30.5, 56.5, 82.5, 108.5]
# ------------------------------------------------------------------ A: training
panel(27.2, 33.2, "A", "Training: a VLM labels the scale; the trajectory model learns to order it")
y1, y2 = 45.0, 32.6
a1 = box(X[0], y1, W, H, "", fc=F_LABEL); thumb(a1, "img")
ax.text(X[0] + 8.6 + (W - 8.6) / 2, y1 + H / 2, "Final\nframe", ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK, zorder=4)
a2 = box(X[1], y1, W, H, "Frozen VLM", "openness score $s_i$", fc=F_LABEL)
a3 = box(X[2], y1, W, H, "Score calibration", "rank + request prior", fc=F_LABEL)
a4 = box(X[3], y1, W, H, "Visual label $y_i$", "weak, in [0, 1]", fc=F_LABEL)
a5 = box(X[4], y1 - 0.9, W + 3.5, H + 1.8, "Training loss", "rank $\\mu_{i,0}$ by $y_i$\n+ reconstruction + KL", fc=F_LOSS, ec=CLAY, lw=1.6)
for p, q in [(a1, a2), (a2, a3), (a3, a4)]:
    arrow(R(p), Lf(q), c=CLAY)
arrow(R(a4), Lf(a5), c=CLAY)
b1 = box(X[0], y2, W, H, "", fc=F_MODEL); thumb(b1, "traj")
ax.text(X[0] + 8.6 + (W - 8.6) / 2, y2 + H / 2, "Trajectory\n$x_i$, 50 × 7", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=4)
b2 = box(X[1], y2, W, H, "Conv1D encoder")
b3 = box(X[2], y2, W, H, "Latent $z_i$", "$z_0$ scale, $z_{1:31}$ rest")
b4 = box(X[3], y2, W, H, "Decoder")
b5 = box(X[4], y2, W + 3.5, H, "Reconstruction $\\hat{x}_i$", "50 × 7")
for p, q in [(b1, b2), (b2, b3), (b3, b4), (b4, b5)]:
    arrow(R(p), Lf(q))
arrow(T(b3, 0.5), (b3[0] + b3[2] * 0.5, y1 - 2.4), c=INK, style_="-", lw=1.2); arrow((b3[0] + b3[2] * 0.5, y1 - 2.4), (a5[0] + a5[2] * 0.3, y1 - 2.4), style_="-", lw=1.2)
arrow((a5[0] + a5[2] * 0.3, y1 - 2.4), B(a5, 0.3))
ax.text(b3[0] + b3[2] * 0.5 + 1.0, y1 - 1.5, "latent mean $\\mu_i$", fontsize=7.6, color=INK, ha="left", va="center")
arrow(T(b5, 0.62), B(a5, 0.62)); ax.text(b5[0] + b5[2] * 0.62 + 1.0, y2 + H + 1.5, "$\\hat{x}_i$", fontsize=8.5, color=INK, va="center")
yc = y2 - 1.6                                                       # pre-pull context
arrow(B(b1, 0.75), (b1[0] + b1[2] * 0.75, yc), style_="-"); arrow((b1[0] + b1[2] * 0.75, yc), (b4[0] + b4[2] * 0.5, yc), style_="-"); arrow((b4[0] + b4[2] * 0.5, yc), B(b4))
ax.text((b1[0] + b4[0] + b4[2]) / 2, yc + 0.8, "context $c(x_i)$: trajectory before the pull", fontsize=7.6, color=INK, ha="center", va="center")
ax.text(X[0], 28.5, "Images are never model inputs.", fontsize=8.2, style="italic", color=INK, va="center")
lk = box(X[3], 27.75, 2 * W + 9.0, 2.6, "After training: lookup $g$ from pairs ($y_i$, $\\mu_{i,0}$)", fc=F_LABEL, ec=CLAY, lw=1.2, hs=8.2)

# ------------------------------------------------------------------ B: inference
panel(0.6, 25.6, "B", "Inference: edit one demonstration (no VLM call, no image)")
y3, y4 = 12.6, 2.6
c1 = box(X[0], y3, W, H, "Anchor $x_a$", "one demo, 50 × 7")
c2 = box(X[1], y3, W, H, "Encoder")
c3 = box(X[2], y3, W, H, "Edit the latent", "$\\mu_{a,0} \\leftarrow g(o^*)$, rest kept", ec=CLAY, lw=1.6)
c4 = box(X[3], y3, W, H, "Decoder")
c5 = box(X[4], y3, W + 3.5, H, "Edited trajectory $\\hat{x}$", "50 × 7")
for p, q in [(c1, c2), (c2, c3), (c3, c4), (c4, c5)]:
    arrow(R(p), Lf(q))
yc = y3 - 2.0
arrow(B(c1, 0.75), (c1[0] + c1[2] * 0.75, yc), style_="-"); arrow((c1[0] + c1[2] * 0.75, yc), (c4[0] + c4[2] * 0.5, yc), style_="-"); arrow((c4[0] + c4[2] * 0.5, yc), B(c4))
ax.text((X[1] + X[1] + W) / 2 + 2, yc - 1.1, "anchor context $c(x_a)$", fontsize=7.6, color=INK, ha="center", va="center")
d1 = box(X[0], y4, W, 6.2, "Request $o^*$", "for example 0.70", fc=F_LABEL)
d2 = box(X[2], y4, W, 6.2, "Lookup $g(o^*)$", "built after training", fc=F_LABEL, ec=CLAY, lw=1.2)
arrow(R(d1), Lf(d2), c=CLAY); arrow(T(d2, 0.25), B(c3, 0.25), c=CLAY)
d5 = box(X[4], y4, W + 3.5, 6.2, "Tracker + simulator", "measure openness", fc=F_EXEC)
arrow(B(c5), T(d5))
# legend
for j, (c, e, lab) in enumerate([(F_MODEL, INK, "trajectory model"), (F_LABEL, INK, "visual-label path"), (F_EXEC, INK, "execution")]):
    ax.add_patch(FancyBboxPatch((76.0 + j * 19.5, 23.3), 2.6, 1.6, boxstyle="round,pad=0,rounding_size=0.4", fc=c, ec=e, lw=0.7, zorder=3))
    ax.text(79.6 + j * 19.5, 24.1, lab, fontsize=7.4, va="center", color=INK)
style.save(fig, f"{OUT}/architecture")
