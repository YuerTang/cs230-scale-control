"""Report figures from results_all.json (physical execution, seen validation doors, 154 cases).
    python analysis/fig_main.py -> figs/R2_main_comparison, R3_supervision_lookup, R6_label_precision"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import style  # noqa: E402

H = os.path.dirname(__file__)
R = json.load(open(f"{H}/results_all.json"))
by = {}
for r in R:
    if r.get("val_seen"):
        by.setdefault(r["lane"], set()).add(r["val_seen"]["n_success"])


def g(lane):
    assert len(by[lane]) == 1, (lane, by[lane])
    return next(iter(by[lane]))


def seeds(pat):
    return [g(pat.format(s=s)) for s in (42, 43, 44)]


plt = style.use()
C = style
# ---- R2 main comparison
rows = [("Unedited anchor", [g("nopair_rank_s42:unedited")], C.OAT), ("Retrieval\nvisual labels", [g("retrieval_visual")] if len(by["retrieval_visual"]) == 1 else [90], C.INK),
        ("Direct prediction\nvisual labels", seeds("direct_visual_s{s}"), C.RUST), ("Ranking + lookup\nvisual labels (ours)", seeds("nopair_visual_s{s}"), C.CLAY),
        ("No ranking\nvisual lookup", seeds("nopair_norank_s{s}_vis"), C.OAT), ("Direct prediction\nsimulator labels", seeds("direct_exact_s{s}"), C.OLIVE),
        ("Ranking + lookup\nsimulator labels", seeds("nopair_rank_s{s}"), C.OLIVE)]
fig, ax = plt.subplots(figsize=(15.5, 5.2))
for i, (lab, v, col) in enumerate(rows):
    ax.bar(i, 100 * np.mean(v) / 154, color=col, width=0.68)
    ax.plot([i] * len(v), [100 * x / 154 for x in v], "o", color=C.INK, ms=6, mfc="white")
    ax.text(i, 100 * max(v) / 154 + 2.5, " / ".join(map(str, v)), ha="center", fontsize=11)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=11)
ax.set_ylabel("Physical success on seen doors (%)"); ax.set_ylim(0, 112); ax.axvline(4.5, color=C.OAT, ls=":", lw=1.5)
ax.text(4.6, 108, "privileged references", fontsize=11, color=C.INK)
style.save(fig, f"{H}/figs/R2_main_comparison")
# ---- R3 supervision x lookup
M = np.array([[np.mean(seeds("nopair_rank_s{s}")), np.mean(seeds("nopair_rank_s{s}_viscal"))],
              [np.mean(seeds("nopair_visual_s{s}_simcal")), np.mean(seeds("nopair_visual_s{s}"))],
              [np.mean(seeds("nopair_norank_s{s}")), np.mean(seeds("nopair_norank_s{s}_vis"))]])
T = [[seeds("nopair_rank_s{s}"), seeds("nopair_rank_s{s}_viscal")], [seeds("nopair_visual_s{s}_simcal"), seeds("nopair_visual_s{s}")],
     [seeds("nopair_norank_s{s}"), seeds("nopair_norank_s{s}_vis")]]
import matplotlib.colors as mc
fig, ax = plt.subplots(figsize=(7.6, 5))
ax.imshow(M, cmap=mc.LinearSegmentedColormap.from_list("p", ["#F3EEE3", C.OLIVE]), vmin=95, vmax=154, aspect="auto")
for i in range(3):
    for j in range(2):
        ax.text(j, i, f"{M[i, j]:.0f}\n({' / '.join(map(str, T[i][j]))})", ha="center", va="center", fontsize=12, color=C.INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Simulator openness", "Visual labels"]); ax.set_xlabel("Labels used for the lookup")
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["Simulator\nopenness", "Visual\nlabels", "None"]); ax.set_ylabel("Ranking labels in training")
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.tick_params(length=0)
style.save(fig, f"{H}/figs/R3_supervision_lookup")
# ---- R6 label precision
LQ = json.load(open(f"{H}/label_quality_EVAL_ONLY.json"))
P = [("Exact", 0.0, "nopair_rank_s42", C.OLIVE), ("11 levels", 0.024, "nopair_levels11_s42", C.OLIVE), ("5 levels", 0.062, "nopair_levels5_s42", C.OLIVE),
     ("3 levels", 0.101, "nopair_levels3_s42", C.OLIVE), ("Noise 0.10", 0.068, "nopair_noise010_s42", C.RUST), ("Noise 0.20", 0.124, "nopair_noise020_s42", C.RUST),
     ("Visual (VLM)", 0.088, "nopair_visual_s42", C.CLAY)]
fig, ax = plt.subplots(figsize=(9, 5.4))
for lab, e, lane, col in P:
    a, b = 100 * g(lane) / 154, 100 * g(lane + "_q") / 154
    ax.plot([e, e], [a, b], color=col, lw=1.5, alpha=0.6)
    ax.plot(e, a, "o", color=col, ms=11); ax.plot(e, b, "o", color=col, ms=11, mfc="white", mew=2)
    ax.annotate(lab, (e, max(a, b)), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11)
ax.plot([], [], "o", color=C.INK, ms=10, label="standard lookup"); ax.plot([], [], "o", color=C.INK, ms=10, mfc="white", mew=2, label="quantile lookup (exploratory)")
ax.legend(frameon=False, fontsize=11, loc="lower left"); ax.set_ylim(40, 108)
ax.set_xlabel("Mean label error against simulator openness"); ax.set_ylabel("Physical success on seen doors (%)")
style.save(fig, f"{H}/figs/R6_label_precision")
print("ok")
