"""Training / validation curves of the main models (final_v1 runs only: one run per directory, clean logs).
Validation = held-out rollouts of the 14 training doors, deterministic (posterior mean)."""
import json, sys
import numpy as np
sys.path.insert(0, "analysis")
import style
plt = style.use()
D = "outputs/cs230/cs230_v1/final_v1"
runs = [("Exact ranking", "nopair_rank_s43", style.OLIVE), ("Visual ranking", "nopair_visual_s42", style.CLAY),
        ("No ranking", "nopair_norank_s43", style.OAT), ("Exact ranking + cross-reconstruction", "exact_s43", style.RUST)]
C = {n: [json.loads(l) for l in open(f"{D}/{r}/curves.jsonl")] for n, r, _ in runs}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for n, r, col in runs:
    c = C[n]; ep = [x["epoch"] for x in c]
    ax[0].plot(ep, [x["train/recon"] for x in c], color=col, ls="--"); ax[0].plot(ep, [x["val/recon"] for x in c], color=col, label=n)
    ax[1].plot(ep, [x["val/rank_acc"] for x in c], color=col, label=n)
    ax[2].plot(ep, [x["val/pair"] for x in c], color=col, label=n)
    b = min(c, key=lambda x: x["val/total"])
    print(f"{n}: selected epoch {b['epoch']} (lowest validation total), val recon there {b['val/recon']:.4f}; final epoch val recon {c[-1]['val/recon']:.4f}, "
          f"train recon {c[-1]['train/recon']:.4f}; val recon minimum {min(x['val/recon'] for x in c):.4f} at epoch {min(c, key=lambda x: x['val/recon'])['epoch']}; "
          f"val pair-order accuracy final {c[-1]['val/rank_acc']:.3f}")
ax[0].set_yscale("log"); ax[0].set_title("Reconstruction error (dashed: train, solid: validation)"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("mean squared error (standardised)")
ax[1].set_title("Validation pair-order accuracy of z0"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("share of pairs ordered correctly"); ax[1].set_ylim(0.4, 1.02)
ax[2].set_yscale("log"); ax[2].set_title("Validation cross-reconstruction error"); ax[2].set_xlabel("epoch"); ax[2].set_ylabel("mean squared error (standardised)")
ax[1].legend(fontsize=11, frameon=False, loc="lower right")
fig.tight_layout(); style.save(fig, "analysis/figs/R9_training_curves")
