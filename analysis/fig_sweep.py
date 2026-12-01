"""Data-efficiency figure and table from results_all.json (physical execution only; seen validation doors, 154 cases).
    python analysis/fig_sweep.py   -> figs/R5_data_efficiency.{png,pdf}, sweep_table.md
N95 = smallest training-set size whose success reaches 95% of the same method's full-data success (seed 42 curve)."""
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
    if r.get("val_seen") and r.get("unseen_val"):
        by.setdefault(r["lane"], []).append(r)


def get(lane):
    c = by.get(lane)
    if not c:
        return None
    assert len({x["val_seen"]["n_success"] for x in c}) == 1, (lane, [(x["run"], x["val_seen"]["n_success"]) for x in c])
    return c[0]


NS = [2, 3, 5, 10, 18, 30, 50, None]
TOT = {2: 28, 3: 42, 5: 70, 10: 140, 18: 252, 30: 420, 50: 700, None: 1393}
M = [("exact", "Ranking with simulator openness (reference)", "nopair_rank{n}_s{s}"),
     ("visual", "Ranking with visual labels (ours)", "nopair_visual{n}_s{s}"),
     ("none", "No ranking, visual lookup", "nopair_norank{n}_s{s}_vis"),
     ("direct", "Direct conditional prediction, visual labels", "direct_visual{n}_s{s}"),
     ("retrieval", "Retrieval, visual labels (no learning)", None)]
tab, lines = {}, []
for key, label, pat in M:
    for N in NS:
        vals = []
        if pat is None:
            c = [r for r in R if r["lane"] == "retrieval_visual" and r["run"] == ("retrieval_full" if N is None else f"retrieval_n{N}") and r.get("val_seen")]
            vals = [(None, c[0])] if c else []
        else:
            for s in (42, 43, 44):
                r = get(pat.format(n="" if N is None else f"_n{N}", s=s))
                if r:
                    vals.append((s, r))
        tab[key, N] = vals
plt = style.use()
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
for key, label, _ in M:
    xs, su, ma = [], [], []
    for N in NS:
        v = tab[key, N]
        if not v:
            continue
        s42 = [r for s, r in v if s in (42, None)][0]
        xs.append(TOT[N]); su.append(100 * s42["val_seen"]["n_success"] / 154); ma.append(s42["val_seen"]["mae"])
        for s, r in v:
            if s not in (42, None):
                ax[0].plot(TOT[N], 100 * r["val_seen"]["n_success"] / 154, "o", ms=6, mfc="none", color=style.METHOD_COLOR[key])
                ax[1].plot(TOT[N], r["val_seen"]["mae"], "o", ms=6, mfc="none", color=style.METHOD_COLOR[key])
    ls = "--" if key == "retrieval" else "-"
    ax[0].plot(xs, su, ls, marker="o", ms=7, color=style.METHOD_COLOR[key], label=label)
    ax[1].plot(xs, ma, ls, marker="o", ms=7, color=style.METHOD_COLOR[key])
    full = su[-1] if xs and xs[-1] == 1393 else None
    n95 = next((x for x, y in zip(xs, su) if full and y >= 0.95 * full), None)
    n80 = next((x for i, x in enumerate(xs) if all(y >= 80 for y in su[i:])), None)
    lines.append((label, xs, su, ma, n95, n80))
for a, yl in zip(ax, ("Physical success on seen doors (%)", "Openness error after execution (MAE)")):
    a.set_xscale("log"); a.set_xticks(list(TOT.values())); a.set_xticklabels([str(v) for v in TOT.values()], rotation=45)
    a.set_xlabel("Training demonstrations (14 doors, nested subsets)"); a.set_ylabel(yl)
ax[0].axhline(80, color=style.OAT, lw=1.2, ls=":"); ax[0].set_ylim(0, 102)
ax[0].legend(frameon=False, fontsize=11, loc="lower right")
style.save(fig, f"{H}/figs/R5_data_efficiency")
with open(f"{H}/sweep_table.md", "w") as fh:
    fh.write("| Method | " + " | ".join(str(TOT[N]) for N in NS) + " | N95 | stays ≥ 80% from |\n|---|" + "---|" * (len(NS) + 2) + "\n")
    for (key, label, _), (_, xs, su, ma, n95, n80) in zip(M, lines):
        cells = []
        for N in NS:
            v = tab[key, N]
            cells.append(" / ".join(str(r["val_seen"]["n_success"]) for s, r in v) if v else "–")
        fh.write(f"| {label} | " + " | ".join(cells) + f" | {n95 or '–'} | {n80 or 'never'} |\n")
print(open(f"{H}/sweep_table.md").read())
