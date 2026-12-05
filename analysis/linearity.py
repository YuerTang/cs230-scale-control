"""Is z0 a linear function of openness? Encoder side only (no decoding, no simulation). Diagnostic: measured openness.
For each final model: fit one global line z0 = a*o + b on the 1,393 training rows (o = measured openness), then on the
208 seen-validation rows report R^2 of that line and the openness error |(z0 - b)/a - o| (mean, and share within 0.10).
Also the same with a monotone piecewise curve (isotonic) instead of a line, to separate 'not linear' from 'noisy'."""
import json, sys
import numpy as np
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, "scripts/robocasa/cs230")
from eval_anchor_edit import AnchorModel
tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True); va = np.load("data/cs230/cs230_v1/cs230_v1_val_seen.npz", allow_pickle=True)
Xt, Xv, yt, yv = tr["trajectories"].astype(np.float64), va["trajectories"].astype(np.float64), tr["openness"].astype(float), va["openness"].astype(float)
out = {}
for stem in ("nopair_visual", "nopair_norank", "nopair_rank"):
    for seed in (42, 43, 44):
        n = f"{stem}_s{seed}"; M = AnchorModel(f"models/cs230/final_v1/{n}/{n}_last.pt", None)
        enc = lambda X: np.concatenate([M.encode(X[s:s + 256]) for s in range(0, len(X), 256)])[:, 0]
        zt, zv = enc(Xt), enc(Xv)
        a, b = np.polyfit(yt, zt, 1); lin = (zv - b) / a
        sg = np.sign(a); iso = IsotonicRegression(out_of_bounds="clip").fit(sg * zt, yt).predict(sg * zv)
        out[n] = dict(slope=float(a), r2_val=float(1 - ((zv - (a * yv + b)) ** 2).sum() / ((zv - zv.mean()) ** 2).sum()),
                      line_mae=float(np.abs(lin - yv).mean()), line_within_010=float((np.abs(lin - yv) <= 0.1).mean()),
                      curve_mae=float(np.abs(iso - yv).mean()), curve_within_010=float((np.abs(iso - yv) <= 0.1).mean()))
        print(n, {k: round(v, 3) for k, v in out[n].items()}, flush=True)
json.dump(out, open("analysis/linearity_EVAL_ONLY.json", "w"), indent=1)
