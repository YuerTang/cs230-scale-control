"""Qualitative execution frames: re-execute stored decoded trajectories of an evaluation run through the same tracker
and save the settled agent-view frame (one camera). Achieved openness is re-measured and compared with the stored
evaluation result (must agree), so each frame shows exactly the evaluated execution.

    python analysis/qualitative_frames.py OUT.png SPLIT DOOR "0.1,0.5,0.9" "Row label=RUN:LANE" [...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src"); sys.path.insert(0, "scripts/robocasa/cs230"); sys.path.insert(0, "analysis")
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
CAM, W, H = "robot0_agentview_center", 448, 336


def run(job):
    from scipy.spatial.transform import Rotation as R
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    from quantification_mit.envs.robocasa.cs230 import v5_adapter as V
    cfg = C.load(C.DEFAULT_CONFIG)
    tg = V.row_to_world_targets(job["row"], job["base_pos"], job["base_quat_xyzw"], R.from_quat(job["R_home_quat_xyzw"]), job["n_steps"])
    snap = lambda env, g: env.sim.render(camera_name=CAM, height=H, width=W)[::-1].copy()  # noqa: E731
    S, ev, g = OP.replay_targets(cfg, job["door"], tg, snapper=snap)
    return ev["snaps"][max(ev["snaps"])], float(S["openness"][-1])


def main():
    out, split, door, targets = sys.argv[1], sys.argv[2], sys.argv[3], [float(t) for t in sys.argv[4].split(",")]
    rows = [a.split("=", 1) for a in sys.argv[5:]]
    z = np.load(f"data/cs230/cs230_v1/cs230_v1_{split}.npz", allow_pickle=True)
    jobs, info = [], []
    for label, spec in rows:
        runname, lane = spec.split(":", 1)
        d = f"outputs/cs230/cs230_v1/eval/{runname}"
        an = json.load(open(f"{d}/anchors_{split}.json"))["anchors"][door]
        stored = {(r["lane"], r["ref_id"]): r for r in map(json.loads, open(f"{d}/anchor_edit_{split}.jsonl"))}
        npz = np.load(f"{d}/anchor_edit_{split}_rows.npz")
        i = an["row"]
        for t in targets:
            rid = f"{an['rollout_id']}|o{t:.1f}"
            jobs.append(dict(row=npz[f"{lane}|{rid}"].astype(np.float64), door=door, base_pos=z["base_pos"][i], base_quat_xyzw=z["base_quat_xyzw"][i],
                             R_home_quat_xyzw=z["R_home_quat_xyzw"][i], n_steps=an["native_len"]))
            info.append((label, t, stored[(lane, rid)]))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(6, len(jobs))) as ex:
        res = list(ex.map(run, jobs))
    import style
    plt = style.use()
    fig, ax = plt.subplots(len(rows), len(targets), figsize=(4.2 * len(targets), 3.6 * len(rows)), squeeze=False)
    for k, ((img, o), (label, t, st)) in enumerate(zip(res, info)):
        a = ax[k // len(targets), k % len(targets)]
        a.imshow(img); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_edgecolor(style.OLIVE if st["success"] else style.RUST); s.set_linewidth(4); s.set_visible(True)
        dev = abs(o - st["achieved"]) if st["achieved"] is not None else float("nan")
        a.set_title(f"requested {t:.1f} → achieved {o:.2f}" + ("" if st["success"] else f"  ({st['failure']})"), fontsize=13)
        if k % len(targets) == 0:
            a.set_ylabel(label, fontsize=13)
        print(label, t, "re-executed", round(o, 4), "stored", st["achieved"], "success", st["success"], "| diff", round(dev, 5))
    fig.tight_layout()
    style.save(fig, out[:-4])


if __name__ == "__main__":
    main()
