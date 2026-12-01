"""Render representative evaluation-ladder replays (re-executed from the saved rows, checked against the
scored result). Never touches the unseen-test door.

    python scripts/robocasa/cs230/render_eval.py --run v5_synthetic_v1 [--workers 14]

Cases (fixed before looking at results):
  test_seen R079, replica 0, o* in {0.2, 0.5, 0.9}: oracle, recon, anchor, gen
  unseen_val R066 (one-anchor case study), replica 0, o* in {0.2, 0.5, 0.9}: oracle, recon, gen
Each case: snapshot at the end of the replayed trajectory and after the 40-step hold (agent view).
Output: <out_dir>/eval/<run>/render/*.jpg + render.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def job(args):
    cfg_path, run_dir, case, row = args
    from scipy.spatial.transform import Rotation as R

    import render_audit as RA
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    from quantification_mit.envs.robocasa.cs230 import v5_adapter as V
    cfg = C.load(cfg_path)
    assert case["door"] not in cfg["_split"]["unseen_test"]
    tg = V.row_to_world_targets(row, case["base_pos"], case["base_quat_xyzw"], R.from_quat(case["R_home_quat_xyzw"]),
                                case["n_steps"])

    def snapper(env, g):
        img, proj = RA.agent_render(env)
        d = g["d"]
        return dict(img=img, proj=proj, handle=d.geom_xpos[g["handle_geom"]].copy(),
                    openness=float(d.qpos[g["qadr"]] / cfg["openness"]["open_angle_rad"]))
    S, ev, g = OP.replay_targets(cfg, case["door"], tg, snapper=snapper)
    ach = float(S["openness"][-1])
    out = []
    tag = f"{case['lane']}_{case['ref_id']}"
    for key, i in (("end_of_trajectory", len(tg) - 1), ("final_held", len(S["phase"]) - 1)):
        sn = ev["snaps"].get(i)
        if sn is None:
            continue
        items = [("line", sn["proj"](S["act_pos"][: i + 1][::3]), RA.COL["path"], 3, False),
                 ("dot", sn["proj"](sn["handle"])[0], RA.COL["handle"], 6)]
        title = f"{C.short(case['door'])} · {case['lane']} · {key.replace('_', ' ')} · step {i}"
        sub = (f"requested {case['requested']:.2f} · scored achieved {case['achieved']:.3f} · openness now {sn['openness']:.3f}"
               + (f" · reference achieved {case['ref_achieved']:.3f}" if case.get("ref_achieved") is not None else ""))
        name = RA.save(RA.draw(sn["img"], items, title, sub), os.path.join(run_dir, "render"), f"{tag}_{key}")
        out.append(dict(stage=key, step=int(i), img=name, openness_now=sn["openness"]))
    stride = 2
    hinge, _ = OP.to_frames(g, S["act_pos"])
    return dict(lane=case["lane"], ref_id=case["ref_id"], door=case["door"], requested=case["requested"],
                achieved=case["achieved"], rerun_achieved=ach, rerun_abs_diff=abs(ach - case["achieved"]),
                failure=case["failure"], handle_kept=case["handle_kept"], n_steps=case["n_steps"], panels=out,
                traj_hinge=np.round(hinge[::stride, :2], 4).tolist(), openness_t=np.round(S["openness"][::stride], 4).tolist(),
                stride=stride, r=float(g["r"]), anchor_id=case.get("anchor_id"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    run_dir = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    os.makedirs(os.path.join(run_dir, "render"), exist_ok=True)
    jobs = []
    for split, door, lanes in (("test_seen", "Refrigerator079", ("oracle", "recon", "anchor", "gen")),
                               ("unseen_val", "Refrigerator066", ("oracle", "recon", "gen"))):
        res = [json.loads(x) for x in open(os.path.join(run_dir, f"{split}.jsonl"))]
        rows = np.load(os.path.join(run_dir, f"{split}_rows.npz"))
        for t in (0.2, 0.5, 0.9):
            k = 10 * cfg["eval_grid"].index(t)
            rid = C.rollout_id(split, door, k, C.seed_for(cfg, split, door, k))
            for lane in lanes:
                c = [r for r in res if r["lane"] == lane and r["ref_id"] == rid]
                if not c:
                    print("missing", lane, rid)
                    continue
                c = c[0]
                key = f"anchor|{c['anchor_id']}" if lane == "anchor" else f"{lane}|{rid}"
                jobs.append((a.config, run_dir, dict(c, split=split), rows[key]))
    print(f"{len(jobs)} replays to render")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        out = list(ex.map(job, jobs))
    for o in out:
        print(f"{o['lane']:7s} {o['ref_id']}: scored {o['achieved']:.4f} rerun {o['rerun_achieved']:.4f} |diff| {o['rerun_abs_diff']:.1e}")
    json.dump(C.jsonable(dict(cases=out, max_rerun_abs_diff=max(o["rerun_abs_diff"] for o in out))),
              open(os.path.join(run_dir, "render.json"), "w"))
    print("wrote", os.path.join(run_dir, "render.json"))


if __name__ == "__main__":
    main()
