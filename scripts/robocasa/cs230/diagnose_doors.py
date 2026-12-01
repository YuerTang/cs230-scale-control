"""Per-door openness ceilings: mechanical obstruction sweep + observed scripted maximum.

    python scripts/robocasa/cs230/diagnose_doors.py [--dry-run]

For every door that has rollouts (never the unseen-test door): rebuild the pinned scene, step the right
hinge from 0.50 to 1.00 openness (kinematically, no robot motion) and record the first openness at
which a door geom penetrates a non-robot geom (e.g. the fridge housing). Combined with the maximum
achieved openness over rollouts that kept the handle. Output: <out_dir>/door_ceilings.json.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default="train,val_seen,test_seen,unseen_val")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = C.load(a.config)
    raw, od = cfg["paths"]["raw_dir"], cfg["paths"]["out_dir"]
    recs = [json.load(open(p)) for s in a.splits.split(",") for p in glob.glob(os.path.join(raw, s, "*.json"))]
    test_doors = set(cfg["_split"]["unseen_test"])
    doors = sorted(set(r["door"] for r in recs) - test_doors)
    print(f"{len(doors)} doors to sweep (env builds, no robot motion): {[C.short(d) for d in doors]}")
    if a.dry_run:
        return
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    by = defaultdict(list)
    for r in recs:
        by[r["door"]].append(r)
    out = {}
    for d in doors:
        env = OP.make_env(cfg, d)
        try:
            g = OP.reset_pinned(cfg, env)
            m, dd = g["m"], g["d"]
            bodies = OP._subtree(m, int(m.jnt_bodyid[g["jid"]]))
            first, what = None, []
            for o in np.round(np.arange(0.50, 1.0001, 0.005), 3):
                dd.qpos[g["qadr"]] = o * cfg["openness"]["open_angle_rad"]
                env.sim.forward()
                hits = set()
                for ci in range(dd.ncon):
                    c = dd.contact[ci]
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if (b1 in bodies) != (b2 in bodies) and c.dist < 0:
                        other = c.geom2 if b1 in bodies else c.geom1
                        n = m.geom_id2name(other) or m.body_id2name(int(m.geom_bodyid[other])) or str(other)
                        if not n.startswith(("gripper0", "robot0", "mobilebase0")):
                            hits.add(n)
                if hits:
                    first, what = float(o), sorted(hits)
                    break
        finally:
            env.close()
        kept = [r for r in by[d] if r["handle_kept"]]
        hi = [r for r in by[d] if r["requested_openness"] >= 0.9]
        out[d] = dict(split=C.door_split(cfg, d), obstruction_openness=first, obstruction_geoms=what,
                      max_achieved_kept=max((r["achieved_openness"] for r in kept), default=None),
                      n_requested_ge_0p9=len(hi),
                      n_requested_ge_0p9_success=sum(r["success"] for r in hi),
                      failures_requested_ge_0p9=dict(sorted(
                          {k: sum(1 for r in hi if (r["failure"] or "none") == k) for k in set((r["failure"] or "none") for r in hi)}.items())))
        print(C.short(d), out[d]["obstruction_openness"], out[d]["obstruction_geoms"][:2], "max kept", round(out[d]["max_achieved_kept"] or 0, 3))
    os.makedirs(od, exist_ok=True)
    json.dump(C.jsonable(out), open(os.path.join(od, "door_ceilings.json"), "w"), indent=1)
    print("wrote", os.path.join(od, "door_ceilings.json"))


if __name__ == "__main__":
    main()
