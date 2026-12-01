"""Visual audit renderings for the dataset report (no new data; never builds the unseen-test door).

    python scripts/robocasa/cs230/render_audit.py [--workers 14] [--dry-run]

1. Door gallery: every door with rollouts in train / unseen_val (14 train + R066), door closed, robot
   hidden, front free camera. Overlays projected with the renderer's own camera pose: hinge axis,
   handle_main position, hinge->handle radius, quarter-circle handle arc.
2. Representative rollouts: test_seen rollouts of R084, R079, R086 at o* = 0.0 / 0.5 / 1.0 (replica 0).
   Each is RE-RUN from its stored seed with read-only snapshots (initial, end of grasp, end of pull, final
   held state); the re-run must reproduce the stored achieved openness (determinism check).
3. Difficult doors: one high-target rollout each for R068 (handle lost at the housing collision),
   R077 and R061 (arm reach). Agent view + top-down view at the end of the pull and final step, annotated
   with housing contacts, the commanded-vs-actual gripper gap and the gripper-to-handle distance.
Output: <out_dir>/audit/*.jpg + audit.json (metadata, overlays, trajectory/openness series for the page).
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402

W, H = 560, 420
AGENT = "robot0_agentview_center"
COL = dict(hinge=(255, 214, 0), handle=(235, 104, 52), radius=(0, 200, 255), arc=(0, 200, 255),
           path=(27, 175, 122), target=(235, 104, 52), contact=(208, 59, 59), lost=(208, 59, 59), text=(255, 255, 255))


# ---------------------------------------------------------------- cameras
def free_render(env, look, dist, az, el, hide_robot):
    """Render a MuJoCo free camera; return (image, project(P)->(N,2) pixel xy)."""
    import mujoco
    m, d = env.sim.model._model, env.sim.data._data
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 0
    robot_g = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "")
               .startswith(("robot0_", "mobilebase0_", "gripper0_"))] if hide_robot else []
    rgba0 = m.geom_rgba[robot_g].copy()
    if robot_g:
        m.geom_rgba[robot_g, 3] = 0.0
    rend = mujoco.Renderer(m, H, W)
    try:
        rend.update_scene(d, camera=cam, scene_option=opt)
        img = rend.render().copy()
        # mono rendering uses the AVERAGE of the two stereo eye cameras (camera[0]/[1] are offset by +-ipd/2;
        # using camera[0] alone shifted overlays ~12 px sideways at 1.75 m)
        c0, c1 = rend.scene.camera[0], rend.scene.camera[1]
        pos = (np.array(c0.pos) + np.array(c1.pos)) / 2
        fwd = (np.array(c0.forward) + np.array(c1.forward)) / 2
        up = (np.array(c0.up) + np.array(c1.up)) / 2
        fwd, up = fwd / np.linalg.norm(fwd), up / np.linalg.norm(up)
    finally:
        rend.close()
        if robot_g:
            m.geom_rgba[robot_g] = rgba0
    right = np.cross(fwd, up)
    f = (H / 2) / np.tan(np.deg2rad(m.vis.global_.fovy) / 2)

    def project(P):
        V = np.atleast_2d(P) - pos
        z = V @ fwd
        return np.stack([W / 2 + f * (V @ right) / z, H / 2 - f * (V @ up) / z], 1)
    return img, project


def agent_render(env):
    from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
    img = env.sim.render(camera_name=AGENT, height=H, width=W)[::-1].copy()
    M = get_camera_transform_matrix(env.sim, AGENT, H, W)

    def project(P):
        rc = project_points_from_world_to_camera(np.atleast_2d(P), M, H, W)
        return np.stack([rc[:, 1], rc[:, 0]], 1).astype(float)
    return img, project


def front_view(g):
    """Free camera in front of the fridge, on the robot side, aimed between hinge and handle."""
    look = np.array([(g["anchor"][0] + g["handle_pos"][0]) / 2, (g["anchor"][1] + g["handle_pos"][1]) / 2, 1.05])
    dirn = g["base_pos"][:2] - look[:2]
    az = float(np.degrees(np.arctan2(dirn[1], dirn[0]))) + 180.0
    return look, az


# ---------------------------------------------------------------- drawing
def draw(img, items, title=None, sub=None):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    for it in items:
        k = it[0]
        if k == "line":
            _, pts, col, w, dash = it
            pts = [tuple(map(float, p)) for p in pts]
            for i in range(len(pts) - 1):
                if dash and (i // 2) % 2:
                    continue
                dr.line([pts[i], pts[i + 1]], fill=col + (255,), width=w)
        elif k == "dot":
            _, p, col, r = it
            x, y = map(float, p)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,), outline=(255, 255, 255, 255), width=2)
        elif k == "x":
            _, p, col, r = it
            x, y = map(float, p)
            dr.line([(x - r, y - r), (x + r, y + r)], fill=col + (255,), width=4)
            dr.line([(x - r, y + r), (x + r, y - r)], fill=col + (255,), width=4)
        elif k == "label":
            _, p, txt, col = it
            x, y = map(float, p)
            tw = 7 * len(txt) + 8
            dr.rectangle([x, y - 9, x + tw, y + 9], fill=(20, 20, 20, 190))
            dr.text((x + 4, y - 6), txt, fill=col + (255,))
    if title:
        import textwrap
        lines = textwrap.wrap(sub, 88) if sub else []
        dr.rectangle([0, 0, W, 24 + 16 * len(lines)], fill=(18, 21, 21, 205))
        dr.text((8, 6), title, fill=(255, 255, 255, 255))
        for k, ln in enumerate(lines):
            dr.text((8, 23 + 16 * k), ln, fill=(230, 230, 230, 255))
    return im


def save(im, out_dir, name):
    p = os.path.join(out_dir, name + ".jpg")
    im.save(p, quality=78, optimize=True)
    return os.path.basename(p)


# ---------------------------------------------------------------- jobs
def door_job(args):
    cfg_path, door, out_dir = args
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    cfg = C.load(cfg_path)
    assert door not in cfg["_split"]["unseen_test"], "refusing to build the unseen-test door"
    env = OP.make_env(cfg, door, render=True)
    try:
        g = OP.reset_pinned(cfg, env)
        look, az = front_view(g)
        img, proj = free_render(env, look, 1.75, az, -12.0, hide_robot=True)
        hz = g["handle_pos"][2]
        axis_pts = proj(np.array([[g["anchor"][0], g["anchor"][1], hz - 0.45], [g["anchor"][0], g["anchor"][1], hz + 0.45]]))
        o = g["origin"]
        arc = proj(np.array([o + R_z(a) @ (g["handle_pos"] - o) for a in np.linspace(0, np.pi / 2, 30)]))
        hp, op_ = proj(g["handle_pos"])[0], proj(o)[0]
        split = C.door_split(cfg, door)
        im = draw(img, [("line", axis_pts, (20, 20, 20), 8, False), ("line", axis_pts, COL["hinge"], 4, False),
                        ("line", arc, COL["arc"], 3, True),
                        ("line", [op_, hp], (20, 20, 20), 7, False), ("line", [op_, hp], COL["radius"], 4, False),
                        ("dot", op_, COL["hinge"], 6), ("dot", hp, COL["handle"], 8),
                        ("label", (hp[0] - 150, hp[1] - 40), f"handle_main z={hz:.2f} m", COL["text"]),
                        ("label", ((op_[0] + hp[0]) / 2 - 40, (op_[1] + hp[1]) / 2 + 28), f"r = {g['r']:.3f} m", COL["text"]),
                        ("label", (axis_pts[1][0] + 10, axis_pts[1][1] + 10), "hinge axis", COL["text"]),
                        ("label", (arc[-1][0] + 8, arc[-1][1] + 10), "handle arc (0 -> 90 deg)", COL["text"])],
                 title=f"{C.short(door)} · {split}")
        name = save(im, out_dir, f"door_{C.short(door)}")
        return dict(kind="door", door=door, split=split, img=name, r=g["r"], handle_z=float(hz),
                    projection_check_px=None)
    finally:
        env.close()


def R_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rollout_job(args):
    cfg_path, split, rid, out_dir, kind = args
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    from quantification_mit.envs.robocasa.cs230 import records as REC
    cfg = C.load(cfg_path)
    stored = REC.load_rec(cfg["paths"]["raw_dir"], split, rid)
    assert stored["door"] not in cfg["_split"]["unseen_test"]
    S0 = REC.load_series(cfg["paths"]["raw_dir"], split, rid)

    ceil = json.load(open(os.path.join(cfg["paths"]["out_dir"], "door_ceilings.json"))).get(stored["door"], {})
    calls = {"n": 0}

    def snapper(env, g):
        m, d = g["m"], g["d"]
        calls["n"] += 1
        a_img, a_proj = agent_render(env)
        snap = dict(agent=a_img, agent_proj=a_proj, handle=d.geom_xpos[g["handle_geom"]].copy(),
                    site=d.site_xpos[g["sid"]].copy(), openness=float(d.qpos[g["qadr"]] / cfg["openness"]["open_angle_rad"]))
        if kind == "difficult":
            bodies = OP._subtree(m, int(m.jnt_bodyid[g["jid"]]))
            cons = []
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if (b1 in bodies) != (b2 in bodies) and c.dist < 0.002:
                    other = c.geom2 if b1 in bodies else c.geom1
                    n = m.geom_id2name(other) or ""
                    if n.startswith("fridge_housing"):
                        cons.append((c.pos.copy(), n))
            snap["housing_contacts"] = cons
            # FINAL snapshot only (no physics step follows): set the door to its measured obstruction openness,
            # read the door-housing contact points, restore qpos. Marks WHERE the housing stops the door.
            snap["obstruction"] = None
            if calls["n"] == 4 and ceil.get("obstruction_openness") is not None:
                q0 = d.qpos.copy()
                d.qpos[g["qadr"]] = ceil["obstruction_openness"] * cfg["openness"]["open_angle_rad"]
                env.sim.forward()
                pts = []
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if (b1 in bodies) != (b2 in bodies) and c.dist < 0:
                        other = c.geom2 if b1 in bodies else c.geom1
                        if (m.geom_id2name(other) or "").startswith("fridge_housing"):
                            pts.append(c.pos.copy())
                d.qpos[:] = q0
                env.sim.forward()
                snap["obstruction"] = dict(openness=ceil["obstruction_openness"], points=pts,
                                           geom=(ceil.get("obstruction_geoms") or [None])[0])
            look = np.array([g["anchor"][0], g["anchor"][1] - 0.15, 1.0])
            _, az = front_view(g)
            t_img, t_proj = free_render(env, look, 1.9, az, -88.0, hide_robot=False)
            snap.update(top=t_img, top_proj=t_proj)
        return snap

    rec, S = OP.run_scripted(cfg, stored["door"], stored["requested_openness"], stored["seed"], snapper=snapper)
    snaps = rec.pop("_snaps")
    det = abs(rec["achieved_openness"] - stored["achieved_openness"])
    # full-series determinism: every recorded step of the re-run vs the stored rollout
    series_diff = max(float(np.abs(np.asarray(S[k]) - np.asarray(S0[k])).max())
                      for k in ("act_pos", "openness", "handle_dist", "cmd_pos", "hinge_angle"))
    assert len(S["phase"]) == len(S0["phase"]), "re-run length differs from the stored rollout"
    ph = np.array(S["phase"])
    idx = {"initial": -1, "grasp": int(np.where(ph == "grasp")[0][-1]), "pull_end": int(np.where(ph == "pull")[0][-1]),
           "final": len(ph) - 1}
    req, ach = stored["requested_openness"], stored["achieved_openness"]
    panels = []
    want = ("initial", "grasp", "final") if kind == "rep" else ("pull_end", "final")
    for key in want:
        i = idx[key]
        if i not in snaps:
            continue
        sn = snaps[i]
        o_here = sn["openness"]
        lab = {"initial": "initial (pinned home)", "grasp": "grasp closed", "pull_end": "end of pull",
               "final": f"final held (+{cfg['settle_steps']} steps)"}[key]
        items = []
        if key in ("pull_end", "final"):
            path = sn["agent_proj"](S["act_pos"][: i + 1][::3])
            items.append(("line", path, COL["path"], 3, False))
        hp = sn["agent_proj"](sn["handle"])[0]
        sp = sn["agent_proj"](sn["site"])[0]
        items.append(("dot", hp, COL["handle"], 6))
        notes = []
        if kind == "difficult" and key in ("pull_end", "final") and i >= 0:
            cmd = S["cmd_pos"][i]
            cp = sn["agent_proj"](cmd)[0]
            gap = float(np.linalg.norm(cmd - S["act_pos"][i]))
            items += [("line", [sp, cp], COL["target"], 3, True), ("dot", cp, COL["target"], 5)]
            notes.append(f"command-gripper gap {100 * gap:.1f} cm")
            hd = float(S["handle_dist"][i])
            if hd > cfg["contact_lost_dist_m"]:
                items.append(("line", [sp, hp], COL["lost"], 3, True))
                notes.append(f"gripper {100 * hd:.1f} cm from handle bar: LOST")
            ob = sn.get("obstruction")
            if ob and ob["points"]:
                for cpos in ob["points"][:6]:
                    items.append(("x", sn["agent_proj"](cpos)[0], COL["contact"], 8))
                notes.append(f"X = door meets housing at openness {ob['openness']:.3f}")
        title = f"{C.short(rec['door'])} · {lab} · step {max(i, 0)}"
        sub = f"requested {req:.2f} · achieved {ach:.3f} · openness now {o_here:.3f}" + (" · " + " · ".join(notes) if notes else "")
        name = save(draw(sn["agent"], items, title, sub), out_dir, f"{kind}_{rid}_{key}")
        panel = dict(stage=key, step=int(max(i, 0)), img=name, openness_now=o_here, notes=notes,
                     command_gap_cm=(float(100 * np.linalg.norm(S["cmd_pos"][i] - S["act_pos"][i])) if i >= 0 else None),
                     gripper_to_handle_cm=(float(100 * S["handle_dist"][i]) if i >= 0 else None),
                     obstruction=(dict(openness=sn["obstruction"]["openness"], geom=sn["obstruction"]["geom"],
                                       n_points=len(sn["obstruction"]["points"])) if sn.get("obstruction") else None))
        if kind == "difficult" and "top" in sn:
            tp = sn["top_proj"]
            titems = [("line", tp(S["act_pos"][: i + 1][::3]), COL["path"], 3, False),
                      ("dot", tp(sn["handle"])[0], COL["handle"], 6), ("dot", tp(sn["site"])[0], (255, 255, 255), 4)]
            if i >= 0:
                titems.append(("dot", tp(S["cmd_pos"][i])[0], COL["target"], 5))
            ob = sn.get("obstruction")
            for cpos in (ob["points"] if ob else [])[:6]:
                titems.append(("x", tp(cpos)[0], COL["contact"], 9))
            panel["top_img"] = save(draw(sn["top"], titems, f"{C.short(rec['door'])} · top-down · {lab}", sub),
                                    out_dir, f"{kind}_{rid}_{key}_top")
        panels.append(panel)
    stride = 2
    ph_b = {p: [int(np.where(ph == p)[0][0]), int(np.where(ph == p)[0][-1])] for p in dict.fromkeys(ph.tolist())}
    return dict(kind=kind, rollout_id=rid, split=split, door=rec["door"], requested=req, achieved=ach,
                rerun_achieved=rec["achieved_openness"], rerun_abs_diff=det, rerun_series_max_abs_diff=series_diff, failure=stored["failure"],
                reason=stored["reason"], handle_kept=stored["handle_kept"], panels=panels,
                traj_hinge=np.round(np.asarray(S0["act_pos_hinge"])[::stride, :2], 4).tolist(),
                cmd_hinge=np.round(np.asarray(S0["cmd_pos_hinge"])[::stride, :2], 4).tolist(),
                openness_t=np.round(np.asarray(S0["openness"])[::stride], 4).tolist(), stride=stride,
                phases=ph_b, r=stored["geometry"]["hinge_to_handle_m"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    raw, od = cfg["paths"]["raw_dir"], cfg["paths"]["out_dir"]
    out_dir = os.path.join(od, "audit")
    test_door = cfg["_split"]["unseen_test"][0]
    doors = list(cfg["_split"]["train"]) + list(cfg["_split"]["unseen_val"])
    assert test_door not in doors
    # representative: test_seen replica 0 at grid targets 0.0 / 0.5 / 1.0  (k = 10*target_index + replica)
    grid = cfg["eval_grid"]
    reps = []
    for d in ("Refrigerator084", "Refrigerator079", "Refrigerator086"):
        for t in (0.0, 0.5, 1.0):
            k = 10 * grid.index(t)
            reps.append(("test_seen", C.rollout_id("test_seen", d, k, C.seed_for(cfg, "test_seen", d, k)), "rep"))
    # difficult: highest-target rollout per door with the door's characteristic failure (any generated split)
    diff = []
    for d, fail in (("Refrigerator068", "contact_lost"), ("Refrigerator077", "reach_limit"), ("Refrigerator061", "reach_limit")):
        cands = []
        for s in ("test_seen", "train", "val_seen"):
            for m in REC_read(raw, s):
                if m["door"] == d and m.get("failure") == fail:
                    cands.append((s, m))
        s, m = max(cands, key=lambda x: (x[0] == "test_seen", x[1]["requested_openness"]))
        diff.append((s, m["rollout_id"], "difficult"))
    print(f"door gallery: {len(doors)} doors (no {C.short(test_door)}); representative rollouts: {len(reps)}; difficult: {len(diff)}")
    print("  difficult cases:", [x[1] for x in diff])
    if a.dry_run:
        return
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "*.jpg")):
        os.remove(f)          # only this script's own previous renderings
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        dres = list(ex.map(door_job, [(a.config, d, out_dir) for d in doors]))
        rres = list(ex.map(rollout_job, [(a.config, s, rid, out_dir, k) for s, rid, k in reps + diff]))
    for r in rres:
        print(f"{r['rollout_id']}: stored {r['achieved']:.6f} rerun {r['rerun_achieved']:.6f} |diff| {r['rerun_abs_diff']:.2e} "
              f"series max|diff| {r['rerun_series_max_abs_diff']:.2e}, "
              f"{len(r['panels'])} panels")
    imgs = glob.glob(os.path.join(out_dir, "*.jpg"))
    audit = dict(doors=dres, rollouts=[r for r in rres if r["kind"] == "rep"], difficult=[r for r in rres if r["kind"] == "difficult"],
                 n_images=len(imgs), total_bytes=int(sum(os.path.getsize(p) for p in imgs)),
                 max_rerun_abs_diff=max(r["rerun_abs_diff"] for r in rres),
                 max_rerun_series_abs_diff=max(r["rerun_series_max_abs_diff"] for r in rres), unseen_test_door_rendered=False,
                 camera=dict(gallery="free camera, 1.75 m from the door on the robot side, elevation -12 deg, robot hidden",
                             rollouts=f"{AGENT} (robot-mounted; base pinned so identical in every rollout)",
                             topdown="free camera 1.9 m above the hinge, elevation -88 deg"))
    json.dump(C.jsonable(audit), open(os.path.join(od, "audit.json"), "w"))
    print(f"wrote {len(imgs)} images ({audit['total_bytes'] / 1e6:.2f} MB) + {os.path.join(od, 'audit.json')}; "
          f"max rerun |diff| {audit['max_rerun_abs_diff']:.2e}")


def REC_read(raw, s):
    from quantification_mit.envs.robocasa.cs230 import records as REC
    return REC.read_manifest(raw, s)


if __name__ == "__main__":
    main()
