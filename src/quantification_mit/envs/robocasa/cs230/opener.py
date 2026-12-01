"""CS230 scripted fridge-door opener + WBIK executor (ep65 kitchen, swapped door models).

All motion goes through WHOLE_BODY_IK exactly as in the existing eval lane
(`envs/robocasa/whole_body_ik.record_trajectory_with_wbik`): world-frame target
[pos(3), absolute axis-angle(3), gripper(1)], one env.step per target, nullspace gain 0,
torso pinned to its reset value, base velocity 0.

Fixed setup (config `robot.*`): robot base pinned to one world pose with robocasa's own
`set_robot_to_position`, arm at the PandaOmron home joints, gripper open, both doors closed.
Geometry is read from the simulator after that reset, never hard-coded.

Hinge frame ("hinge"): origin on the right-door hinge axis at the closed handle's height;
+x horizontal from the hinge toward the closed handle; +y = axis x (+x), the direction the
handle moves as the door opens (out of the fridge, toward the robot); +z = hinge axis (= up).
Base frame ("base"): mobilebase0_base body frame (pinned, so constant for every rollout).
"""
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

PHASES = ("approach_wp", "pre_grasp", "approach", "grasp", "pull", "hold")
FINGER_GEOMS = {1: ("gripper0_right_finger1_pad_collision", "gripper0_right_finger1_collision"),
                2: ("gripper0_right_finger2_pad_collision", "gripper0_right_finger2_collision")}
FAILURES = ("environment_load_failure", "invalid_geometry", "ik_failure", "pregrasp_unreachable",
            "grasp_failure", "contact_lost", "collision", "reach_limit", "hinge_limit",
            "scale_error", "timeout", "unknown")
MJ_HINGE = 3


# ---------------------------------------------------------------- env + reset
def make_env(cfg, door, render=False):
    import pathlib

    import robosuite
    from robosuite.controllers import load_composite_controller_config

    from quantification_mit.envs.robocasa.scene import _ensure_robocasa, _patch_destroy_sim
    _patch_destroy_sim()
    robocasa = _ensure_robocasa()
    c = cfg["controller"]
    path = pathlib.Path(robosuite.__file__).parent / "controllers/config/robots" / c["config_file"]
    assert path.exists(), path
    cc = load_composite_controller_config(controller=str(path))
    cc["composite_controller_specific_configs"]["ik_input_ref_frame"] = c["ik_input_ref_frame"]
    k = cfg["kitchen"]
    env = robocasa.make(
        k["task"], robots=cfg["robot"]["name"], controller_configs=cc, has_renderer=False,
        has_offscreen_renderer=render, use_camera_obs=False, horizon=100000, seed=k["env_seed"],
        ignore_done=True, control_freq=c["control_freq"], layout_ids=[k["layout_id"]],
        style_ids=[k["style_id"]], initialization_noise=cfg["robot"]["initialization_noise"],
        update_fxtr_cfg_dict={"fridge": {"config_name": door}})
    if not hasattr(env, "_destroy_sim"):
        env._destroy_sim = lambda: None
    env._cs230_door = door
    return env


def _subtree(m, root):
    out = set()
    for b in range(m.nbody):
        a = b
        while a != 0:
            if a == root:
                out.add(b)
                break
            a = int(m.body_parentid[a])
    return out


class GeometryError(RuntimeError):
    pass


def reset_pinned(cfg, env):
    """Reset, pin base / home arm / open gripper / closed doors, read geometry.

    Returns g: geometry + handles + the fixed initial-state fingerprint (`init`)."""
    from robocasa.utils import env_utils as EnvUtils
    rcfg = cfg["robot"]
    env.reset()
    m, d = env.sim.model, env.sim.data
    if not np.allclose(env.init_robot_base_ori_anchor, [0, 0, rcfg["base_yaw_rad"]], atol=1e-3):
        raise GeometryError(f"robot base yaw anchor {env.init_robot_base_ori_anchor} != config")
    EnvUtils.set_robot_to_position(env, np.array(rcfg["base_pos_world"], dtype=float))
    robot = env.robots[0]
    d.qpos[robot._ref_joint_pos_indexes] = np.array(rcfg["arm_home_qpos"])
    d.qvel[:] = 0.0
    door_j = {}
    for j in range(m.njnt):
        n = m.joint_id2name(j) or ""
        if "fridge" in n and "door" in n and m.jnt_type[j] == MJ_HINGE:
            d.qpos[m.jnt_qposadr[j]] = 0.0
            side = "right" if "right" in n else "left" if "left" in n else None
            if side:
                door_j[side] = j
    # open the gripper fully (finger joints to their open limits)
    for jn, lim in (("gripper0_right_finger_joint1", 1), ("gripper0_right_finger_joint2", 0)):
        jid = m.joint_name2id(jn)
        d.qpos[m.jnt_qposadr[jid]] = m.jnt_range[jid, lim]
    tid = m.joint_name2id("mobilebase0_joint_torso_height")
    d.qpos[m.jnt_qposadr[tid]] = float(rcfg["torso_qpos"])
    env.sim.forward()

    jap = robot.composite_controller.joint_action_policy
    jap.Kn = np.full_like(jap.Kn, cfg["controller"]["nullspace_gain"])
    cc_obj = robot.composite_controller
    split = getattr(cc_obj, "_whole_body_controller_action_split_indexes", None) or {}
    torso_slice = split.get("torso")
    torso_hold = None
    if torso_slice is not None:
        tpart = cc_obj.part_controllers.get("torso")
        jn = getattr(tpart, "joint_names", None) if tpart else None
        if jn:
            torso_hold = d.qpos[[m.jnt_qposadr[m.joint_name2id(n)] for n in jn]].copy()

    bid = m.body_name2id(rcfg["base_body"])
    base_pos = d.xpos[bid].copy()
    base_quat = R.from_matrix(d.xmat[bid].reshape(3, 3))
    if np.abs(base_pos[:2] - np.array(rcfg["base_pos_world"][:2])).max() > 2e-3:
        raise GeometryError(f"base not pinned: {base_pos[:2]}")

    if "right" not in door_j:
        raise GeometryError("no right fridge door hinge")
    jid = door_j["right"]
    door_body = int(m.jnt_bodyid[jid])
    bodies = _subtree(m, door_body)
    gname = lambda g_: m.geom_id2name(g_) or ""
    door_geoms = [g_ for g_ in range(m.ngeom) if int(m.geom_bodyid[g_]) in bodies]
    handle_geoms = [g_ for g_ in door_geoms if "handle" in gname(g_)]
    hm = [g_ for g_ in handle_geoms if gname(g_).endswith("handle_main")]
    if len(hm) != 1:
        raise GeometryError(f"expected one handle_main, got {[gname(x) for x in handle_geoms]}")
    hg = hm[0]
    axis_raw = d.xaxis[jid].copy()
    if axis_raw[2] < 0.99:
        raise GeometryError(f"hinge axis not world-up: {axis_raw}")
    rng_max = float(m.jnt_range[jid, 1])
    if abs(rng_max - cfg["openness"]["open_angle_rad"]) > 1e-3:
        raise GeometryError(f"hinge range {rng_max} != config open angle")
    axis = np.array([0.0, 0.0, 1.0])
    anchor = d.xanchor[jid].copy()
    h_pos = d.geom_xpos[hg].copy()
    rel = h_pos - anchor
    xh = rel - axis * (rel @ axis)
    r = float(np.linalg.norm(xh))
    if not 0.15 < r < 0.6:
        raise GeometryError(f"hinge->handle radius {r:.3f} out of range")
    xh /= r
    yh = np.cross(axis, xh)
    origin = anchor + axis * (h_pos[2] - anchor[2])
    Rh = np.stack([xh, yh, axis], axis=1)

    sid = m.site_name2id(cfg["controller"]["grip_site"])
    pad_ids = {k: set(m.geom_name2id(n) for n in v) for k, v in FINGER_GEOMS.items()}
    robot_geoms = set(x for x in range(m.ngeom) if gname(x).startswith(("robot0_", "mobilebase0_")))
    fridge_geoms = set(x for x in range(m.ngeom) if gname(x).startswith("fridge"))
    arm_adr = np.array(robot._ref_joint_pos_indexes)
    f_adr = [int(m.jnt_qposadr[m.joint_name2id(n)]) for n in
             ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")]
    init = dict(base_pos=base_pos.tolist(), base_quat_xyzw=base_quat.as_quat().tolist(),
                arm_qpos=d.qpos[arm_adr].tolist(),
                torso_qpos=(torso_hold.tolist() if torso_hold is not None else None),
                finger_qpos=d.qpos[f_adr].tolist(),
                right_door_q=float(d.qpos[m.jnt_qposadr[jid]]),
                left_door_q=(float(d.qpos[m.jnt_qposadr[door_j["left"]]]) if "left" in door_j else None),
                site_pos=d.site_xpos[sid].tolist(),
                site_quat_xyzw=R.from_matrix(d.site_xmat[sid].reshape(3, 3)).as_quat().tolist())
    return dict(m=m, d=d, sid=sid, jid=jid, qadr=int(m.jnt_qposadr[jid]), range=rng_max,
                left_qadr=(int(m.jnt_qposadr[door_j["left"]]) if "left" in door_j else None),
                anchor=anchor, axis=axis, origin=origin, Rh=Rh, r=r, handle_pos=h_pos,
                handle_geom=hg, handle_geoms=set(handle_geoms), pad_ids=pad_ids,
                robot_geoms=robot_geoms, fridge_geoms=fridge_geoms, f_adr=f_adr,
                torso_slice=torso_slice, torso_hold=torso_hold,
                base_pos=base_pos, base_rot=base_quat, init=init)


def bar_axis(g):
    m, d, hg = g["m"], g["d"], g["handle_geom"]
    hb = d.geom_xmat[hg].reshape(3, 3)
    if int(m.geom_type[hg]) in (3, 5):          # capsule / cylinder: local z
        ax, half = hb[:, 2], float(m.geom_size[hg][1])
    else:                                        # box: longest half-size
        k = int(np.argmax(m.geom_size[hg][:3]))
        ax, half = hb[:, k], float(m.geom_size[hg][k])
    if abs(ax[2]) > 0.5:
        ax = ax * np.sign(ax[2])
    return ax.copy(), half


def geometry_record(g, cfg, door):
    ax, half = bar_axis(g)
    man = cfg["_split"]["doors"][door]
    return dict(hinge_origin=g["origin"].tolist(), hinge_anchor=g["anchor"].tolist(),
                hinge_axis=g["axis"].tolist(), hinge_range_rad=g["range"],
                handle_pos=g["handle_pos"].tolist(), handle_z=float(g["handle_pos"][2]),
                hinge_to_handle_m=g["r"], R_hinge_to_world=g["Rh"].tolist(),
                handle_bar_axis=ax.tolist(), handle_bar_half_len=half,
                door_width_m=man.get("door_width"), door_height_m=man.get("door_height"),
                handle_pos_base=g["base_rot"].inv().apply(g["handle_pos"] - g["base_pos"]).tolist())


# ---------------------------------------------------------------- executor
def execute(cfg, env, g, schedule, video_path=None, grasp_check=True, camera="robot0_agentview_center",
            t_start=None, snapper=None, snap_steps=()):
    """Run a schedule of (phase, pos_world, Rotation, grip, noise_vec) through WBIK.

    Records every step. If grasp_check, evaluates the grasp at the last 'grasp' step and stops
    there on failure. Returns (series, events)."""
    m, d, sid = g["m"], g["d"], g["sid"]
    adim = env.action_dim
    t_start = t_start or time.time()
    S = {k: [] for k in ("phase", "cmd_pos", "cmd_quat", "act_pos", "act_quat", "grip_cmd", "finger_q",
                         "hinge_angle", "openness", "left_openness", "handle_dist", "finger1_contact",
                         "finger2_contact", "arm_fridge_contacts")}
    ev = dict(grasp_ok=None, grasp_info={}, lost_step=None, nan_step=None, timeout=False, first_grasp_step=None)
    frames = []
    # optional read-only snapshots (rendering does not touch the physics state): step -1 = before any action
    ev["snaps"] = {}
    if snapper is not None and -1 in snap_steps:
        ev["snaps"][-1] = snapper(env, g)
    n_grasp = sum(1 for s in schedule if s[0] == "grasp")
    seen_grasp = 0
    for i, (phase, pos, rot, grip, noise) in enumerate(schedule):
        cmd = np.asarray(pos, float) + (0.0 if noise is None else noise)
        a = np.zeros(adim, dtype=np.float32)
        a[0:3] = cmd
        a[3:6] = rot.as_rotvec()
        a[6] = grip
        if g["torso_hold"] is not None:
            a[g["torso_slice"][0]:g["torso_slice"][1]] = g["torso_hold"]
        env.step(a)
        if not np.all(np.isfinite(d.qpos)):
            ev["nan_step"] = i
            break
        sp = d.site_xpos[sid].copy()
        sq = R.from_matrix(d.site_xmat[sid].reshape(3, 3))
        q = float(d.qpos[g["qadr"]])
        hp = d.geom_xpos[g["handle_geom"]]
        ax, half = bar_axis(g)
        t = np.clip((sp - hp) @ ax, -half, half)
        hdist = float(np.linalg.norm(sp - (hp + ax * t)))
        p1 = p2 = False
        n_arm = 0
        for ci in range(d.ncon):
            c = d.contact[ci]
            a1, a2 = int(c.geom1), int(c.geom2)
            for x, y in ((a1, a2), (a2, a1)):
                if y in g["handle_geoms"]:
                    if x in g["pad_ids"][1]:
                        p1 = True
                    elif x in g["pad_ids"][2]:
                        p2 = True
            if (a1 in g["robot_geoms"] and a2 in g["fridge_geoms"]) or (a2 in g["robot_geoms"] and a1 in g["fridge_geoms"]):
                n_arm += 1
        S["phase"].append(phase)
        S["cmd_pos"].append(cmd)
        S["cmd_quat"].append(rot.as_quat())
        S["act_pos"].append(sp)
        S["act_quat"].append(sq.as_quat())
        S["grip_cmd"].append(float(grip))
        S["finger_q"].append(d.qpos[g["f_adr"]].copy())
        S["hinge_angle"].append(q)
        S["openness"].append(float(np.clip(q / cfg["openness"]["open_angle_rad"], *cfg["openness"]["clip"])))
        S["left_openness"].append(float(np.clip(d.qpos[g["left_qadr"]] / cfg["openness"]["open_angle_rad"], 0, 1))
                                  if g["left_qadr"] is not None else 0.0)
        S["handle_dist"].append(hdist)
        S["finger1_contact"].append(p1)
        S["finger2_contact"].append(p2)
        S["arm_fridge_contacts"].append(n_arm)
        width_now = float(S["finger_q"][-1][0] - S["finger_q"][-1][1])
        between = (p1 and p2) or (hdist < 0.01 and 0.004 < width_now < 0.075)
        if between and grip > 0 and ev["first_grasp_step"] is None:
            ev["first_grasp_step"] = i
        if snapper is not None and i in snap_steps:
            ev["snaps"][i] = snapper(env, g)
        if video_path is not None and i % 2 == 0:
            frames.append(env.sim.render(camera_name=camera, height=480, width=640)[::-1])
        if phase == "grasp":
            seen_grasp += 1
            if grasp_check and seen_grasp == n_grasp:
                width = float(S["finger_q"][-1][0] - S["finger_q"][-1][1])
                # handle between the fingers: both fingers touch a handle geom, OR the grip site is on
                # the bar and the fingers stopped part-closed (something is between them).
                by_contact = p1 and p2 and width > 0.004 and hdist < 0.03
                by_width = hdist < 0.01 and 0.004 < width < 0.075
                ok = by_contact or by_width
                ev["grasp_ok"] = bool(ok)
                ev["grasp_info"] = dict(finger1_contact=p1, finger2_contact=p2, finger_width_m=width,
                                        site_to_bar_m=hdist, by_contact=bool(by_contact), by_width=bool(by_width))
                if not ok:
                    break
        held_phase = phase in ("pull", "hold", "replay", "settle")
        if held_phase and ev["lost_step"] is None and ev["first_grasp_step"] is not None \
                and hdist > cfg["contact_lost_dist_m"]:
            ev["lost_step"] = i
        if time.time() - t_start > cfg["timeout_s"]:
            ev["timeout"] = True
            break
    for k in list(S):
        if k != "phase":
            S[k] = np.asarray(S[k])
    if video_path is not None and frames:
        import imageio
        os.makedirs(os.path.dirname(video_path) or ".", exist_ok=True)
        imageio.mimwrite(video_path, frames, fps=20)
    return S, ev


# ---------------------------------------------------------------- scripted policy
def profile(name, u):
    u = np.clip(u, 0.0, 1.0)
    return {"min_jerk": lambda: 10 * u**3 - 15 * u**4 + 6 * u**5, "linear": lambda: u,
            "ease_in": lambda: u**2, "ease_out": lambda: 1 - (1 - u) ** 2}[name]()


def sample_params(cfg, seed, target):
    """Deterministic policy variations for one rollout (seeded)."""
    p = cfg["policy"]
    rng = np.random.default_rng([seed, 2])
    return dict(
        target_openness=float(target), approach_pitch_deg=float(p["approach_pitch_deg"]),
        grasp_offset_m=float(rng.uniform(*p["grasp_offset_m"])),
        d_pre_m=float(rng.uniform(*p["d_pre_m"])),
        lateral_wp_m=float(rng.uniform(*p["lateral_wp_m"])),
        roll_deg=float(rng.uniform(*p["roll_deg"])),
        pull_steps=int(rng.integers(p["pull_steps"][0], p["pull_steps"][1] + 1)),
        profile=str(rng.choice(p["profiles"])),
        noise_sigma_m=float(p["target_noise_sigma_m"]),
        noise_seed=int(rng.integers(0, 2**31 - 1)),
        phase_steps=dict(p["phase_steps"]), settle_steps=int(cfg["settle_steps"]))


def plan_schedule(cfg, g, params):
    """Phases 3-7 of the policy as a list of (phase, pos, Rotation, grip, noise)."""
    d, sid = g["d"], g["sid"]
    ps = params["phase_steps"]
    nrng = np.random.default_rng(params["noise_seed"])
    noise = lambda: nrng.normal(0, params["noise_sigma_m"], 3)
    ax, _ = bar_axis(g)
    approach = -g["Rh"][:, 1]                               # into the fridge
    closing = np.cross(approach, ax)
    closing /= np.linalg.norm(closing)
    p0 = d.site_xpos[sid].copy()
    R0 = R.from_matrix(d.site_xmat[sid].reshape(3, 3))
    if closing @ R0.as_matrix()[:, 0] < 0:
        closing = -closing
    pitch = np.deg2rad(params["approach_pitch_deg"])
    appr = R.from_rotvec(closing * pitch).apply(approach)
    if appr[2] > 0:                                         # tilt DOWNWARD into the handle
        appr = R.from_rotvec(-closing * pitch).apply(approach)
    ycol = np.cross(appr, closing)
    R_grasp = R.from_matrix(np.stack([closing, ycol, appr], axis=1))
    R_grasp = R.from_rotvec(appr * np.deg2rad(params["roll_deg"])) * R_grasp
    p_grasp = g["handle_pos"] + ax * params["grasp_offset_m"]
    p_pre = p_grasp + g["Rh"][:, 1] * params["d_pre_m"]
    p_wp = p_pre + g["Rh"][:, 0] * params["lateral_wp_m"]

    sched = []

    def seg(phase, pa, Ra, pb, Rb, n, grip):
        sl = Slerp([0, 1], R.concatenate([Ra, Rb]))
        for k in range(1, n + 1):
            s = profile("min_jerk", k / n)
            sched.append((phase, pa + (pb - pa) * s, sl([s])[0], grip, noise()))

    seg("approach_wp", p0, R0, p_wp, R_grasp, ps["approach_wp"], -1.0)
    seg("pre_grasp", p_wp, R_grasp, p_pre, R_grasp, ps["pre_grasp"], -1.0)
    seg("approach", p_pre, R_grasp, p_grasp, R_grasp, ps["approach"], -1.0)
    for _ in range(ps["grasp"]):
        sched.append(("grasp", p_grasp, R_grasp, 1.0, noise()))
    phi_star = params["target_openness"] * cfg["openness"]["open_angle_rad"]
    hinge = g["anchor"]
    for k in range(1, params["pull_steps"] + 1):
        phi = phi_star * profile(params["profile"], k / params["pull_steps"])   # o*=0 -> phi=0: no pull
        Rz = R.from_rotvec(g["axis"] * phi)
        sched.append(("pull", hinge + Rz.apply(p_grasp - hinge), Rz * R_grasp, 1.0, noise()))
    _, pend, Rend, _, _ = sched[-1]
    for _ in range(params["settle_steps"]):
        sched.append(("hold", pend, Rend, 1.0, None))
    return sched


def _phase_end(S, name):
    idx = [i for i, p in enumerate(S["phase"]) if p == name]
    return idx[-1] if idx else None


def classify(cfg, S, ev, target, lane="scripted"):
    """-> (failure or None, reason, last_valid_phase, handle_kept, usable)."""
    tol = cfg["success_tol"]
    phases = S["phase"]
    last = phases[-1] if phases else None
    o = float(S["openness"][-1]) if len(phases) else 0.0
    err_vec = np.linalg.norm(S["cmd_pos"] - S["act_pos"], axis=1) if len(phases) else np.zeros(0)
    if ev["nan_step"] is not None:
        return "ik_failure", f"non-finite qpos at step {ev['nan_step']}", last, False, False
    if ev["timeout"]:
        return "timeout", f"wall time exceeded {cfg['timeout_s']} s at step {len(phases)}", last, False, False
    if target > 1.0 + 1e-9:
        return "hinge_limit", f"requested openness {target} exceeds the hinge range", None, False, False
    if lane == "scripted":
        if ev["grasp_ok"] is False:
            ia = _phase_end(S, "approach")
            e = float(err_vec[ia]) if ia is not None else float("nan")
            gi = ev["grasp_info"]
            if e > cfg["pregrasp_tol_m"]:
                return ("pregrasp_unreachable",
                        f"grip site {100*e:.1f} cm from the commanded grasp pose at the end of approach "
                        f"(tol {100*cfg['pregrasp_tol_m']:.0f} cm); pads {gi}", "pre_grasp", False, False)
            return ("grasp_failure", f"handle not between the fingers after closing: {gi}", "approach", False, False)
        grasped = bool(ev["grasp_ok"])
    else:
        grasped = ev["first_grasp_step"] is not None
        if not grasped:
            return "grasp_failure", "both finger pads never touched the handle with the gripper closed", None, False, False
    if ev["lost_step"] is not None:
        return ("contact_lost", f"grip site > {100*cfg['contact_lost_dist_m']:.0f} cm from the handle bar at step "
                f"{ev['lost_step']} ({phases[ev['lost_step']]}), openness then {S['openness'][ev['lost_step']]:.3f}",
                phases[max(ev['lost_step'] - 1, 0)], False, False)
    err = o - target
    if abs(err) <= tol:
        return None, f"achieved {o:.3f} vs requested {target:.3f}", last, True, True
    ip = _phase_end(S, "pull") if lane == "scripted" else _phase_end(S, "replay")
    end_err = float(err_vec[max(ip - 9, 0):ip + 1].mean()) if ip is not None else 0.0
    arm_hits = int(S["arm_fridge_contacts"].max()) if len(phases) else 0
    if err < 0 and end_err > cfg["reach_tol_m"]:
        return ("reach_limit", f"arm trails the pull target by {100*end_err:.1f} cm at the end of the pull; "
                f"achieved {o:.3f} < requested {target:.3f}", "grasp", True, True)
    if arm_hits > 0:
        return ("collision", f"a non-gripper robot geom (robot0_*/mobilebase0_*) touched a fridge geom "
                f"({arm_hits} contacts max); achieved {o:.3f} vs {target:.3f}",
                "pull", True, True)
    return ("scale_error", f"handle held but achieved {o:.3f} vs requested {target:.3f} (|err| {abs(err):.3f} > {tol})",
            "hold", True, True)


def to_frames(g, P_world):
    """world positions -> (hinge, base) frame positions."""
    P = np.asarray(P_world)
    hinge = (P - g["origin"]) @ g["Rh"]
    base = g["base_rot"].inv().apply(P - g["base_pos"])
    return hinge, base


def run_scripted(cfg, door, target, seed, video_path=None, snapper=None, snap_steps=None):
    """One full scripted rollout. Never raises: env/geometry errors become failure records.

    snap_steps: optional explicit set of step indices (-1 = before any action) at which `snapper` is called
    (read-only). None keeps the default (-1, end of grasp, end of pull, final)."""
    t0 = time.time()
    params = sample_params(cfg, seed, target)
    base = dict(door=door, requested_openness=float(target), seed=int(seed), params=params,
                requested_angle_rad=float(target) * cfg["openness"]["open_angle_rad"])
    env = None
    try:
        try:
            env = make_env(cfg, door, render=video_path is not None or snapper is not None)
        except Exception as e:  # noqa: BLE001
            return dict(base, success=False, failure="environment_load_failure", reason=repr(e)[:500],
                        last_valid_phase=None, handle_kept=False, usable=False, runtime_s=time.time() - t0), None
        try:
            g = reset_pinned(cfg, env)
        except GeometryError as e:
            return dict(base, success=False, failure="invalid_geometry", reason=str(e)[:500],
                        last_valid_phase=None, handle_kept=False, usable=False, runtime_s=time.time() - t0), None
        sched = plan_schedule(cfg, g, params)
        try:
            ph = [s[0] for s in sched]
            if snap_steps is None:
                snap_steps = (-1, max(i for i, p in enumerate(ph) if p == "grasp"),
                              max(i for i, p in enumerate(ph) if p == "pull"), len(ph) - 1) if snapper else ()
            S, ev = execute(cfg, env, g, sched, video_path=video_path, grasp_check=True, t_start=t0,
                            snapper=snapper, snap_steps=snap_steps)
        except Exception as e:  # noqa: BLE001
            return dict(base, success=False, failure="unknown", reason=f"exception during execution: {e!r}"[:500],
                        last_valid_phase=None, handle_kept=False, usable=False, runtime_s=time.time() - t0,
                        init_state=g["init"], geometry=geometry_record(g, cfg, door)), None
        failure, reason, last_phase, kept, usable = classify(cfg, S, ev, target, lane="scripted")
        hinge_cmd, base_cmd = to_frames(g, S["cmd_pos"])
        hinge_act, base_act = to_frames(g, S["act_pos"])
        S.update(cmd_pos_hinge=hinge_cmd, act_pos_hinge=hinge_act, cmd_pos_base=base_cmd, act_pos_base=base_act)
        ph = np.array(S["phase"])
        pull = ph == "pull"
        err_vec = np.linalg.norm(S["cmd_pos"] - S["act_pos"], axis=1)
        rec = dict(
            base, achieved_openness=float(S["openness"][-1]) if len(ph) else 0.0,
            final_angle_rad=float(S["hinge_angle"][-1]) if len(ph) else 0.0,
            scale_error=(float(S["openness"][-1]) - float(target)) if len(ph) else None,
            success=failure is None, failure=failure, reason=reason, last_valid_phase=last_phase,
            handle_kept=kept, usable=usable, grasp=ev["grasp_info"], first_grasp_step=ev["first_grasp_step"],
            lost_step=ev["lost_step"], n_steps=int(len(ph)),
            row_end_step=int(np.where(pull)[0][-1] + 1) if pull.any() else None,
            track_err_pull_cm=float(100 * err_vec[pull].mean()) if pull.any() else None,
            track_err_mean_cm=float(100 * err_vec.mean()) if len(ph) else None,
            max_openness=float(S["openness"].max()) if len(ph) else 0.0,
            arm_fridge_contact=bool(S["arm_fridge_contacts"].max() > 0) if len(ph) else False,
            init_state=g["init"], geometry=geometry_record(g, cfg, door),
            frames=dict(world="MuJoCo world", base=f"{cfg['robot']['base_body']} body frame (pinned)",
                        hinge="origin on hinge axis at closed-handle height; +x hinge->handle; "
                              "+y opening direction; +z hinge axis (up)",
                        site=cfg["controller"]["grip_site"]),
            runtime_s=time.time() - t0)
        if snapper is not None:
            rec["_snaps"] = ev["snaps"]          # not saved by records.save (caller-owned, in-memory only)
        return rec, S
    finally:
        if env is not None:
            env.close()


# ---------------------------------------------------------------- replay (eval ladder)
def replay_targets(cfg, door, targets_world, video_path=None, snapper=None):
    """Execute absolute world targets (N,7)=[pos, axis-angle, grip] from the pinned reset, then hold
    the last target for settle_steps. Returns (S, ev, g). Used by oracle / reconstruction / generation."""
    t0 = time.time()
    env = make_env(cfg, door, render=video_path is not None or snapper is not None)
    try:
        g = reset_pinned(cfg, env)
        sched = [("replay", t[:3], R.from_rotvec(t[3:6]), float(np.sign(t[6]) if abs(t[6]) > 0.01 else -1.0), None)
                 for t in targets_world]
        last = sched[-1]
        sched += [("settle", last[1], last[2], last[3], None)] * int(cfg["settle_steps"])
        snap_steps = (-1, len(targets_world) - 1, len(sched) - 1) if snapper else ()
        S, ev = execute(cfg, env, g, sched, video_path=video_path, grasp_check=False, t_start=t0,
                        snapper=snapper, snap_steps=snap_steps)
        return S, ev, g
    finally:
        env.close()
