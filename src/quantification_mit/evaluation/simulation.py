"""Simulation video recording for generated trajectories."""

import gzip
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .common import get_video_recorder, pick_representative_traj


@dataclass
class _StateReplayResult:
    """Lightweight result object for state-replay videos (duck-types PDExecutionResult)."""
    openness: float
    steps: int


def _build_replay_kwargs(task_name, data_path, anchor_idx, npz_meta):
    """Build task-specific kwargs for record_trajectory_with_pd."""
    from quantification_mit.envs.registry import TASK_CONFIGS, get_task_config

    obj_positions, meta_seed, meta_qpos0, meta_qvel0, \
        initial_item_pos, meta_ep_index, meta_demo_dir = npz_meta

    task_cfg = get_task_config(task_name) if task_name in TASK_CONFIGS else {}
    is_robosuite = task_cfg.get("env_type") == "robosuite"
    is_robocasa = task_cfg.get("env_type") == "robocasa"

    seed = int(meta_seed[anchor_idx]) if meta_seed is not None else 0
    qpos0 = np.asarray(meta_qpos0[anchor_idx]) if meta_qpos0 is not None else None
    qvel0 = np.asarray(meta_qvel0[anchor_idx]) if meta_qvel0 is not None else None
    obj_pos = obj_positions[anchor_idx] if obj_positions is not None else None

    kw = {}
    if is_robosuite:
        kw["task_name"] = task_name
        if initial_item_pos is not None:
            kw["initial_item_pos"] = initial_item_pos[anchor_idx]
    elif is_robocasa:
        if meta_demo_dir is not None and meta_ep_index is not None:
            kw["demo_dir"] = meta_demo_dir
            kw["ep_index"] = int(meta_ep_index[anchor_idx])
        basename = os.path.basename(data_path).lower()
        if "fridge" in basename:
            # An explicit converter-written flag beats the filename heuristic.
            # R→L datasets need the right door pre-opened because their left
            # segment starts mid-episode; L→R ("_solo") datasets must NOT, since
            # their demos open the left door with the right one shut.
            _f = np.load(data_path, allow_pickle=True).files
            _explicit = None
            if "pre_open_right_needed" in _f:
                _explicit = bool(np.load(data_path, allow_pickle=True)["pre_open_right_needed"])
            if "_right_" in basename or "_right." in basename or "fridge_right" in basename:
                kw["door_side"] = "right"
            elif "_left_" in basename or "_left." in basename or "fridge_left" in basename:
                kw["door_side"] = "left"
                kw["pre_open_right"] = True if _explicit is None else _explicit
                # Slower tracking: gives handle time to rotate along hinge arc
                # before arm commits to next waypoint (prevents slip at ~30%).
                kw["steps_per_waypoint"] = 20
    elif task_name == "door-open":
        kw["door_pos"] = obj_pos
    else:
        kw["obj_pos"] = obj_pos

    return kw, seed, qpos0, qvel0


def _load_npz_meta(data_path):
    """Load metadata arrays from NPZ for replay setup."""
    from quantification_mit.envs.registry import (
        detect_task_from_npz, get_object_positions_from_npz,
    )
    npz = np.load(data_path, allow_pickle=True)
    task_name = detect_task_from_npz(data_path)
    obj_positions = get_object_positions_from_npz(npz, task_name)
    meta_seed = npz["meta_seed"] if "meta_seed" in npz.files else None
    meta_qpos0 = npz["meta_qpos0"] if "meta_qpos0" in npz.files else None
    meta_qvel0 = npz["meta_qvel0"] if "meta_qvel0" in npz.files else None
    initial_item_pos = npz["initial_item_pos"] if "initial_item_pos" in npz.files else None
    meta_ep_index = npz["meta_ep_index"] if "meta_ep_index" in npz.files else None
    meta_demo_dir = str(npz["meta_demo_dir"]) if "meta_demo_dir" in npz.files else None
    if meta_demo_dir is None and "dessert" in os.path.basename(data_path).lower():
        meta_demo_dir = "data/robocasa_demos/v1.0/pretrain/composite/DessertUpgrade/20250724/lerobot"
    return task_name, (obj_positions, meta_seed, meta_qpos0, meta_qvel0,
                       initial_item_pos, meta_ep_index, meta_demo_dir)


def simulate_videos(gen_data, data_path, video_dir, video_prefix=""):
    """Record PD-controller simulation videos for generated trajectories.

    For each generation target, picks the representative trajectory (closest
    to batch mean), loads anchor metadata from the NPZ, and records an MP4.

    Args:
        gen_data: Standardized dict with "targets", "Xg", "idx_anchor".
            Xg values must be in original (de-standardized) coordinate space.
        data_path: Path to NPZ file for loading anchor metadata (seed, qpos0, etc.).
        video_dir: Directory for saving MP4 videos.
        video_prefix: Prefix for video filenames.

    Returns:
        dict mapping name -> (mp4_path, PDExecutionResult).
    """
    os.makedirs(video_dir, exist_ok=True)

    task_name, npz_meta = _load_npz_meta(data_path)
    record_fn = get_video_recorder(task_name)
    print(f"  Detected task: {task_name}")

    targets = gen_data["targets"]
    Xg = gen_data["Xg"]
    idx_anchor = gen_data["idx_anchor"]

    results = {}
    for name in targets:
        gen_batch = np.asarray(Xg[name])
        anchor_idx = idx_anchor[name]
        traj = pick_representative_traj(gen_batch)

        fname = f"{video_prefix}{name}.mp4" if video_prefix else f"{name}.mp4"
        mp4_path = os.path.join(video_dir, fname)

        kw, seed, qpos0, qvel0 = _build_replay_kwargs(
            task_name, data_path, anchor_idx, npz_meta)

        try:
            result = record_fn(
                traj, mp4_path, seed=seed,
                qpos0=qpos0, qvel0=qvel0, fps=60, verbose=False, **kw,
            )
            results[name] = (mp4_path, result)
            print(f"  Video {name}: openness={result.openness:.3f}, steps={result.steps}")
        except Exception as e:
            print(f"  Video {name}: FAILED — {e}")
            results[name] = (None, None)

    return results


def simulate_gt_videos(gen_data, data_path, video_dir, video_prefix="gt_"):
    """Record PD-controller replay videos for the GT anchor trajectories.

    Mirrors simulate_videos but uses X_anchor (the GT training trajectory
    nearest to each z0 target) instead of the generated trajectory. This
    gives the upper bound on what the controller can achieve — if GT replay
    matches the target but generated replay doesn't, the model is the
    bottleneck; if neither hits the target, the controller is.

    Returns:
        dict mapping name -> (mp4_path, PDExecutionResult).
    """
    os.makedirs(video_dir, exist_ok=True)

    task_name, npz_meta = _load_npz_meta(data_path)
    record_fn = get_video_recorder(task_name)

    targets = gen_data["targets"]
    X_anchor = gen_data["X_anchor"]
    idx_anchor = gen_data["idx_anchor"]

    results = {}
    for name in targets:
        traj = np.asarray(X_anchor[name])
        anchor_idx = idx_anchor[name]

        fname = f"{video_prefix}{name}.mp4"
        mp4_path = os.path.join(video_dir, fname)

        kw, seed, qpos0, qvel0 = _build_replay_kwargs(
            task_name, data_path, anchor_idx, npz_meta)

        try:
            result = record_fn(
                traj, mp4_path, seed=seed,
                qpos0=qpos0, qvel0=qvel0, fps=60, verbose=False, **kw,
            )
            results[name] = (mp4_path, result)
            print(f"  GT video {name}: openness={result.openness:.3f}, steps={result.steps}")
        except Exception as e:
            print(f"  GT video {name}: FAILED — {e}")
            results[name] = (None, None)

    return results


def simulate_state_replay_videos(gen_data, data_path, video_dir, video_prefix="state_"):
    """Record direct MuJoCo state-replay videos for the anchor episodes.

    RoboCasa fridge-open only. Injects per-step qpos/qvel from the demo's
    states.npz — no PD controller, no actions, pure kinematic reproduction.
    This is the strongest ground-truth ceiling: failures here indicate env
    nondeterminism or wrong init, not model or controller issues.

    Returns:
        dict mapping name -> (mp4_path, _StateReplayResult). Empty dict when
        the task is not RoboCasa fridge or episode files are missing.
    """
    task_name, npz_meta = _load_npz_meta(data_path)
    from quantification_mit.envs.registry import TASK_CONFIGS, get_task_config
    task_cfg = get_task_config(task_name) if task_name in TASK_CONFIGS else {}
    if task_cfg.get("env_type") != "robocasa":
        return {}

    basename = os.path.basename(data_path).lower()
    if "fridge" not in basename:
        return {}

    (_, meta_seed, _, _, _, meta_ep_index, meta_demo_dir) = npz_meta
    if meta_demo_dir is None:
        # Fallback to the canonical OpenFridge demo dir (same path record_5_fridge_rl_demos.py uses)
        meta_demo_dir = "data/robocasa_demos/v1.0/pretrain/atomic/OpenFridge/20250819/lerobot"
    if meta_ep_index is None:
        print("  [state-replay] meta_ep_index missing from NPZ — skipping")
        return {}

    door_side = None
    if "_right_" in basename or "fridge_right" in basename:
        door_side = "right"
    elif "_left_" in basename or "fridge_left" in basename:
        door_side = "left"

    import imageio
    from quantification_mit.envs.robocasa.fridge_open import (
        _make_env, _get_fridge_door_qpos,
    )

    os.makedirs(video_dir, exist_ok=True)

    targets = gen_data["targets"]
    idx_anchor = gen_data["idx_anchor"]

    results = {}
    for name in targets:
        anchor_idx = idx_anchor[name]
        ep_num = int(meta_ep_index[anchor_idx])
        ep_dir = os.path.join(meta_demo_dir, "extras", f"episode_{ep_num:06d}")
        states_path = os.path.join(ep_dir, "states.npz")
        xml_path = os.path.join(ep_dir, "model.xml.gz")
        meta_path = os.path.join(ep_dir, "ep_meta.json")

        if not (os.path.isfile(states_path) and os.path.isfile(xml_path)):
            print(f"  State replay {name}: missing episode files ({ep_dir}) — skip")
            results[name] = (None, None)
            continue

        mp4_path = os.path.join(video_dir, f"{video_prefix}{name}.mp4")
        seed = int(meta_seed[anchor_idx]) if meta_seed is not None else 0

        env = None
        writer = None
        try:
            sim_states = np.load(states_path, allow_pickle=True)["states"]
            with gzip.open(xml_path, "rb") as f:
                xml_str = f.read().decode()
            ep_meta = None
            if os.path.isfile(meta_path):
                with open(meta_path) as f:
                    ep_meta = json.load(f)

            env = _make_env("robot0_agentview_center", horizon=2000, seed=seed)
            if ep_meta is not None and hasattr(env, "set_ep_meta"):
                env.set_ep_meta(ep_meta)
            env.reset()
            xml = env.edit_model_xml(xml_str)
            env.reset_from_xml_string(xml)
            env.sim.reset()

            nq = env.sim.model.nq
            nv = env.sim.model.nv

            state_0 = sim_states[0]
            env.sim.data.qpos[:] = state_0[1:1 + nq]
            env.sim.data.qvel[:] = state_0[1 + nq:1 + nq + nv]
            env.sim.forward()

            if door_side is not None:
                _, range_max = _get_fridge_door_qpos(env, door_side)
            else:
                range_max = 1.0

            writer = imageio.get_writer(mp4_path, fps=60)
            for i in range(0, len(sim_states), 2):
                state = sim_states[i]
                env.sim.data.qpos[:] = state[1:1 + nq]
                env.sim.data.qvel[:] = state[1 + nq:1 + nq + nv]
                env.sim.forward()
                frame = env.sim.render(
                    width=640, height=480, camera_name="robot0_agentview_center")
                frame = np.flip(frame, axis=0)
                writer.append_data(frame)

            state_last = sim_states[-1]
            env.sim.data.qpos[:] = state_last[1:1 + nq]
            env.sim.data.qvel[:] = state_last[1 + nq:1 + nq + nv]
            env.sim.forward()
            if door_side is not None:
                qpos_f, _ = _get_fridge_door_qpos(env, door_side)
                openness = float(np.clip(qpos_f / max(range_max, 1e-6), 0.0, 1.0))
            else:
                openness = 0.0

            result = _StateReplayResult(openness=openness, steps=int(len(sim_states)))
            results[name] = (mp4_path, result)
            print(f"  State replay {name}: ep{ep_num} openness={openness:.3f}, "
                  f"steps={len(sim_states)}")
        except Exception as e:
            print(f"  State replay {name}: FAILED — {e}")
            results[name] = (None, None)
        finally:
            if writer is not None:
                writer.close()
            if env is not None:
                env.close()

    return results


@dataclass
class _WBIKReplayResult:
    """Result for WBIK replay videos (duck-types PDExecutionResult).

    `openness` is the door this subtask controls, so the explorer and metric
    cards read it the same way they read the PD lanes.
    """
    openness: float
    steps: int
    left_openness: float
    right_openness: float
    track_err_mean: float
    native_length: int


def simulate_wbik_videos(gen_data, data_path, video_dir, video_prefix="wbik_",
                         order=None):
    """Record WHOLE_BODY_IK replay videos at each row's NATIVE timescale.

    A fourth lane alongside simulate_videos (generated + PD), simulate_gt_videos
    (GT anchor + PD) and simulate_state_replay_videos (qpos injection). This one
    replays the GENERATED trajectory through the WBIK controller, which tracks
    absolute world EE poses via robosuite's composite IK instead of OSC.

    THE TIMESCALE IS NOT OPTIONAL. `record_trajectory_with_wbik` issues one
    env.step per trajectory element -- there is no `steps_per_waypoint`
    multiplier like the PD recorder's 10 -- so replaying a T=50 row gives the
    controller 50 sim steps to open a fridge and it never reaches the handle
    (measured: 0.000 openness at every z0 quantile, ~14.5 cm tracking lag).
    Each row is therefore resampled back to the native prefix length recovered
    from its source episode, which restores ~7-13 mm/step and ~3 cm lag.

    RoboCasa fridge only; returns {} for any other task, mirroring
    simulate_state_replay_videos.

    Returns:
        dict mapping name -> (mp4_path, _WBIKReplayResult).
    """
    from quantification_mit.envs.registry import TASK_CONFIGS, get_task_config

    task_name, npz_meta = _load_npz_meta(data_path)
    task_cfg = get_task_config(task_name) if task_name in TASK_CONFIGS else {}
    if task_cfg.get("env_type") != "robocasa":
        return {}

    basename = os.path.basename(data_path).lower()
    if "fridge" not in basename:
        return {}
    if "_right_" in basename or "fridge_right" in basename:
        door_side = "right"
    elif "_left_" in basename or "fridge_left" in basename:
        door_side = "left"
    else:
        print("  [wbik] cannot resolve door_side from filename — skipping")
        return {}

    (_, meta_seed, _, _, _, meta_ep_index, meta_demo_dir) = npz_meta
    if meta_ep_index is None:
        print("  [wbik] meta_ep_index missing from NPZ — skipping")
        return {}

    from quantification_mit.envs.robocasa.fridge_demo import (
        DEFAULT_DEMO_DIR, load_demo_episode, native_prefix_length,
        read_door_order)
    # scene/doors, not learned_tracker/wbik_kitchen_static_sweep: the former is
    # deleted in the WBIK-only cut and the latter is a diagnostic script that
    # happened to own the gripper site name.
    from quantification_mit.envs.robocasa.scene import reset_to_demo_xml_and_state
    from quantification_mit.envs.robocasa.doors import GRIP_SITE as SITE
    from quantification_mit.envs.robocasa.whole_body_ik import (
        _make_env_wbik, record_trajectory_with_wbik, to_wbik_targets)
    from scipy.spatial.transform import Rotation as Rot

    demo_dir = meta_demo_dir if meta_demo_dir is not None else DEFAULT_DEMO_DIR
    _npz = np.load(data_path, allow_pickle=True)
    openness = _npz["openness"]

    # FRAME. to_wbik_targets treats positions as world. Base-frame (V5) data must
    # be converted first, with each row's OWN episode base pose (yaw spans
    # -90..+90 deg across episodes), via the verified contracts.adapt conjugation
    # (same call as scratch/2026-08-01-wbik-composite/sweep/gen_grid_v.py).
    # NPZs without a `frame` key predate the field and are world-frame.
    data_frame = str(_npz["frame"]) if "frame" in _npz.files else "world"
    if data_frame == "base":
        from quantification_mit.contracts import (
            RotationAnchor, TrajectorySpec, adapt)
        _BASE_SPEC = TrajectorySpec(frame="base_rel",
                                    rot_anchor=RotationAnchor.RESET)
        _WORLD_SPEC = TrajectorySpec(frame="world_abs",
                                     rot_anchor=RotationAnchor.RESET)
        # .get-style lookup: a base-frame NPZ without a stored base pose must fail
        # per target inside the try below (recorded as (None, None)), not abort the lane.
        base_pos_rows = _npz["base_pos"] if "base_pos" in _npz.files else None
        base_quat_rows = (_npz["base_quat_xyzw"] if "base_quat_xyzw" in _npz.files
                          else None)
    elif data_frame != "world":
        raise ValueError(f"[wbik] unsupported data frame {data_frame!r} in "
                         f"{data_path}; only 'world' and 'base' are handled")
    print(f"  [wbik] data frame = {data_frame}")

    # Read the subtask ordering from the data. Guessing it does not raise -- it
    # silently returns wrong lengths (order='rl' on an L→R set collapsed all nine
    # quantiles to the length floor). Only fall back if the caller pinned it.
    if order is None:
        order = read_door_order(data_path)
    print(f"  [wbik] door_side={door_side}, door_order={order}")

    os.makedirs(video_dir, exist_ok=True)
    targets = gen_data["targets"]
    Xg = gen_data["Xg"]
    idx_anchor = gen_data["idx_anchor"]

    results = {}
    for name in targets:
        anchor_idx = int(idx_anchor[name])
        ep = int(meta_ep_index[anchor_idx])
        y = float(openness[anchor_idx])
        traj_raw = pick_representative_traj(np.asarray(Xg[name]))
        mp4_path = os.path.join(video_dir, f"{video_prefix}{name}.mp4")

        try:
            if data_frame == "base":
                if base_pos_rows is None or base_quat_rows is None:
                    raise KeyError("base-frame NPZ has no base_pos/base_quat_xyzw")
                traj_raw, _ = adapt(
                    traj_raw, _BASE_SPEC, _WORLD_SPEC,
                    base_pose=(base_pos_rows[anchor_idx], base_quat_rows[anchor_idx]))
            episode = load_demo_episode(ep, demo_dir)
            n_steps = native_prefix_length(episode, y, door_side, order=order)

            # R_home must come from the SAME reset the replay performs.
            env = _make_env_wbik(horizon=200, seed=0)
            try:
                reset_to_demo_xml_and_state(
                    env, episode.xml, episode.states[0], ep_meta=episode.ep_meta)
                m, dd = env.sim.model, env.sim.data
                R_home = Rot.from_matrix(
                    dd.site_xmat[m.site_name2id(SITE)].reshape(3, 3))
            finally:
                env.close()

            eef_targets = to_wbik_targets(traj_raw, R_home, n_steps=n_steps)

            res = record_trajectory_with_wbik(
                eef_targets, mp4_path,
                demo_dir=demo_dir, ep_index=ep,
                demo_xml=episode.xml, state0=episode.states[0],
                ep_meta=episode.ep_meta,
                disable_nullspace=True, record_video=True, verbose=False)

            achieved = (res.right_openness if door_side == "right"
                        else res.left_openness)
            results[name] = (mp4_path, _WBIKReplayResult(
                openness=achieved, steps=res.steps,
                left_openness=res.left_openness,
                right_openness=res.right_openness,
                track_err_mean=res.track_err_mean,
                native_length=n_steps))
            print(f"  WBIK {name}: ep{ep} label={y:.3f} -> achieved="
                  f"{achieved:.3f}  (50 -> {n_steps} steps, "
                  f"track_err {100*res.track_err_mean:.2f} cm)")
        except Exception as e:
            print(f"  WBIK {name}: FAILED — {e}")
            results[name] = (None, None)

    return results


def simulate_composite_videos(
    gen_data_a: dict,
    gen_data_b: dict,
    data_path_a: str,
    data_path_b: str,
    video_dir: str,
    video_prefix: str = "composite_",
    target_names_a: Optional[list] = None,
    target_names_b: Optional[list] = None,
) -> dict:
    """Record composite videos for ALL combinations of z0_a x z0_b.

    Generates a grid of videos: one per (target_a, target_b) combination.
    This enables a dual-slider explorer where each subtask scale is
    independently controllable.

    Args:
        gen_data_a: Generated data from subtask A model (e.g., open-composite).
        gen_data_b: Generated data from subtask B model (e.g., place-open).
        data_path_a: NPZ path for subtask A (used for task detection and metadata).
        data_path_b: NPZ path for subtask B (used for initial_item_pos).
        video_dir: Directory for saving MP4 videos.
        video_prefix: Prefix for video filenames.
        target_names_a: Which target names for subtask A (default: q10,q30,q50,q70,q90).
        target_names_b: Which target names for subtask B (default: q10,q30,q50,q70,q90).

    Returns:
        dict mapping (name_a, name_b) -> (mp4_path, (result_a, result_b)).
    """
    from quantification_mit.envs.registry import detect_task_from_npz
    from quantification_mit.envs.robosuite.video import (
        record_composite_trajectory_with_pd,
    )

    os.makedirs(video_dir, exist_ok=True)

    task_name_a = detect_task_from_npz(data_path_a)
    task_name_b = detect_task_from_npz(data_path_b)
    print(f"  Composite video grid: {task_name_a} x {task_name_b}")

    # Load mean initial_item_pos from place training data so the cube is
    # placed at the correct shelf position (inference from VAE-generated
    # trajectories puts it near the door instead of on the shelf).
    data_b = np.load(data_path_b, allow_pickle=True)
    if "initial_item_pos" in data_b:
        mean_item_pos = data_b["initial_item_pos"].mean(axis=0)
        print(f"  Using mean initial_item_pos from data: {mean_item_pos}")
    else:
        mean_item_pos = None

    default_subset = ["q10", "q30", "q50", "q70", "q90"]

    if target_names_a is None:
        target_names_a = [n for n in default_subset if n in gen_data_a["targets"]]
    if target_names_b is None:
        target_names_b = [n for n in default_subset if n in gen_data_b["targets"]]

    if not target_names_a or not target_names_b:
        print("  [WARN] No target names available for composite grid")
        return {}

    total = len(target_names_a) * len(target_names_b)
    print(f"  Recording {len(target_names_a)} x {len(target_names_b)} = {total} composite videos")

    results = {}
    count = 0
    for name_a in target_names_a:
        traj_a = pick_representative_traj(np.asarray(gen_data_a["Xg"][name_a]))
        for name_b in target_names_b:
            count += 1
            traj_b = pick_representative_traj(np.asarray(gen_data_b["Xg"][name_b]))

            fname = f"{video_prefix}{name_a}_{name_b}.mp4"
            mp4_path = os.path.join(video_dir, fname)

            try:
                result_a, result_b = record_composite_trajectory_with_pd(
                    traj_a, traj_b, mp4_path,
                    seed=0,
                    task_name_a=task_name_a,
                    task_name_b=task_name_b,
                    initial_item_pos_b=mean_item_pos,
                    fps=60,
                    verbose=False,
                )
                results[(name_a, name_b)] = (mp4_path, (result_a, result_b))
                print(f"  [{count}/{total}] {name_a}x{name_b}: "
                      f"open={result_a.openness:.3f} "
                      f"place={result_b.openness:.3f}")
            except Exception as e:
                print(f"  [{count}/{total}] {name_a}x{name_b}: FAILED — {e}")
                results[(name_a, name_b)] = (None, None)

    return results


def simulate_triple_composite_videos(
    gen_data_a: dict,
    gen_data_b: dict,
    gen_data_c: dict,
    data_path_a: str,
    data_path_b: str,
    data_path_c: str,
    video_dir: str,
    video_prefix: str = "triple_",
    target_names_a: Optional[list] = None,
    target_names_b: Optional[list] = None,
    target_names_c: Optional[list] = None,
) -> dict:
    """Record triple composite videos for ALL combinations of z0_a x z0_b x z0_c.

    Generates a 3D grid of videos: one per (target_a, target_b, target_c).
    This enables a triple-slider explorer.

    Args:
        gen_data_a/b/c: Generated data from each subtask model.
        data_path_a/b/c: NPZ paths for each subtask.
        video_dir: Directory for saving MP4 videos.
        video_prefix: Prefix for video filenames.
        target_names_a/b/c: Which target names to use (default: q10,q50,q90).

    Returns:
        dict mapping (name_a, name_b, name_c) -> (mp4_path, (result_a, result_b, result_c)).
    """
    from quantification_mit.envs.registry import detect_task_from_npz
    from quantification_mit.envs.robosuite.video import (
        record_triple_composite_trajectory_with_pd,
    )

    os.makedirs(video_dir, exist_ok=True)

    task_name_a = detect_task_from_npz(data_path_a)
    task_name_b = detect_task_from_npz(data_path_b)
    task_name_c = detect_task_from_npz(data_path_c)
    print(f"  Triple composite: {task_name_a} x {task_name_b} x {task_name_c}")

    # Load mean initial_item_pos from place training data
    data_b_npz = np.load(data_path_b, allow_pickle=True)
    mean_item_pos_b = (data_b_npz["initial_item_pos"].mean(axis=0)
                       if "initial_item_pos" in data_b_npz else None)
    data_c_npz = np.load(data_path_c, allow_pickle=True)
    mean_item_pos_c = (data_c_npz["initial_item_pos"].mean(axis=0)
                       if "initial_item_pos" in data_c_npz else None)

    # Use smaller default subset to keep video count manageable (3^3 = 27)
    default_subset = ["q10", "q50", "q90"]

    if target_names_a is None:
        target_names_a = [n for n in default_subset if n in gen_data_a["targets"]]
    if target_names_b is None:
        target_names_b = [n for n in default_subset if n in gen_data_b["targets"]]
    if target_names_c is None:
        target_names_c = [n for n in default_subset if n in gen_data_c["targets"]]

    if not target_names_a or not target_names_b or not target_names_c:
        print("  [WARN] No target names available for triple composite grid")
        return {}

    total = len(target_names_a) * len(target_names_b) * len(target_names_c)
    print(f"  Recording {len(target_names_a)} x {len(target_names_b)} x "
          f"{len(target_names_c)} = {total} triple composite videos")

    results = {}
    count = 0
    for name_a in target_names_a:
        traj_a = pick_representative_traj(np.asarray(gen_data_a["Xg"][name_a]))
        for name_b in target_names_b:
            traj_b = pick_representative_traj(np.asarray(gen_data_b["Xg"][name_b]))
            for name_c in target_names_c:
                count += 1
                traj_c = pick_representative_traj(np.asarray(gen_data_c["Xg"][name_c]))

                fname = f"{video_prefix}{name_a}_{name_b}_{name_c}.mp4"
                mp4_path = os.path.join(video_dir, fname)

                try:
                    result_a, result_b, result_c = record_triple_composite_trajectory_with_pd(
                        traj_a, traj_b, traj_c, mp4_path,
                        seed=0,
                        task_name_a=task_name_a,
                        task_name_b=task_name_b,
                        task_name_c=task_name_c,
                        initial_item_pos_b=mean_item_pos_b,
                        initial_item_pos_c=mean_item_pos_c,
                        fps=60,
                        verbose=False,
                    )
                    results[(name_a, name_b, name_c)] = (
                        mp4_path, (result_a, result_b, result_c)
                    )
                    print(f"  [{count}/{total}] {name_a}x{name_b}x{name_c}: "
                          f"door={result_a.openness:.3f} "
                          f"cubeA={result_b.openness:.3f} "
                          f"cubeB={result_c.openness:.3f}")
                except Exception as e:
                    print(f"  [{count}/{total}] {name_a}x{name_b}x{name_c}: FAILED — {e}")
                    results[(name_a, name_b, name_c)] = (None, None)

    return results
