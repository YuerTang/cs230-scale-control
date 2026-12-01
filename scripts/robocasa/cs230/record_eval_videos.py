"""Record short WBIK simulation videos of selected, already-evaluated ladder cases, and prove each video is
the same physical replay that was scored. Never touches the unseen-test door; never re-runs the full ladder.

    python scripts/robocasa/cs230/record_eval_videos.py --run v5_synthetic_v1

Inputs:
  eval/<run>/video_cases.json        {name: [split, case key]}  (chosen by fixed rules from the stored jsonl)
  eval/<run>/videos/jobs_<split>.json  exact jobs rebuilt by `eval_ladder.py --emit-jobs` from the epoch-5600
                                       checkpoint (row, frame, n_steps, target)
  eval/<run>/cache/<split>/<key>.json  the stored evaluated result (+ its cache key)
Per case, three replays of the same job:
  B  eval_ladder._replay(job)                 -- the evaluator's own code path, no rendering
  D  mirror of opener.replay_targets, no render, full per-step series S
  A  same mirror, rendering one agent-view frame after every env.step (read-only), full series S
Gates (any failure -> exit 1, nothing written to the page):
  * job sha256 == stored job sha; checkpoint / dataset / split-manifest sha256 == stored cache key
  * B == stored result on every field except runtime_s (achieved, failure + reason (contact-loss step),
    handle_kept, track error, strided openness / grip-site path / commanded path)
  * D's derived strided series == B (so the mirror is the evaluator's replay)
  * A's full series == D's full series, bit for bit, for every key: openness, hinge angle, grip-site
    position + orientation, finger q, both finger-pad/handle contact flags, handle distance, arm-fridge
    contacts (so rendering did not perturb the physics, incl. the complete contact series)
Overlay per frame: door + split, lane, requested o*, openness now, final scored openness, handle-contact
state (not yet grasped / held, pads touching / LOST > 4 cm), success or failure, step and sim time.
Output: eval/<run>/videos/<name>.mp4 (H.264, yuv420p, faststart), <name>_poster.jpg, videos.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402

W, H, BAR = 448, 336, 96          # rendered image, + text bar below (frame 448 x 432)
FPS, STRIDE = 15, 2               # every 2nd 20 Hz control step at 15 fps = 1.5x real time
CAM = "robot0_agentview_center"


def mirror_replay(cfg, door, targets_world, render):
    """Line-for-line mirror of opener.replay_targets, but with a read-only frame grab after every step."""
    import time

    from scipy.spatial.transform import Rotation as R

    from quantification_mit.envs.robocasa.cs230 import opener as OP
    t0 = time.time()
    env = OP.make_env(cfg, door, render=render)
    try:
        g = OP.reset_pinned(cfg, env)
        sched = [("replay", t[:3], R.from_rotvec(t[3:6]), float(np.sign(t[6]) if abs(t[6]) > 0.01 else -1.0), None)
                 for t in targets_world]
        last = sched[-1]
        sched += [("settle", last[1], last[2], last[3], None)] * int(cfg["settle_steps"])
        snapper = (lambda env_, g_: env_.sim.render(camera_name=CAM, height=H, width=W)[::-1].copy()) if render else None
        S, ev = OP.execute(cfg, env, g, sched, grasp_check=False, t_start=t0, snapper=snapper,
                           snap_steps=set(range(len(sched))) if render else ())
        return S, ev, g
    finally:
        env.close()


def stored_format(cfg, S, ev, g, job):
    """The same derivations eval_ladder._replay applies to S."""
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    failure, reason, last, kept, _ = OP.classify(cfg, S, ev, job["target"], lane="replay")
    o_t = S["openness"]
    stride = max(1, len(o_t) // 150)
    hinge, _ = OP.to_frames(g, S["act_pos"])
    hcmd, _ = OP.to_frames(g, S["cmd_pos"])
    err = np.linalg.norm(S["cmd_pos"] - S["act_pos"], axis=1)
    return dict(achieved=float(o_t[-1]), failure=failure, reason=reason, handle_kept=kept,
                track_err_cm=float(100 * err[: job["n_steps"]].mean()), t_stride=stride,
                openness_t=np.round(o_t[::stride], 4).tolist(), traj_hinge=np.round(hinge[::stride], 4).tolist(),
                cmd_hinge=np.round(hcmd[::stride], 4).tolist())


def font(sz, bold=False):
    from PIL import ImageFont
    for p in (f"/usr/share/fonts/truetype/dejavu/DejaVuSansMono{'-Bold' if bold else ''}.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def overlay(img, i, S, ev, meta, cfg):
    from PIL import Image, ImageDraw
    f1, f2, fb = font(12), font(11), font(13, True)
    fr = Image.new("RGB", (W, H + BAR), (18, 21, 21))
    fr.paste(Image.fromarray(img), (0, 0))
    dr = ImageDraw.Draw(fr)
    # top-left tag on the image
    tag = f"{meta['door_short']} · {meta['split_label']} · lane {meta['lane']}"
    tw = dr.textlength(tag, font=fb)
    dr.rectangle([0, 0, tw + 12, 20], fill=(18, 21, 21))
    dr.text((6, 3), tag, font=fb, fill=(238, 240, 239))
    o = float(S["openness"][i])
    fin = meta["achieved"]
    lost_dist = cfg["contact_lost_dist_m"]
    hd = float(S["handle_dist"][i])
    pads = int(S["finger1_contact"][i]) + int(S["finger2_contact"][i])
    fg = ev["first_grasp_step"]
    if fg is None or i < fg:
        cst, ccol = "not yet grasped", (190, 196, 195)
    elif ev["lost_step"] is not None and i >= ev["lost_step"]:
        cst, ccol = f"LOST ({100 * hd:.1f} cm from bar > {100 * lost_dist:.0f} cm)", (239, 122, 122)
    else:
        cst, ccol = f"held ({pads}/2 pads, {100 * hd:.1f} cm from bar)", (63, 194, 63)
    phase = S["phase"][i]
    y0 = H + 6
    dr.text((8, y0), f"requested {meta['requested']:.2f} | now {o:.3f} | final {fin:.3f}",
            font=f1, fill=(238, 240, 239))
    dr.text((8, y0 + 17), f"handle: {cst}", font=f1, fill=ccol)
    res = "SUCCESS" if meta["failure"] is None else f"FAILURE: {meta['failure']}"
    rcol = (63, 194, 63) if meta["failure"] is None else (239, 122, 122)
    dr.text((8, y0 + 34), f"scored result: {res}", font=f1, fill=rcol)
    dr.text((8, y0 + 51), f"step {i + 1}/{len(S['phase'])}  t={(i + 1) / cfg['controller']['control_freq']:.2f} s  "
            f"phase {phase}{'  (40-step hold)' if phase == 'settle' else ''}", font=f2, fill=(190, 196, 195))
    # openness bar: 0..1, requested marker + tolerance band
    bx0, bx1, by = 8, W - 8, H + BAR - 12
    X = lambda v: bx0 + (bx1 - bx0) * min(1.0, max(0.0, v))
    tol = cfg["success_tol"]
    dr.rectangle([X(meta["requested"] - tol), by - 4, X(meta["requested"] + tol), by + 4], fill=(60, 70, 70))
    dr.rectangle([bx0, by - 1, bx1, by + 1], fill=(90, 98, 98))
    dr.rectangle([bx0, by - 3, X(o), by + 3], fill=(57, 135, 229))
    dr.line([X(meta["requested"]), by - 7, X(meta["requested"]), by + 7], fill=(217, 166, 90), width=2)
    return np.asarray(fr)


def encode(frames, path, ffmpeg):
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p",
           "-profile:v", "main", "-movflags", "+faststart", "-an", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0, path


def eq_series(a, b):
    bad = []
    for k in a:
        if k == "phase":
            if list(a[k]) != list(b[k]):
                bad.append(k)
        elif a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]):
            bad.append(k)
    return bad


def run_case(args):
    cfg_path, name, split, key, job, stored, out_dir, score_row = args
    from scipy.spatial.transform import Rotation as R

    import eval_ladder as EL
    from quantification_mit.envs.robocasa.cs230 import v5_adapter as V
    cfg = C.load(cfg_path)
    assert job["door"] not in cfg["_split"]["unseen_test"]
    # B: the evaluator's own replay function
    rB = EL._replay((cfg_path, job))
    skip = {"runtime_s", "_cache"}
    diffB = sorted(k for k in set(stored) | set(rB) if k not in skip and stored.get(k) != C.jsonable(rB).get(k))
    tg = V.row_to_world_targets(np.array(job["row"]), job["base_pos"], job["base_quat_xyzw"],
                                R.from_quat(job["R_home_quat_xyzw"]), job["n_steps"])
    S_D, ev_D, g_D = mirror_replay(cfg, job["door"], tg, render=False)
    dD = stored_format(cfg, S_D, ev_D, g_D, job)
    diffD = sorted(k for k in dD if C.jsonable(dD)[k] != C.jsonable(rB)[k])
    S_A, ev_A, g_A = mirror_replay(cfg, job["door"], tg, render=True)
    diffA = eq_series(S_A, S_D)
    evdiff = [k for k in ("first_grasp_step", "lost_step", "nan_step") if ev_A[k] != ev_D[k]]
    meta = dict(name=name, split=split, key=key, door=job["door"], door_short=C.short(job["door"]),
                split_label="unseen_val (case study)" if split == "unseen_val" else "test_seen",
                lane=job["lane"], requested=float(job["requested"]), achieved=float(stored["achieved"]),
                failure=stored["failure"], reason=stored["reason"], handle_kept=stored["handle_kept"],
                anchor_id=job.get("anchor_id"), ref_id=job["ref_id"], n_steps_total=len(S_A["phase"]),
                n_replay_steps=int(job["n_steps"]), first_grasp_step=ev_A["first_grasp_step"], lost_step=ev_A["lost_step"],
                track_err_cm=stored["track_err_cm"], z0=job.get("z0"))
    if score_row is not None:
        # anchor replays are target-independent and replayed once; the ladder scores the same replay against
        # every case that uses the anchor. Show it scored as the ladder scored it for this case.
        assert score_row["anchor_id"] == job["anchor_id"] and abs(score_row["achieved"] - stored["achieved"]) == 0
        meta.update(requested=float(score_row["requested"]), failure=score_row["failure"],
                    handle_kept=score_row["handle_kept"], scored_for_case=score_row["ref_id"],
                    reason=(f"anchor replay scored for {score_row['ref_id']}: achieved {stored['achieved']:.3f} vs "
                            f"requested {score_row['requested']:.3f} (the ladder's stored anchor reason text refers "
                            f"to the first case that used this anchor)"))
    checks = dict(B_vs_stored_fields_differing=diffB, D_vs_B_fields_differing=diffD,
                  A_vs_D_series_differing=diffA, A_vs_D_events_differing=evdiff,
                  series_compared=sorted(k for k in S_A), n_steps_compared=len(S_A["phase"]))
    meta["checks"] = checks
    meta["verified"] = not (diffB or diffD or diffA or evdiff)
    if not meta["verified"]:
        return meta
    snaps = ev_A["snaps"]
    idx = sorted(i for i in snaps if i >= 0)
    keep = idx[::STRIDE]
    if keep[-1] != idx[-1]:
        keep.append(idx[-1])
    frames = [overlay(snaps[i], i, S_A, ev_A, meta, cfg) for i in keep]
    frames += [frames[-1]] * FPS            # hold the final (scored) state for 1 s
    import imageio_ffmpeg
    mp4 = os.path.join(out_dir, f"{name}.mp4")
    encode(frames, mp4, imageio_ffmpeg.get_ffmpeg_exe())
    from PIL import Image
    Image.fromarray(frames[-1]).save(os.path.join(out_dir, f"{name}_poster.jpg"), quality=72)
    meta.update(mp4=f"{name}.mp4", poster=f"{name}_poster.jpg", mp4_bytes=os.path.getsize(mp4),
                n_frames=len(frames), fps=FPS, frame_size=[W, H + BAR], duration_s=len(frames) / FPS)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    os.chdir(REPO)
    import eval_ladder as EL
    cfg = C.load(a.config)
    ed = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    vd = os.path.join(ed, "videos")
    os.makedirs(vd, exist_ok=True)
    cases = json.load(open(os.path.join(ed, "video_cases.json")))
    jobs = {}
    for split in sorted({v[0] for v in cases.values()}):
        J = json.load(open(os.path.join(vd, f"jobs_{split}.json")))
        data_files = [os.path.join(cfg["v5"]["data_dir"], f"{cfg['version']}_{split}.npz"), cfg["split_manifest"],
                      os.path.join(cfg["paths"]["raw_dir"], f"manifest_{split}.jsonl")]
        ds = EL.sha256_json({os.path.basename(p): EL.sha256_file(p) for p in data_files if os.path.exists(p)})
        for k, v in J["jobs"].items():
            st = json.load(open(os.path.join(ed, "cache", split, f"{k}.json")))
            ck = st["_cache"]
            assert v["job_sha256"] == ck["job_sha256"] == EL.sha256_json(v["job"]), f"job hash mismatch {k}"
            assert J["ckpt_sha256"] == ck["checkpoint_sha256"], f"checkpoint hash mismatch {k}"
            assert ds == ck["dataset_sha256"], f"dataset/split-manifest hash mismatch {k}"
            jobs[(split, k)] = (v["job"], st)
    assert all((sp, k) in jobs for sp, k, *_ in cases.values())
    rows = {}

    def score_row(spec):
        if len(spec) < 3:
            return None
        sp, k, ref = spec
        rows.setdefault(sp, [json.loads(x) for x in open(os.path.join(ed, f"{sp}.jsonl"))])
        hit = [r for r in rows[sp] if r["lane"] == k.split("__")[0] and r["ref_id"] == ref]
        assert len(hit) == 1, (spec, len(hit))
        return hit[0]
    todo = [(a.config, n, spec[0], spec[1], *jobs[(spec[0], spec[1])], vd, score_row(spec)) for n, spec in cases.items()]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        out = list(ex.map(run_case, todo))
    ok = all(m["verified"] for m in out)
    for m in out:
        c = m["checks"]
        print(f"{m['name']:10s} {m['door_short']} {m['lane']:6s} o*={m['requested']:.2f} achieved {m['achieved']:.4f} "
              f"{m['failure'] or 'success':13s} verified={m['verified']} B-vs-stored {c['B_vs_stored_fields_differing']} "
              f"D-vs-B {c['D_vs_B_fields_differing']} A-vs-D {c['A_vs_D_series_differing']} {c['A_vs_D_events_differing']} "
              f"({c['n_steps_compared']} steps x {len(c['series_compared'])} series)"
              + (f" -> {m['mp4']} {m['mp4_bytes'] / 1e3:.0f} kB {m['duration_s']:.1f}s" if m.get("mp4") else ""))
    json.dump(C.jsonable(dict(cases=out, all_verified=ok, encoding=dict(codec="H.264 (libx264, crf 30, main, yuv420p)",
                                                                       fps=FPS, control_steps_per_frame=STRIDE,
                                                                       frame_size=[W, H + BAR], camera=CAM))),
              open(os.path.join(vd, "videos.json"), "w"), indent=1)
    if not ok:
        sys.exit("VERIFICATION FAILED: see videos.json; no page update")
    print("all verified; wrote", os.path.join(vd, "videos.json"))


if __name__ == "__main__":
    main()
