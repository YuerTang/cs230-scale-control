"""Render the synchronised anchor frames for every V5 row (re-executing the stored scripted rollout), and verify
each re-run reproduces the stored per-step series bit for bit. Never loads the unseen-test door.

    python scripts/robocasa/cs230/render_anchor_frames.py --splits train,val_seen,unseen_val --workers 12

Per V5 row (rollout with native row length L = row_end_step = meta_prefix_len):
  frame 0      = agent view at the pinned reset, before any action (scene / closed door)
  frames 1..50 = agent view after env.step n_k, n_k = round(k/49 * (L-1)), k = 0..49, i.e. the native step
                 nearest the k-th sample of the V5 row (rows are linear resamples on linspace(0,1,50) of S[:L])
Camera `robot0_agentview_center` (the repo's agent view), rendered 224x224 RGB, stored as JPEG (quality 90).
Output: <data_dir>/frames/<version>_<split>_frames.npz  {rollout_id[N], frames_jpeg[N,51] (bytes),
        native_len[N], frame_steps[N,50]} rows in the SAME order as <version>_<split>.npz, plus
        <data_dir>/frames/<version>_<split>_frames_verify.json (per-rollout exact-match result).
"""
import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402

CAM, SIZE, T = "robot0_agentview_center", 224, 50


def frame_steps(L):
    return np.round(np.linspace(0, 1, T) * (L - 1)).astype(int)


def job(args):
    cfg_path, split, rid, L = args
    from PIL import Image

    from quantification_mit.envs.robocasa.cs230 import opener as OP
    from quantification_mit.envs.robocasa.cs230 import records as REC
    cfg = C.load(cfg_path)
    stored = REC.load_rec(cfg["paths"]["raw_dir"], split, rid)
    assert stored["door"] not in cfg["_split"]["unseen_test"]
    assert int(stored["row_end_step"]) == L, (rid, stored["row_end_step"], L)
    S0 = REC.load_series(cfg["paths"]["raw_dir"], split, rid)
    steps = frame_steps(L)
    want = {-1} | set(int(s) for s in steps)
    rec, S = OP.run_scripted(cfg, stored["door"], stored["requested_openness"], stored["seed"],
                             snapper=lambda env, g: env.sim.render(camera_name=CAM, height=SIZE, width=SIZE)[::-1].copy(),
                             snap_steps=want)
    snaps = rec.pop("_snaps")
    bad = []
    for k, v in S0.items():
        a = S.get(k)
        if a is None or (k == "phase" and list(a) != list(v)) or (k != "phase" and (np.asarray(a).shape != np.asarray(v).shape
                                                                                    or not np.array_equal(np.asarray(a), np.asarray(v)))):
            bad.append(k)
    for k in ("achieved_openness", "failure", "handle_kept", "row_end_step", "first_grasp_step", "lost_step"):
        if rec.get(k) != stored.get(k):
            bad.append("rec:" + k)
    jpgs = []
    for s in [-1] + list(steps):
        b = io.BytesIO()
        Image.fromarray(snaps[int(s)]).save(b, format="JPEG", quality=90)
        jpgs.append(b.getvalue())
    return dict(rid=rid, door=stored["door"], ok=not bad, mismatched=bad, n_series=len(S0), n_steps=len(S0["phase"]),
                jpgs=jpgs, steps=steps.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default="train,val_seen,unseen_val")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows per split")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    vd = cfg["v5"]["data_dir"]
    od = os.path.join(vd, "frames")
    os.makedirs(od, exist_ok=True)
    for split in a.splits.split(","):
        assert split != "unseen_test"
        z = np.load(os.path.join(vd, f"{cfg['version']}_{split}.npz"), allow_pickle=True)
        rids = [str(r) for r in z["meta_rollout_id"]]
        Ls = [int(x) for x in z["meta_prefix_len"]]
        assert not (set(map(str, z["meta_door"])) & set(cfg["_split"]["unseen_test"]))
        n = a.limit or len(rids)
        t0 = time.time()
        out = {}
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(job, [(a.config, split, rids[i], Ls[i]) for i in range(n)], chunksize=2)):
                out[r["rid"]] = r
                if (i + 1) % 50 == 0 or i + 1 == n:
                    print(f"[{time.time() - t0:5.0f}s] {split} {i + 1}/{n} verified-ok {sum(v['ok'] for v in out.values())}",
                          flush=True)
        order = rids[:n]
        frames = np.empty((n, T + 1), dtype=object)
        for i, rid in enumerate(order):
            for j, b in enumerate(out[rid]["jpgs"]):
                frames[i, j] = b
        tag = f"{cfg['version']}_{split}{a.out_suffix}"
        np.savez(os.path.join(od, f"{tag}_frames.npz"), rollout_id=np.array(order), frames_jpeg=frames,
                 native_len=np.array(Ls[:n]), frame_steps=np.array([out[r]["steps"] for r in order]),
                 camera=CAM, size=SIZE)
        ver = dict(split=split, n=n, n_ok=sum(out[r]["ok"] for r in order), wall_s=time.time() - t0,
                   failures={r: out[r]["mismatched"] for r in order if not out[r]["ok"]},
                   n_series_compared=out[order[0]]["n_series"])
        json.dump(ver, open(os.path.join(od, f"{tag}_frames_verify.json"), "w"), indent=1)
        print(f"{split}: {ver['n_ok']}/{n} rollouts reproduced bit-for-bit "
              f"({ver['n_series_compared']} series each); {ver['wall_s']:.0f}s -> {od}/{tag}_frames.npz")
        if ver["n_ok"] != n:
            sys.exit(f"VERIFICATION FAILED in {split}: {list(ver['failures'].items())[:3]}")


if __name__ == "__main__":
    main()
