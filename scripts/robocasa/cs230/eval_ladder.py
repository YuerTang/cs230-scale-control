"""Three-step evaluation ladder on held-out scripted cases, all executed through the same WBIK lane.

    python scripts/robocasa/cs230/eval_ladder.py --split test_seen --ckpt <cs230 V5 .pt> --run <name>
    python scripts/robocasa/cs230/eval_ladder.py --split pilot --npz-tag pilot --lanes oracle --run pilot_oracle
    python scripts/robocasa/cs230/eval_ladder.py --split unseen_val --ckpt ... --run <name>
    (unseen_test only with --i-confirm-frozen and FROZEN.json)

Cases = the usable rows of <tag>_<split>.npz (scripted reference held the handle). Reference rollouts
that failed are counted in the dataset summary, not here.
  oracle : the reference V5 row (T=50)            -> native length -> WBIK -> +settle hold
  recon  : decode(mu(x_ref, c), c)                -> native length -> WBIK -> +settle hold
  gen    : anchor = same door, same replica index r (k = 10*target_index + r; NOT the same seed, so
           pull duration / profile / grasp offset differ from the evaluated case), requested o*
           nearest 0.5, excluding the evaluated row itself; z = mu(anchor) with ONLY z0 replaced by
           z0(o*); decode with the anchor's condition; replay at the ANCHOR's native length (fixed per
           anchor, so the length cannot leak o*) with the anchor's rotation reference.
           z0(o*) = median z0 of TRAIN rows (all train doors pooled, unweighted) whose achieved
           openness is within 0.05 of o*; widened to 0.10 then 0.20 until >= 3 rows, else the nearest
           row. The window and count used are written to <split>_calibration.json.
  anchor : decode(mu(anchor)) with z0 UNCHANGED, replayed once per anchor and scored against every
           case that uses that anchor: the no-steering baseline that gen must beat.
Gripper commands in recon/gen/anchor rows are the VAE's decoded channel 6, binarised by sign at replay.
Metric: achieved openness after the hold vs requested o*.  success = |o-o*| <= success_tol AND handle held.

Resumable cache (eval/<run>/cache/<split>/): every finished replay is written atomically (tmp + os.replace)
as one JSON file named <lane>__<rollout id> (anchor lane: the anchor's rollout id). Each file carries the
cache key {checkpoint sha256, dataset/split-manifest sha256, eval-config sha256, split, lane, rollout id}
plus the sha256 of the exact job it replayed. cache/<split>/KEY.json pins the three hashes; a restart with
any differing hash, or a cached file whose job hash differs from the job about to run, is refused (exit 2)
instead of mixed. Finished cases are skipped on restart. --no-cache runs the original in-memory path.
Memory guard: if MemAvailable drops below --min-avail-gb, pending replays are cancelled, workers are
terminated and the script exits 3 (finished cases stay cached). Peak memory is written to <split>_run.json.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
os.environ.setdefault("MUJOCO_GL", "egl")

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def load_model(ckpt, cfg, allow_pilot=False):
    import torch

    from quantification_mit.model import Conv1DBetaVAE
    meta_p = ckpt[:-3] + ".meta.json"
    if not os.path.exists(meta_p):
        sys.exit(f"no checkpoint sidecar {meta_p}: refusing (cannot prove the training data)")
    meta = json.load(open(meta_p))
    td = str(meta.get("train_data", ""))
    ok = os.path.abspath(td).startswith(os.path.abspath(cfg["v5"]["data_dir"]))
    if not ok or (os.path.basename(td).startswith("pilot") and not allow_pilot):
        sys.exit(f"checkpoint trained on {td!r}: not the cs230 training split: refusing (pilot ckpts need --allow-pilot-ckpt)")
    if list(meta.get("condition_keys") or []) != cfg["v5"]["condition_keys"]:
        sys.exit(f"checkpoint condition_keys {meta.get('condition_keys')} != {cfg['v5']['condition_keys']}")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = Conv1DBetaVAE(seq_len=meta["seq_len"], feature_dim=meta["feature_dim"], latent_dim=meta["latent_dim"],
                      beta=meta.get("beta", 4.0), condition_dim=meta["condition_dim"])
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    m.eval()
    return m, meta


class Codec:
    def __init__(self, m):
        import torch
        self.t = torch
        self.m = m
        self.fm, self.fs = m.feat_mean.numpy(), m.feat_std.numpy()
        self.cm, self.cs = m.cond_mean.numpy(), m.cond_std.numpy()

    def enc(self, X, Cc):
        with self.t.no_grad():
            mu, _ = self.m.encode(self.t.from_numpy(((X - self.fm) / self.fs).astype(np.float32)),
                                  self.t.from_numpy(((Cc - self.cm) / self.cs).astype(np.float32)))
        return mu.numpy()

    def dec(self, Z, Cc):
        with self.t.no_grad():
            x = self.m.decode(self.t.from_numpy(Z.astype(np.float32)),
                              self.t.from_numpy(((Cc - self.cm) / self.cs).astype(np.float32))).numpy()
        return x * self.fs + self.fm


def _replay(job):
    cfg_path, case = job
    from scipy.spatial.transform import Rotation as R

    from quantification_mit.envs.robocasa.cs230 import opener as OP
    from quantification_mit.envs.robocasa.cs230 import v5_adapter as V
    cfg = C.load(cfg_path)
    t0 = time.time()
    fail = dict({k: v for k, v in case.items() if k != "row"}, achieved=None, error=None, handle_kept=False,
                success=False, track_err_cm=None, openness_t=[], traj_hinge=[], cmd_hinge=[])
    try:
        tg = V.row_to_world_targets(np.array(case["row"]), case["base_pos"], case["base_quat_xyzw"],
                                    R.from_quat(case["R_home_quat_xyzw"]), case["n_steps"])
        S, ev, g = OP.replay_targets(cfg, case["door"], tg)
        if len(S["phase"]) == 0:
            return dict(fail, failure="ik_failure", reason="no step recorded (non-finite state at step 0)",
                        runtime_s=time.time() - t0)
        failure, reason, last, kept, _ = OP.classify(cfg, S, ev, case["target"], lane="replay")
    except Exception as e:  # noqa: BLE001
        return dict(fail, failure="unknown", reason=repr(e)[:300], runtime_s=time.time() - t0)
    o = float(S["openness"][-1])
    hinge, _ = OP.to_frames(g, S["act_pos"])
    hcmd, _ = OP.to_frames(g, S["cmd_pos"])
    stride = max(1, len(o_t := S["openness"]) // 150)
    err = np.linalg.norm(S["cmd_pos"] - S["act_pos"], axis=1)
    return dict({k: v for k, v in case.items() if k != "row"}, achieved=o, error=o - case["target"],
                handle_kept=kept, failure=failure, reason=reason, success=failure is None,
                track_err_cm=float(100 * err[: case["n_steps"]].mean()),
                openness_t=np.round(o_t[::stride], 4).tolist(), t_stride=stride,
                traj_hinge=np.round(hinge[::stride], 4).tolist(), cmd_hinge=np.round(hcmd[::stride], 4).tolist(),
                runtime_s=time.time() - t0)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_json(x):
    return hashlib.sha256(json.dumps(C.jsonable(x), sort_keys=True).encode()).hexdigest()


def case_key(j):
    return f"{j['lane']}__{j['anchor_id'] if j['lane'] == 'anchor' else j['ref_id']}"


def atomic_write_json(p, obj):
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(C.jsonable(obj), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _worker_env_fingerprint(cfg):
    """Versions + controller JSON that the replay worker loads but main() never sees."""
    import mujoco
    import robocasa
    import robosuite
    ctl = cfg.get("controller", {})
    name = ctl.get("config") or ctl.get("json") or ctl.get("name")
    hits = sorted(glob.glob(os.path.join(os.path.dirname(robosuite.__file__), "controllers", "config", "**",
                                         "default_pandaomron_whole_body_ik.json"), recursive=True))
    return dict(mujoco=mujoco.__version__, robosuite=getattr(robosuite, "__version__", None),
                robocasa=getattr(robocasa, "__version__", None), controller_cfg_name=name,
                controller_json={os.path.basename(h): sha256_file(h) for h in hits})


def mem_avail_gb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 2 ** 20
    return float("nan")


def tree_rss_gb():
    import psutil
    me = psutil.Process()
    tot = 0
    for p in [me] + me.children(recursive=True):
        try:
            tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot / 2 ** 30


def metrics(rows, tol, key="target"):
    """key='target': oracle/recon vs the reference's achieved openness, gen/anchor vs requested o*.
    key='requested': every lane vs the requested o*."""
    if not rows:
        return {}
    rows = [dict(r, target=r[key]) for r in rows]
    t = np.array([r["target"] for r in rows])
    a = np.array([r["achieved"] if r["achieved"] is not None else np.nan for r in rows])
    ok = np.isfinite(a)
    e = a[ok] - t[ok]
    kept = np.array([bool(r.get("handle_kept")) for r in rows])
    succ = np.array([bool(r.get("handle_kept")) and r["achieved"] is not None and abs(r["achieved"] - r["target"]) <= tol
                     for r in rows])
    fc = defaultdict(int)
    for r in rows:
        fc[r["failure"] or "none"] += 1
    pear = float(np.corrcoef(t[ok], a[ok])[0, 1]) if ok.sum() > 2 and np.std(a[ok]) > 0 and np.std(t[ok]) > 0 else None
    if not ok.any():
        return dict(n=len(rows), n_with_outcome=0, mae=None, bias=None, success_rate=float(succ.mean()),
                    pearson=None, not_held_rate=float(1 - kept.mean()), failures=dict(fc))
    return dict(n=len(rows), n_with_outcome=int(ok.sum()), mae=float(np.abs(e).mean()), bias=float(e.mean()), success_rate=float(succ.mean()),
                pearson=pear, not_held_rate=float(1 - kept.mean()), failures=dict(fc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--split", required=True, choices=["pilot", "val_seen", "test_seen", "unseen_val", "unseen_test"])
    ap.add_argument("--npz-tag", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--lanes", default="oracle,recon,gen")
    ap.add_argument("--run", required=True)
    ap.add_argument("--door", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--i-confirm-frozen", action="store_true")
    ap.add_argument("--allow-pilot-ckpt", action="store_true", help="only for code smoke tests")
    ap.add_argument("--no-cache", action="store_true", help="original in-memory path (no resume)")
    ap.add_argument("--min-avail-gb", type=float, default=6.0, help="stop cleanly below this MemAvailable")
    ap.add_argument("--stop-after", type=int, default=None, help="test hook: exit 4 after N new replays")
    ap.add_argument("--emit-jobs", default=None, help="write the jobs (incl. row) whose case key is in "
                    "--emit-keys to this JSON, with their job sha256, and exit without replaying anything")
    ap.add_argument("--emit-keys", default="", help="comma-separated case keys <lane>__<rollout id>")
    a = ap.parse_args()
    cfg = C.load(a.config)
    od = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    if a.split == "unseen_test":
        fz = os.path.join(cfg["paths"]["out_dir"], "FROZEN.json")
        if not (a.i_confirm_frozen and os.path.exists(fz)):
            sys.exit("refusing unseen_test before freeze")
        import hashlib
        F = json.load(open(fz))
        if not a.ckpt or hashlib.sha1(open(a.ckpt, "rb").read()).hexdigest() != F["checkpoint_sha1"]:
            sys.exit(f"--ckpt does not match the frozen checkpoint {F['checkpoint']}")
    lanes = a.lanes.split(",")
    tag = a.npz_tag or cfg["version"]
    z = np.load(os.path.join(cfg["v5"]["data_dir"], f"{tag}_{a.split}.npz"), allow_pickle=True)
    idx = np.arange(len(z["openness"]))
    if a.door:
        idx = idx[np.isin(z["meta_door"], a.door.split(","))]
    if a.seed is not None:
        idx = idx[z["meta_seed"][idx] == a.seed]
    if a.max_cases:
        idx = idx[: a.max_cases]
    need_model = any(l in lanes for l in ("recon", "gen"))
    print(f"split {a.split}: {len(idx)} reference cases x lanes {lanes} = {len(idx) * len(lanes)} WBIK replays -> {od}")
    if a.dry_run:
        return
    if need_model and not a.ckpt:
        sys.exit("--ckpt required for recon/gen")
    X = z["trajectories"].astype(np.float64)
    Cc = z["right_handle_pos_base"].astype(np.float64)
    req = z["requested_openness"].astype(float)
    common = lambda i: dict(door=str(z["meta_door"][i]), ref_id=str(z["meta_rollout_id"][i]),
                            seed=int(z["meta_seed"][i]), target=float(req[i]), requested=float(req[i]),
                            ref_achieved=float(z["openness"][i]), base_pos=z["base_pos"][i].tolist(),
                            base_quat_xyzw=z["base_quat_xyzw"][i].tolist(),
                            R_home_quat_xyzw=z["R_home_quat_xyzw"][i].tolist())
    jobs = []
    if need_model:
        m, meta = load_model(a.ckpt, cfg, allow_pilot=a.allow_pilot_ckpt)
        codec = Codec(m)
        tr = np.load(meta["train_data"], allow_pickle=True)
        mu_tr = np.concatenate([codec.enc(tr["trajectories"][i:i + 512].astype(np.float64),
                                          tr["right_handle_pos_base"][i:i + 512].astype(np.float64))
                                for i in range(0, len(tr["openness"]), 512)])
        y_tr = tr["openness"].astype(float)

        def z0_for(t):
            for w in (0.05, 0.10, 0.20):
                sel = np.abs(y_tr - t) <= w
                if sel.sum() >= 3:
                    return float(np.median(mu_tr[sel, 0])), w, int(sel.sum())
            return float(mu_tr[np.argmin(np.abs(y_tr - t)), 0]), None, 1
        mu = codec.enc(X, Cc)
        calib = {f"{t:.2f}": z0_for(t) for t in sorted(set(np.round(req, 2)))}
        os.makedirs(od, exist_ok=True)
        json.dump(dict(ckpt=a.ckpt, train_data=meta["train_data"], z0_calibration=calib,
                       train_z0_pearson=float(np.corrcoef(mu_tr[:, 0], y_tr)[0, 1])), open(os.path.join(od, f"{a.split}_calibration.json"), "w"), indent=1)
    anchor_jobs, anchor_cases = {}, {}
    for i in idx:
        base = common(i)
        # oracle / recon reproduce ONE reference rollout: score them against what that reference
        # achieved (target), keeping the requested o* in `requested`. gen / anchor: target = o*.
        rbase = dict(base, target=float(z["openness"][i]))
        if "oracle" in lanes:
            jobs.append(dict(rbase, lane="oracle", row=X[i].tolist(), n_steps=int(z["meta_prefix_len"][i])))
        if "recon" in lanes:
            jobs.append(dict(rbase, lane="recon", row=codec.dec(mu[i:i + 1], Cc[i:i + 1])[0].tolist(),
                             n_steps=int(z["meta_prefix_len"][i]), z0=float(mu[i, 0])))
        if "gen" in lanes or "anchor" in lanes:
            same = np.where((z["meta_door"] == z["meta_door"][i]))[0]
            rep = lambda j: str(z["meta_rollout_id"][j]).split("-k")[1][:4]
            same_rep = [j for j in same if int(rep(j)) % 10 == int(rep(i)) % 10 and j != i] or \
                [j for j in same if j != i] or list(same)
            anc = min(same_rep, key=lambda j: (abs(req[j] - 0.5), j))
            anc_frame = dict(base_pos=z["base_pos"][anc].tolist(), base_quat_xyzw=z["base_quat_xyzw"][anc].tolist(),
                             R_home_quat_xyzw=z["R_home_quat_xyzw"][anc].tolist(),
                             n_steps=int(z["meta_prefix_len"][anc]), anchor_id=str(z["meta_rollout_id"][anc]))
        if "gen" in lanes:
            zz = mu[anc:anc + 1].copy()
            z0v, w, nsel = z0_for(float(req[i]))
            zz[0, 0] = z0v
            jobs.append(dict(base, **anc_frame, lane="gen", row=codec.dec(zz, Cc[anc:anc + 1])[0].tolist(),
                             z0=z0v, z0_window=w, z0_n=nsel))
        if "anchor" in lanes:
            anchor_cases.setdefault(anc_frame["anchor_id"], []).append(base)
            if anc_frame["anchor_id"] not in anchor_jobs:
                anchor_jobs[anc_frame["anchor_id"]] = dict(base, **anc_frame, lane="anchor",
                                                           row=codec.dec(mu[anc:anc + 1], Cc[anc:anc + 1])[0].tolist(),
                                                           z0=float(mu[anc, 0]))
    # gen must not inherit the scripted reference's survivorship: also generate for grid cases whose
    # scripted reference was NOT usable (gen never uses the reference row, only its door + o*).
    if "gen" in lanes:
        from quantification_mit.envs.robocasa.cs230 import records as REC
        in_npz = set(map(str, z["meta_rollout_id"]))
        for m_ in REC.read_manifest(cfg["paths"]["raw_dir"], a.split):
            if m_["rollout_id"] in in_npz or m_["status"] != "done" or (a.door and m_["door"] not in a.door.split(",")):
                continue
            same = [j for j in np.where(z["meta_door"] == m_["door"])[0]
                    if int(str(z["meta_rollout_id"][j]).split("-k")[1][:4]) % 10 == m_["k"] % 10] or \
                list(np.where(z["meta_door"] == m_["door"])[0])
            if not same:
                continue
            anc = min(same, key=lambda j: (abs(req[j] - 0.5), j))
            zz = mu[anc:anc + 1].copy()
            z0v, w, nsel = z0_for(float(m_["requested_openness"]))
            zz[0, 0] = z0v
            jobs.append(dict(door=m_["door"], ref_id=m_["rollout_id"], seed=int(m_["seed"]),
                             target=float(m_["requested_openness"]), requested=float(m_["requested_openness"]),
                             ref_achieved=m_.get("achieved_openness"), ref_failure=m_.get("failure"),
                             base_pos=z["base_pos"][anc].tolist(), base_quat_xyzw=z["base_quat_xyzw"][anc].tolist(),
                             R_home_quat_xyzw=z["R_home_quat_xyzw"][anc].tolist(), n_steps=int(z["meta_prefix_len"][anc]),
                             anchor_id=str(z["meta_rollout_id"][anc]), lane="gen",
                             row=codec.dec(zz, Cc[anc:anc + 1])[0].tolist(), z0=z0v, z0_window=w, z0_n=nsel))
    jobs += list(anchor_jobs.values())
    if a.emit_jobs:
        want = [k for k in a.emit_keys.split(",") if k]
        sel = {case_key(j): j for j in jobs if case_key(j) in want}
        missing = sorted(set(want) - set(sel))
        if missing:
            sys.exit(f"--emit-keys not among this invocation's jobs: {missing}")
        os.makedirs(os.path.dirname(os.path.abspath(a.emit_jobs)), exist_ok=True)
        json.dump(C.jsonable(dict(split=a.split, ckpt=a.ckpt, ckpt_sha256=sha256_file(a.ckpt) if a.ckpt else None,
                                  jobs={k: dict(job=j, job_sha256=sha256_json(j)) for k, j in sel.items()})),
                  open(a.emit_jobs, "w"))
        print(f"emitted {len(sel)} jobs -> {a.emit_jobs} (no replay run)")
        return
    # keep every executed row (oracle / decoded) so any case can be re-rendered and checked later
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, f"{a.split}_rows.npz"),
                        **{f"{j['lane']}|{j['anchor_id'] if j['lane'] == 'anchor' else j['ref_id']}": np.asarray(j["row"], np.float32)
                           for j in jobs})
    workers = a.workers or cfg["generation"]["workers"]
    os.makedirs(od, exist_ok=True)
    outp = os.path.join(od, f"{a.split}.jsonl")
    keys = [case_key(j) for j in jobs]
    assert len(set(keys)) == len(keys), [k for k, c in Counter(keys).items() if c > 1][:5]
    job_sha = {k: sha256_json(j) for k, j in zip(keys, jobs)}
    lane_tot = Counter(j["lane"] for j in jobs)
    results, n_reused = {}, 0
    cdir = None
    if not a.no_cache:
        # ---- cache key: refuse to mix anything produced under different inputs
        from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: F401
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../src/quantification_mit/envs/robocasa/cs230")
        data_files = [os.path.join(cfg["v5"]["data_dir"], f"{tag}_{a.split}.npz"), cfg["split_manifest"],
                      os.path.join(cfg["paths"]["raw_dir"], f"manifest_{a.split}.jsonl")]
        ckey = dict(
            checkpoint_sha256=sha256_file(a.ckpt) if a.ckpt else None,
            dataset_sha256=sha256_json({os.path.basename(p): sha256_file(p) for p in data_files if os.path.exists(p)}),
            eval_config_sha256=sha256_json(dict(
                cfg={k: v for k, v in cfg.items() if not k.startswith("_")}, split_manifest=cfg["_split"],
                code={os.path.relpath(p, os.path.join(src, "../../../..")): sha256_file(p) for p in
                      [os.path.join(src, f) for f in ("opener.py", "v5_adapter.py", "config.py")]
                      + [os.path.join(src, "..", f) for f in ("whole_body_ik.py", "scene.py", "doors.py")]
                      + [os.path.join(src, "../../../contracts.py"), os.path.abspath(__file__)]},
                worker_env=_worker_env_fingerprint(cfg))),
            split=a.split)
        cdir = os.path.join(od, "cache", a.split)
        os.makedirs(cdir, exist_ok=True)
        import fcntl
        lock_f = open(os.path.join(cdir, "LOCK"), "w")
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)   # released by the OS if the process dies
        except BlockingIOError:
            sys.exit(f"REFUSING: another eval_ladder process holds {cdir}/LOCK")
        kp = os.path.join(cdir, "KEY.json")
        if os.path.exists(kp):
            old = json.load(open(kp))
            diff = [k for k in ckey if old.get(k) != ckey[k]]
            if diff:
                sys.exit(f"REFUSING: cache {cdir} was built with different {diff}; move it aside or use a new --run")
        else:
            atomic_write_json(kp, ckey)
        for t in glob.glob(os.path.join(cdir, "*.tmp.*")):
            os.remove(t)   # torn writes from a killed run (never renamed into place)
        for p in glob.glob(os.path.join(cdir, "*.json")):
            if p == kp or os.path.basename(p) == "LOCK":
                continue
            r = json.load(open(p))
            k = os.path.basename(p)[:-5]
            if k not in job_sha:
                continue   # case outside this invocation's subset (e.g. --door / --max-cases)
            ck = r.get("_cache", {})
            bad = [f for f in ("checkpoint_sha256", "dataset_sha256", "eval_config_sha256", "split") if ck.get(f) != ckey[f]]
            if bad or ck.get("lane") != r["lane"] or ck.get("case") != k:
                sys.exit(f"REFUSING: cached {p} has mismatched key fields {bad or ['lane/case']}")
            if ck.get("job_sha256") != job_sha[k]:
                sys.exit(f"REFUSING: cached {p} was produced from a different job (row/frame/target) than the current one")
            results[k] = r
        n_reused = len(results)
    todo = [(k, j) for k, j in zip(keys, jobs) if k not in results]
    lane_done = Counter(results[k]["lane"] for k in results)
    print(f"cache: {n_reused} reused, {len(todo)} to compute; " +
          ", ".join(f"{l} {lane_done[l]}/{lane_tot[l]}" for l in lane_tot), flush=True)
    t0 = time.time()
    peak = dict(min_mem_avail_gb=mem_avail_gb(), max_tree_rss_gb=tree_rss_gb())
    stop_reason, n_new = None, 0
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        fut2key = {ex.submit(_replay, (a.config, j)): k for k, j in todo}
        pending = set(fut2key)
        last_prog = time.time()
        while pending and stop_reason is None:
            done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
            av, rss = mem_avail_gb(), tree_rss_gb()
            peak["min_mem_avail_gb"] = min(peak["min_mem_avail_gb"], av)
            peak["max_tree_rss_gb"] = max(peak["max_tree_rss_gb"], rss)
            for f in done:
                k = fut2key[f]
                r = f.result()
                if cdir:
                    r["_cache"] = dict(ckey, lane=r["lane"], case=k, job_sha256=job_sha[k])
                    atomic_write_json(os.path.join(cdir, k + ".json"), r)
                results[k] = r
                lane_done[r["lane"]] += 1
                n_new += 1
                print(f"[{time.time() - t0:5.0f}s {len(results)}/{len(jobs)}] {a.split} {r['lane']:6s} {r['ref_id']} "
                      f"o*={r['target']:.2f} -> {r['achieved'] if r['achieved'] is None else round(r['achieved'], 3)} "
                      f"{r['failure']}", flush=True)
                if a.stop_after and n_new >= a.stop_after:
                    stop_reason = f"--stop-after {a.stop_after}"
            if not a.no_cache and av < a.min_avail_gb and pending:
                stop_reason = f"MemAvailable {av:.1f} GB < {a.min_avail_gb} GB"
            if time.time() - last_prog > 60 or not pending:
                last_prog = time.time()
                print(f"PROGRESS {a.split} [{time.time() - t0:.0f}s] " + ", ".join(
                    f"{l} {lane_done[l]}/{lane_tot[l]}" for l in lane_tot) +
                    f" | mem avail {av:.1f} GB (min {peak['min_mem_avail_gb']:.1f}), tree RSS {rss:.1f} GB "
                    f"(max {peak['max_tree_rss_gb']:.1f})", flush=True)
    finally:
        if stop_reason:
            for f in fut2key:
                f.cancel()
            for p in list((ex._processes or {}).values()):
                p.terminate()
        ex.shutdown(wait=True, cancel_futures=True)
    run_info = dict(split=a.split, n_jobs=len(jobs), n_reused=n_reused, n_new=n_new, workers=workers,
                    wall_s=time.time() - t0, stop_reason=stop_reason, per_lane=dict(lane_tot),
                    cache_key=None if a.no_cache else ckey, **peak)
    atomic_write_json(os.path.join(od, f"{a.split}_run.json"), run_info)
    if stop_reason:
        print(f"STOPPED CLEANLY: {stop_reason}; {len(results)}/{len(jobs)} cases persisted in {cdir}", flush=True)
        sys.exit(3 if stop_reason.startswith("MemAvailable") else 4)
    results = [dict({k_: v for k_, v in results[k].items() if k_ != "_cache"}) for k in keys]
    # broadcast each anchor replay to every case that uses that anchor (scored vs that case's target)
    for r in [r for r in results if r["lane"] == "anchor"]:
        results.remove(r)
        for b in anchor_cases[r["anchor_id"]]:
            rr = dict(r, **{k: b[k] for k in ("ref_id", "seed", "target", "requested", "ref_achieved")})
            rr["error"] = None if rr["achieved"] is None else rr["achieved"] - rr["target"]
            ok_ = rr["handle_kept"] and rr["achieved"] is not None and abs(rr["error"]) <= cfg["success_tol"]
            rr["success"] = bool(ok_)
            rr["failure"] = None if ok_ else (r["failure"] or "scale_error")
            results.append(rr)
    with open(outp, "w") as f:
        for r in results:
            f.write(json.dumps(C.jsonable(r)) + "\n")
    tol = cfg["success_tol"]
    summ = {}
    for lane in lanes:
        R_ = [r for r in results if r["lane"] == lane]
        summ[lane] = dict(all=metrics(R_, tol), all_vs_requested=metrics(R_, tol, key="requested"),
                          per_door={d: metrics([r for r in R_ if r["door"] == d], tol) for d in sorted(set(r["door"] for r in R_))},
                          per_bin={f"{b:.1f}": metrics([r for r in R_ if abs(r["target"] - b) < 0.05 + 1e-9], tol)
                                   for b in np.round(np.arange(0, 1.01, 0.1), 1)})
    json.dump(dict(split=a.split, ckpt=a.ckpt, lanes=lanes, n_cases=int(len(idx)), success_tol=tol, metrics=summ),
              open(os.path.join(od, f"{a.split}_metrics.json"), "w"), indent=1)
    for lane in lanes:
        print(lane, json.dumps({k: v for k, v in summ[lane]["all"].items()}))
    print(f"wrote {outp}; reused {n_reused}, new {n_new}, peak tree RSS {peak['max_tree_rss_gb']:.1f} GB, "
          f"min MemAvailable {peak['min_mem_avail_gb']:.1f} GB")


if __name__ == "__main__":
    main()
