"""Generate scripted rollouts for one rollout-level split. One process per rollout, resumable.

    python scripts/robocasa/cs230/run_rollouts.py --split pilot --dry-run
    python scripts/robocasa/cs230/run_rollouts.py --split pilot --workers 27 --video-per-door
    python scripts/robocasa/cs230/run_rollouts.py --split train [--door Refrigerator084] [--n 100]
    python scripts/robocasa/cs230/run_rollouts.py --split test_seen | unseen_val
    python scripts/robocasa/cs230/run_rollouts.py --split unseen_test --i-confirm-frozen   # only after FREEZE

Splits: pilot (3 pilot doors x targets x seeds), train / val_seen (mixture targets, train doors),
test_seen (eval grid, train doors), unseen_val / unseen_test (eval grid, that door only).
Rollout IDs are deterministic (split, door, k, seed); an existing <id>.json is never redone, so
re-running resumes without duplicating. Every planned case lands in manifest_<split>.jsonl.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
os.environ.setdefault("MUJOCO_GL", "egl")

from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402


def _work(args):
    cfg_path, split, case, raw_dir, video_dir = args
    from quantification_mit.envs.robocasa.cs230 import opener as OP
    cfg = C.load(cfg_path)
    rid = C.rollout_id(split, case["door"], case["k"], case["seed"])
    if REC.done(raw_dir, split, rid) and video_dir is None:
        return rid, "skip", None
    vpath = os.path.join(video_dir, rid + ".mp4") if video_dir else None
    rec, S = OP.run_scripted(cfg, case["door"], case["target"], case["seed"], video_path=vpath)
    if video_dir is None:
        rec["k"] = case["k"]
        REC.save(raw_dir, split, rid, rec, S, cfg)
    return rid, "video" if video_dir else "done", (rec["failure"], rec.get("achieved_openness"), rec["runtime_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--split", required=True, choices=C.ROLLOUT_SPLITS)
    ap.add_argument("--door", default=None, help="comma-separated door ids (default: all doors of the split)")
    ap.add_argument("--n", type=int, default=None, help="rollouts per door (train / val_seen)")
    ap.add_argument("--seed", type=int, default=None, help="run only the case with this seed")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--video", nargs="*", default=[], help="rollout ids to (re)render as mp4")
    ap.add_argument("--video-per-door", action="store_true", help="render one rollout per door (highest target)")
    ap.add_argument("--i-confirm-frozen", action="store_true")
    a = ap.parse_args()

    cfg = C.load(a.config)
    raw_dir = cfg["paths"]["raw_dir"]
    if a.split == "unseen_test":
        freeze = os.path.join(cfg["paths"]["out_dir"], "FROZEN.json")
        if not (a.i_confirm_frozen and os.path.exists(freeze)):
            sys.exit(f"refusing unseen_test: needs --i-confirm-frozen AND {freeze} (written by freeze step)")
    doors = a.door.split(",") if a.door else None
    cases = C.plan_cases(cfg, a.split, doors=doors, n=a.n)
    if a.seed is not None:
        cases = [c for c in cases if c["seed"] == a.seed]
    if a.max_cases:
        cases = cases[:a.max_cases]
    todo = [c for c in cases if not REC.done(raw_dir, a.split, C.rollout_id(a.split, c["door"], c["k"], c["seed"]))]
    vids = set(a.video)
    if a.video_per_door:
        for d in sorted(set(c["door"] for c in cases)):
            best = max((c for c in cases if c["door"] == d), key=lambda c: (c["target"], -c["seed"]))
            vids.add(C.rollout_id(a.split, best["door"], best["k"], best["seed"]))
    vcases = [c for c in cases if C.rollout_id(a.split, c["door"], c["k"], c["seed"]) in vids]
    workers = a.workers or cfg["generation"]["workers"]
    print(f"split={a.split}  doors={sorted(set(c['door'] for c in cases))}")
    print(f"planned simulations: {len(cases)}  already done: {len(cases) - len(todo)}  to run: {len(todo)}"
          f"  + videos: {len(vcases)}  workers: {workers}")
    print(f"raw records -> {os.path.join(raw_dir, a.split)}/<id>.json|.npz ;"
          f" manifest -> {os.path.join(raw_dir, 'manifest_' + a.split + '.jsonl')}")
    vdir = os.path.join(cfg["paths"]["out_dir"], "videos", a.split)
    if vcases:
        print(f"videos -> {vdir}")
    if a.dry_run:
        for c in cases[:5]:
            print("  e.g.", C.rollout_id(a.split, c["door"], c["k"], c["seed"]), f"o*={c['target']:.3f}")
        return
    t0 = time.time()
    jobs = [(a.config, a.split, c, raw_dir, None) for c in todo] + \
           [(a.config, a.split, c, raw_dir, vdir) for c in vcases]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            rid, st, info = f.result()
            print(f"[{time.time() - t0:6.0f}s {i + 1}/{len(jobs)}] {rid} {st} {info or ''}", flush=True)
    # manifest = the FULL default plan of this split (plus any extra cases run now), never just the
    # subset selected by --door/--seed/--n/--max-cases, so a partial run cannot shrink the dataset.
    full = C.plan_cases(cfg, a.split)
    have = {C.rollout_id(a.split, c["door"], c["k"], c["seed"]) for c in full}
    full += [c for c in cases if C.rollout_id(a.split, c["door"], c["k"], c["seed"]) not in have]
    mp, rows = REC.build_manifest(cfg, raw_dir, a.split, full)
    n_done = sum(r["status"] == "done" for r in rows)
    print(f"manifest {mp}: {n_done}/{len(rows)} done, "
          f"{sum(1 for r in rows if r.get('success'))} success, wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
