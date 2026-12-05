"""One-anchor scale-editing evaluation through the real WBIK simulator, for arms T / TV (AnchorEditVAE) and the
V5-ref reference (privileged handle-position condition). Never touches the unseen-test door.

    python scripts/robocasa/cs230/eval_anchor_edit.py --split unseen_val --run anchor_edit_v1 \
        --model T=models/cs230/anchor_edit_v1/anchor_edit_T_v1_best.pt \
        --model TV=models/cs230/anchor_edit_v1/anchor_edit_TV_v1_best.pt \
        --model V5ref=models/cs230/v5_synthetic_v1/..._best.pt
    (--split val_seen --targets 0,0.2,0.4,0.6,0.8,1.0: seen-door diagnostic, one val anchor per training door)

Preregistered anchor rule (per door, from that door's rows in the given split; all rows are scripted rollouts that
held the handle): scripted success (|achieved - requested| <= success_tol and handle held), achieved openness
closest to 0.5, lowest seed on ties. Written to eval/<run>/anchors_<split>.json; if the file exists the choice
must agree. The SAME anchor is used for every target.
Generation: z_edit = [g(o*), mu_1..31(anchor)]; decoded with the anchor's context (TV) / handle condition (V5ref)
/ nothing (T); replayed at the ANCHOR's native length and frame (base pose, R_home) via eval_ladder._replay
(contracts.adapt -> to_wbik_targets -> WBIK -> 40-step settle). o* never enters the decoder.
g(o*) (identical rule for every model, cf. eval_ladder.z0_for): median mu_0 over the model's OWN training rows
whose achieved openness is within +-0.05 of o*, widened to 0.10, 0.20 until >= 3 rows.
Scoring (primary): achieved openness after the settle vs REQUESTED o*; success = |o - o*| <= 0.10 AND handle held.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MUJOCO_GL", "egl")
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def choose_anchors(z, tol):
    door = np.array(list(map(str, z["meta_door"])))
    y, req, seed = z["openness"].astype(float), z["requested_openness"].astype(float), z["meta_seed"]
    ok = np.abs(y - req) <= tol + 1e-12          # rows are handle-held by construction (usable rollouts)
    out = {}
    for d in sorted(set(door)):
        cand = [i for i in np.where((door == d) & ok)[0]]
        i = min(cand, key=lambda i: (abs(y[i] - 0.5), int(seed[i])))
        out[d] = dict(row=int(i), rollout_id=str(z["meta_rollout_id"][i]), seed=int(seed[i]), achieved=float(y[i]),
                      requested=float(req[i]), native_len=int(z["meta_prefix_len"][i]))
    return out


def z0_for(mu0_tr, y_tr, t):
    for w in (0.05, 0.10, 0.20):
        sel = np.abs(y_tr - t) <= w
        if sel.sum() >= 3:
            return float(np.median(mu0_tr[sel])), w, int(sel.sum())
    return float(mu0_tr[np.argmin(np.abs(y_tr - t))]), None, 1


def z0_quantile(mu0_tr, y_tr, t, prior_q):
    """Quantile-matched lookup (--calib_quantile): the target's quantile in the REQUESTED-openness distribution
    (prior_q: its 0..100th percentiles; a disclosed prior, not a measurement) is read off the training z0
    distribution. The calibration labels y_tr are used only for the direction of z0 (sign of the correlation).
    Assumes training rollouts achieve roughly the requested distribution. Returns (z0, "quantile", sign)."""
    q = (np.searchsorted(prior_q, t, "left") + np.searchsorted(prior_q, t, "right") - 1) / 2 / (len(prior_q) - 1)
    q = float(np.clip(q, 0.02, 0.98))                 # the extreme z0 values are outliers
    r = np.corrcoef(mu0_tr, y_tr)[0, 1]
    assert np.isfinite(r), "z0_quantile: correlation between z0 and the calibration labels is undefined"
    sign = 1 if r > 0 else -1
    return float(np.quantile(mu0_tr, q if sign > 0 else 1 - q)), "quantile", sign


def z0_linear(mu0_tr, y_tr, t):
    """Global linear calibration (--calib_linear): one least-squares line z0 = a * label + b over all calibration rows
    (all doors), evaluated at the target. No search of training rows at request time. Uses only the calibration labels."""
    a, b = np.polyfit(y_tr, mu0_tr, 1)
    return float(a * t + b), "linear", int(len(y_tr))


def z0_interp(mu0_tr, y_tr, t, min_n=10):
    """Level-interpolated lookup for labels with few distinct values (--calib_interp): the median z0 of every
    label level with >= min_n training rows, linearly interpolated in the label; targets outside the levels take
    the nearest level's z0. Returns (z0, "interp", number of levels). Uses only the calibration labels."""
    lv = [v for v in np.unique(y_tr) if (y_tr == v).sum() >= min_n]
    assert len(lv) >= 2, "level interpolation needs at least two label levels with enough rows"
    cover = float(np.isin(y_tr, lv).mean())
    assert cover >= 0.9, f"level interpolation is for discrete labels: levels with >= {min_n} rows cover only {cover:.0%}"
    med = [float(np.median(mu0_tr[y_tr == v])) for v in lv]
    return float(np.interp(t, lv, med)), "interp", len(lv)


class AnchorModel:
    """T / TV wrapper: encode (standardised traj [+ frame features]) -> mu; decode(edit) -> raw row."""

    def __init__(self, ckpt, cfg):
        import torch

        from quantification_mit.model_anchor import AnchorEditVAE
        self.t = torch
        self.meta = json.load(open(ckpt[:-3] + ".meta.json"))
        m = self.meta
        assert m["model_class"] == "AnchorEditVAE" and not m.get("smoke")
        self.m = AnchorEditVAE(seq_len=m["seq_len"], feature_dim=m["feature_dim"], latent_dim=m["latent_dim"],
                               vis_dim=m["vis_dim"], vis_proj=m["vis_proj"] or 32, ctx_dim=m["ctx_dim"] or 16,
                               traj_ctx_dim=m.get("traj_ctx_dim", 0))
        self.pull_start = m.get("pull_start_step")
        # checkpoints trained before the rule was recorded (anchor_edit_*_v2) used "round"
        self.mask_rule = m.get("pre_mask_rule") or "round"
        missing, unexpected = self.m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        assert not missing and not unexpected
        self.m.eval()
        self.fm, self.fs = self.m.feat_mean.numpy(), self.m.feat_std.numpy()
        self.vision = self.m.uses_vision
        self.train_data = m["train_data"]
        self.train_features = m.get("train_features")

    def encode(self, X, V=None):
        t = self.t
        with t.no_grad():
            mu, _ = self.m.encode(t.from_numpy(((X - self.fm) / self.fs).astype(np.float32)),
                                  None if not self.vision else t.from_numpy(V.astype(np.float32)))
        return mu.numpy()

    def decode(self, z, v0=None, X_anchor=None, L_anchor=None):
        """X_anchor: (1, T, D) raw anchor row and L_anchor its native length (for the pre-pull trajectory context)."""
        t = self.t
        xa = ma = None
        if self.m.traj_ctx_dim > 0:
            from train_anchor_edit import pre_pull_mask
            xa = t.from_numpy(((X_anchor - self.fm) / self.fs).astype(np.float32))
            ma = t.from_numpy(pre_pull_mask([L_anchor], self.pull_start, X_anchor.shape[1], self.mask_rule))
        with t.no_grad():
            c = self.m.context(None if not self.vision else t.from_numpy(v0.astype(np.float32)), xa, ma)
            x = self.m.decode(t.from_numpy(z.astype(np.float32)), c).numpy()
        return x * self.fs + self.fm


def metrics(rows, tol):
    t = np.array([r["requested"] for r in rows])
    a = np.array([np.nan if r["achieved"] is None else r["achieved"] for r in rows])
    kept = np.array([bool(r["handle_kept"]) for r in rows])
    ok = np.isfinite(a)
    e = a[ok] - t[ok]
    succ = kept & ok & (np.abs(np.nan_to_num(a) - t) <= tol + 1e-12)
    from scipy.stats import spearmanr
    fails = {}
    for r in rows:
        fails[r["failure"] or "none"] = fails.get(r["failure"] or "none", 0) + 1
    doors = np.array([r["door"] for r in rows])
    n_dec = 0                                      # non-monotone steps, counted WITHIN each door (target order)
    for d in set(doors):
        m_ = (doors == d) & ok
        n_dec += int(np.sum(np.diff(a[m_][np.argsort(t[m_])]) < 0))
    return dict(n=len(rows), mae=float(np.abs(e).mean()), bias=float(e.mean()), success_rate=float(succ.mean()),
                n_success=int(succ.sum()),
                pearson=float(np.corrcoef(t[ok], a[ok])[0, 1]) if ok.sum() > 2 and np.std(a[ok]) > 0 else None,
                spearman=float(spearmanr(t[ok], a[ok]).correlation) if ok.sum() > 2 and np.std(a[ok]) > 0 else None,
                contact_loss_rate=float(np.mean([r["failure"] == "contact_lost" for r in rows])),
                not_held_rate=float(1 - kept.mean()), failures=fails,
                n_decreasing_steps_in_target_order=n_dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--split", required=True, choices=["unseen_val", "val_seen", "test_seen", "unseen_test"])
    ap.add_argument("--i-confirm-frozen", action="store_true",
                    help="required for the held-out splits (test_seen, unseen_test), together with <out_dir>/FROZEN.json")
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=ckpt (NAME V5ref uses the V5 loader)")
    ap.add_argument("--targets", default=",".join(f"{x / 10:.1f}" for x in range(11)))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--calib_labels", action="append", default=[],
                    help="NAME=labels.npz: calibrate requested openness -> z0 for model NAME with these labels "
                         "(rollout_id, label) instead of the labels it was trained on / simulator openness. "
                         "NAME=simulator: use simulator openness even if the model was trained on other labels "
                         "(diagnostic oracle, not part of a visually supervised method)")
    ap.add_argument("--calib_interp", action="append", default=[],
                    help="NAME: use the level-interpolated lookup (z0_interp) for model NAME instead of the window median")
    ap.add_argument("--calib_quantile", action="append", default=[],
                    help="NAME: use the quantile-matched lookup (z0_quantile, needs the requested-openness prior file)")
    ap.add_argument("--calib_linear", action="append", default=[],
                    help="NAME: use one global least-squares line z0 = a*label + b (z0_linear) instead of the window median")
    a = ap.parse_args()
    calib_linear = set(a.calib_linear)
    assert calib_linear <= {m.split("=", 1)[0] for m in a.model} and not (calib_linear & (set(a.calib_interp) | set(a.calib_quantile)))
    calib_quantile = set(a.calib_quantile)
    assert calib_quantile <= {m.split("=", 1)[0] for m in a.model} and not (calib_quantile & set(a.calib_interp))
    prior_q = None
    if calib_quantile:
        prior_q = np.array(json.load(open(os.path.join(REPO, "data/cs230/cs230_v1/vlm_pilot/"
                                                             "requested_openness_distribution_PRIOR.json")))["quantiles"])
        assert len(prior_q) == 101 and np.all(np.diff(prior_q) >= 0)
    calib_interp = set(a.calib_interp)
    assert calib_interp <= {m.split("=", 1)[0] for m in a.model}, "--calib_interp names a model not in --model"
    calib_override = dict(s.split("=", 1) for s in a.calib_labels)
    assert set(calib_override) <= {m.split("=", 1)[0] for m in a.model}, "--calib_labels names a model not in --model"
    os.chdir(REPO)
    import eval_ladder as EL
    cfg = C.load(a.config)
    tol = cfg["success_tol"]
    vd = cfg["v5"]["data_dir"]
    od = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    os.makedirs(od, exist_ok=True)
    if os.path.isdir(os.path.join(od, "cache")) or any(f.endswith(("_metrics.json", "_calibration.json")) for f in os.listdir(od)):
        sys.exit(f"REFUSING: {od} holds eval_ladder outputs; use a separate --run")
    targets = [float(x) for x in a.targets.split(",")]
    assert len({f"{t:.2f}" for t in targets}) == len(targets) and len({f"{t:.1f}" for t in targets}) == len(targets), \
        "targets must be distinct at 0.1 resolution (keys use 1 and 2 decimals)"
    C.require_frozen(cfg, a.split, a.i_confirm_frozen)
    z = np.load(os.path.join(vd, f"{cfg['version']}_{a.split}.npz"), allow_pickle=True)
    C.check_split_doors(cfg, a.split, z["meta_door"])
    anchors = choose_anchors(z, tol)
    ap_path = os.path.join(od, f"anchors_{a.split}.json")
    if os.path.exists(ap_path):
        prev = json.load(open(ap_path))["anchors"]
        assert prev == anchors, "preregistered anchors changed"
    else:
        json.dump(dict(rule="scripted success (|achieved-requested|<=success_tol, handle held), achieved closest to "
                            "0.5, lowest seed on ties; one anchor per door, used for every target",
                       split=a.split, anchors=anchors, written=time.strftime("%F %T")), open(ap_path, "w"), indent=1)
    feats = None
    fpath = os.path.join(vd, "frames", f"{cfg['version']}_{a.split}_resnet18.npz")
    if os.path.exists(fpath):
        f = np.load(fpath, allow_pickle=True)
        assert list(map(str, f["rollout_id"])) == list(map(str, z["meta_rollout_id"]))
        feats = (f["V"].astype(np.float32), f["v0"].astype(np.float32))
    jobs, prov = [], {}
    for spec in a.model:
        name, ckpt = spec.split("=", 1)
        if name == "V5ref":
            m, meta = EL.load_model(ckpt, cfg)
            codec = EL.Codec(m)
            tr = np.load(meta["train_data"], allow_pickle=True)
            mu_tr = codec.enc(tr["trajectories"].astype(np.float64), tr["right_handle_pos_base"].astype(np.float64))
            enc = lambda i: codec.enc(z["trajectories"][i:i + 1].astype(np.float64),       # noqa: E731
                                      z["right_handle_pos_base"][i:i + 1].astype(np.float64))
            dec = lambda zz, i: codec.dec(zz, z["right_handle_pos_base"][i:i + 1].astype(np.float64))[0]  # noqa: E731
            prov[name] = dict(ckpt=ckpt, train_data=meta["train_data"], privileged_handle_condition=True,
                              objective="V5 self-reconstruction + KL/free-bits + ranking (no cross-pair loss)")
        else:
            M = AnchorModel(ckpt, cfg)
            tr = np.load(M.train_data, allow_pickle=True)
            Vtr = None
            if M.vision:
                ft = np.load(M.train_features, allow_pickle=True)
                assert list(map(str, ft["rollout_id"])) == list(map(str, tr["meta_rollout_id"]))
                Vtr = ft["V"].astype(np.float32)
                assert feats is not None, f"no frame features for {a.split}"
            mu_tr = np.concatenate([M.encode(tr["trajectories"][s:s + 256].astype(np.float64),
                                             None if Vtr is None else Vtr[s:s + 256]) for s in range(0, len(tr["openness"]), 256)])
            enc = (lambda M: lambda i: M.encode(z["trajectories"][i:i + 1].astype(np.float64),
                                                None if not M.vision else feats[0][i:i + 1]))(M)
            dec = (lambda M: lambda zz, i: M.decode(zz, None if not M.vision else feats[1][i:i + 1],
                                                    z["trajectories"][i:i + 1].astype(np.float64),
                                                    int(z["meta_prefix_len"][i]))[0])(M)
            prov[name] = dict(ckpt=ckpt, train_data=M.train_data, privileged_handle_condition=False, arm=M.meta["arm"],
                              best_epoch=M.meta.get("epoch"), objective="V5 losses + cross-pair anchor->query loss")
        y_tr = tr["openness"].astype(float)
        y_true = y_tr
        # calibrate g() with the labels the model was trained on, unless --calib_labels NAME=path overrides them
        calib_path = calib_override.get(name) or (M.meta.get("train_labels") if name != "V5ref" else None)
        direct = name != "V5ref" and bool(M.meta["hp"].get("direct_condition"))
        assert name == "V5ref" or direct == bool(M.meta.get("direct_condition_applied", False)), \
            f"{name}: config asks for direct_condition but the trainer that wrote this checkpoint did not apply it"
        assert not (name == "V5ref" and name in calib_override), "--calib_labels is not supported for V5ref"
        assert not (direct and (name in calib_override or name in calib_interp or name in calib_quantile)), \
            f"{name}: a direct-condition model has no lookup to calibrate"
        if calib_path == "simulator":                # diagnostic oracle: simulator openness, whatever the training labels
            calib_path = None
            prov[name].update(calibration_labels="simulator openness (diagnostic oracle override)",
                              calibration_overridden=True, training_labels=M.meta.get("train_labels"),
                              label_source=M.meta.get("label_source"))
        if calib_path:
            assert name != "V5ref", "--calib_labels is not supported for V5ref"
            from train_anchor_edit import load_labels
            y_tr = load_labels(calib_path, list(map(str, tr["meta_rollout_id"]))).astype(float)
            prov[name].update(calibration_labels=calib_path, calibration_overridden=name in calib_override,
                              training_labels=M.meta.get("train_labels"), label_source=M.meta.get("label_source"),
                              val_labels=M.meta.get("val_labels"),
                              anchor_note=("calibration labels overridden at evaluation only: training (preferred anchor, "
                                           "any ranking loss) used the labels in training_labels, or simulator openness "
                                           "if that is null; " if name in calib_override else
                                           "training preferred anchor follows the replaced labels; ")
                                          + "evaluation anchors are chosen with simulator openness")
        sub = None if name == "V5ref" else M.meta.get("train_rollout_ids")
        if sub:                                      # data-pilot model: calibrate g() on its OWN training subset only
            keep = np.isin(np.array(list(map(str, tr["meta_rollout_id"]))), np.array(sub))
            assert keep.sum() == len(sub), (keep.sum(), len(sub))
            mu_tr, y_tr, y_true = mu_tr[keep], y_tr[keep], y_true[keep]
            prov[name].update(rollouts_per_door=M.meta.get("rollouts_per_door"), n_calibration_rows=int(keep.sum()))
        prov[name].setdefault("calibration_labels", "simulator openness (no label file)")
        # encoder dim 0 is not used by a direct-condition model: no z0 statistic to report
        prov[name]["train_z0_pearson"] = None if direct else float(np.corrcoef(mu_tr[:, 0], y_tr)[0, 1])
        prov[name]["train_z0_pearson_vs_simulator_openness"] = None if direct else float(np.corrcoef(mu_tr[:, 0], y_true)[0, 1])
        lookup = z0_interp if name in calib_interp else z0_for
        if name in calib_quantile:
            lookup = lambda m, y, t: z0_quantile(m, y, t, prior_q)   # noqa: E731
        prov[name]["calibration_rule"] = ("median z0 per label level, linear interpolation between levels"
                                          if name in calib_interp else "median z0 in a window around the target")
        if name in calib_quantile:
            prov[name]["calibration_rule"] = ("quantile matching: target quantile in the requested-openness prior -> "
                                              "same quantile of training z0; labels give the direction only")
        if name in calib_linear:
            assert not direct, f"{name}: a direct-condition model has no lookup to calibrate"
            lookup = z0_linear
            a_, b_ = np.polyfit(y_tr, mu_tr[:, 0], 1)
            prov[name].update(calibration_rule="one global line z0 = a*label + b fitted on the calibration rows",
                              calibration_line=dict(slope=float(a_), intercept=float(b_)))
        if direct:                                   # baseline: the requested openness IS the decoder's scale input
            lookup = lambda m, y, t: (float(t), "direct", 0)   # noqa: E731
            prov[name].update(calibration_rule="none: requested openness is written into the decoder's scale slot",
                              calibration_labels="none (direct conditional prediction)", direct_condition=True,
                              calibration_overridden=False, anchor_note="evaluation anchors are chosen with simulator openness",
                              unedited_lane_note="scale slot = the anchor's simulator openness (diagnostic lane only)")
        prov[name]["calibration"] = {f"{t:.2f}": lookup(mu_tr[:, 0], y_tr, t) for t in targets}
        if name in calib_interp:
            lv = [float(v) for v in np.unique(y_tr) if (y_tr == v).sum() >= 10]
            prov[name]["calibration_levels"] = [[v, float(np.median(mu_tr[y_tr == v, 0])), int((y_tr == v).sum())] for v in lv]
        for d, an in anchors.items():
            i = an["row"]
            mu_a = enc(i)
            if direct:                               # scale slot of the unedited lane = the anchor's own openness
                mu_a[0, 0] = an["achieved"]
            # no-steering baseline: the anchor decoded with z0 UNCHANGED, replayed once, scored against every target
            jobs.append(dict(door=d, ref_id=f"{an['rollout_id']}|unedited", seed=an["seed"], target=float(an["achieved"]),
                             requested=float(an["achieved"]), ref_achieved=None, base_pos=z["base_pos"][i].tolist(),
                             base_quat_xyzw=z["base_quat_xyzw"][i].tolist(),
                             R_home_quat_xyzw=z["R_home_quat_xyzw"][i].tolist(), n_steps=an["native_len"],
                             anchor_id=an["rollout_id"], lane=name + ":unedited", row=dec(mu_a.copy(), i).tolist(),
                             z0=float(mu_a[0, 0]), z_rest_norm=float(np.linalg.norm(mu_a[0, 1:]))))
            for t in targets:
                zz = mu_a.copy()
                zz[0, 0] = prov[name]["calibration"][f"{t:.2f}"][0]
                row = dec(zz, i)
                jobs.append(dict(door=d, ref_id=f"{an['rollout_id']}|o{t:.1f}", seed=an["seed"], target=t, requested=t,
                                 ref_achieved=None, base_pos=z["base_pos"][i].tolist(),
                                 base_quat_xyzw=z["base_quat_xyzw"][i].tolist(),
                                 R_home_quat_xyzw=z["R_home_quat_xyzw"][i].tolist(), n_steps=an["native_len"],
                                 anchor_id=an["rollout_id"], lane=name, row=row.tolist(), z0=float(zz[0, 0]),
                                 z_rest_norm=float(np.linalg.norm(mu_a[0, 1:]))))
    np.savez_compressed(os.path.join(od, f"anchor_edit_{a.split}_rows.npz"),
                        **{f"{j['lane']}|{j['ref_id']}": np.asarray(j["row"], np.float32) for j in jobs})
    print(f"{len(jobs)} WBIK replays ({len(anchors)} anchors x {len(targets)} targets x {len(a.model)} models)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(EL._replay, [(a.config, j) for j in jobs]))
    # broadcast each unedited (no-steering) replay to every target, scored against that target
    bro = []
    for r in res:
        if r["lane"].endswith(":unedited"):
            for t in targets:
                rr = dict(r, requested=t, target=t, ref_id=r["ref_id"].replace("|unedited", f"|o{t:.1f}"))
                rr["error"] = None if r["achieved"] is None else r["achieved"] - t
                ok_ = bool(r["handle_kept"] and r["achieved"] is not None and abs(r["achieved"] - t) <= tol + 1e-12)
                # handle failures keep their label; held-but-missed becomes scale_error (as in eval_ladder's broadcast)
                rr["failure"] = None if ok_ else (r["failure"] if not r["handle_kept"] else "scale_error")
                bro.append(rr)
        else:
            bro.append(r)
    res = bro
    for r in res:
        r["success"] = bool(r["handle_kept"] and r["achieved"] is not None and abs(r["achieved"] - r["requested"]) <= tol + 1e-12)
    with open(os.path.join(od, f"anchor_edit_{a.split}.jsonl"), "w") as fh:
        for r in res:
            fh.write(json.dumps(C.jsonable(r)) + "\n")
    summ = dict(split=a.split, targets=targets, success_tol=tol, anchors=anchors, provenance=prov,
                wall_s=time.time() - t0, models={})
    for name in [n for p_ in prov for n in (p_, p_ + ":unedited")]:
        R_ = [r for r in res if r["lane"] == name]
        summ["models"][name] = dict(all=metrics(R_, tol),
                                    per_target={f"{t:.1f}": [dict(door=r["door"], achieved=r["achieved"], failure=r["failure"],
                                                                  handle_kept=r["handle_kept"], success=r["success"])
                                                             for r in R_ if abs(r["requested"] - t) < 1e-9] for t in targets},
                                    per_door={d: metrics([r for r in R_ if r["door"] == d], tol) for d in anchors})
        x = summ["models"][name]["all"]
        print(f"{a.split:10s} {name:6s} n={x['n']:3d} MAE {x['mae']:.3f} bias {x['bias']:+.3f} success {x['n_success']}/{x['n']} "
              f"r {x['pearson'] if x['pearson'] is None else round(x['pearson'], 3)} rho "
              f"{x['spearman'] if x['spearman'] is None else round(x['spearman'], 3)} contact-loss {x['contact_loss_rate']:.2f} "
              f"decreasing steps {x['n_decreasing_steps_in_target_order']}")
    json.dump(C.jsonable(summ), open(os.path.join(od, f"anchor_edit_{a.split}_summary.json"), "w"), indent=1)
    print("wrote", os.path.join(od, f"anchor_edit_{a.split}_summary.json"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
