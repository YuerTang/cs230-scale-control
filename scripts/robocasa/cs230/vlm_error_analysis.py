"""DIAGNOSTIC analysis of the CS230 visual labels: where and why the VLM labels differ from simulator openness.

Reads cached VLM answers only (no API calls). Simulator openness is used here for evaluation, never for labels.
Unseen doors (R066, R039) are never loaded.

  python scripts/robocasa/cs230/vlm_error_analysis.py            # writes scratch/2026-11-27-cs230-vlm-error-analysis/
"""
import io
import json
import os
import sqlite3
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_openness_pilot as P  # noqa: E402

MODEL = "qwen3.8-max"
OUT = "scratch/2026-11-27-cs230-vlm-error-analysis"
FIG = OUT + "/figs"
CLAY, OLIVE, RUST, OAT, INK = "#D97757", "#788C5D", "#B04A3A", "#C9BFA8", "#3D3929"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(split):
    z = np.load(P.DATA / f"cs230_v1_{split}.npz", allow_pickle=True)
    f = np.load(P.DATA / f"frames/cs230_v1_{split}_frames.npz", allow_pickle=True)
    rid = list(map(str, z["meta_rollout_id"]))
    assert rid == list(map(str, f["rollout_id"]))
    man = __import__("yaml").safe_load(open(P.SPLIT_CFG))
    assert not (set(map(str, z["meta_door"])) & (set(man["unseen_val"]) | set(man["unseen_test"])))
    db = sqlite3.connect(f"file:{P.DATA}/visual_labels/direct_scores_{MODEL}.sqlite3?mode=ro", uri=True)
    got = {r: (float(a), c) for r, a, c in db.execute(
        "SELECT rollout_id, answer, confidence FROM scores WHERE split=? AND answer != 'PARSE_ERROR'", (split,))}
    lab = np.load(P.DATA / f"visual_labels/direct_quantile_{MODEL}_{split}.npz", allow_pickle=True)
    lm = dict(zip(map(str, lab["rollout_id"]), lab["label"].astype(float)))
    last = f["frame_steps"][:, -1].astype(int)
    at_frame = np.array([float(np.load(P.DATA / f"raw/{split}" / (r + ".npz"))["openness"][s]) for r, s in zip(rid, last)])
    conf = np.array([np.nan if got[r][1] is None else float(got[r][1]) for r in rid])
    return dict(rid=np.array(rid), door=np.array(list(map(str, z["meta_door"]))), y=z["openness"].astype(float),
                y_frame=at_frame, req=z["requested_openness"].astype(float), s=np.array([got[r][0] for r in rid]),
                conf=conf, lab=np.array([lm[r] for r in rid]), jpg=f["frames_jpeg"][:, -1])


def img(j):
    return np.asarray(Image.open(io.BytesIO(bytes(j))).convert("RGB"))


def short(d):
    return "R" + d[-3:]


def pair_accuracy(s, y, door, same):
    """Ordering accuracy of the raw score over image pairs, by true openness gap. Ties in the score are their own class."""
    i, j = np.triu_indices(len(s), 1)
    keep = (door[i] == door[j]) if same else (door[i] != door[j])
    i, j = i[keep], j[keep]
    gap = np.abs(y[i] - y[j])
    ds = (s[i] - s[j]) * np.sign(y[i] - y[j])
    rows = []
    for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, .6), (.6, 1.01)]:
        m = (gap >= lo) & (gap < hi)
        rows.append(dict(gap=f"{lo:.2f}-{min(hi, 1):.2f}", n=int(m.sum()), correct=float((ds[m] > 0).mean()),
                         tie=float((ds[m] == 0).mean()), wrong=float((ds[m] < 0).mean())))
    return rows


def main():
    os.makedirs(FIG, exist_ok=True)
    tr, va = load("train"), load("val_seen")
    R = {}
    N = len(tr["y"])

    # ---- 0. the label pipeline, step by step -------------------------------------------------------
    prior_q = np.array(json.load(open(P.PRIOR_FILE))["quantiles"])
    vals, cnt = np.unique(tr["s"], return_counts=True)
    rk = rankdata(tr["s"])
    steps = []
    for v, c in zip(vals, cnt):
        m = tr["s"] == v
        frac = float((rk[m][0] - 0.5) / N)
        steps.append(dict(score=float(v), n=int(c), images_with_lower_score=int((tr["s"] < v).sum()), midrank=float(rk[m][0]),
                          rank_fraction=frac, prior_quantile_value=float(np.interp(frac, np.linspace(0, 1, 101), prior_q)),
                          label_in_file=float(tr["lab"][m][0]), measured_median=float(np.median(tr["y"][m])),
                          measured_mean=float(tr["y"][m].mean()), measured_p10=float(np.quantile(tr["y"][m], .1)),
                          measured_p90=float(np.quantile(tr["y"][m], .9))))
        assert abs(steps[-1]["prior_quantile_value"] - steps[-1]["label_in_file"]) < 1e-5
    R["pipeline_steps"] = steps
    R["prior_quantiles_0_25_50_75_100"] = [float(prior_q[k]) for k in (0, 25, 50, 75, 100)]

    # ---- error decomposition: VLM resolution vs calibration ------------------------------------------
    def mae(a, b):
        return float(np.abs(a - b).mean())
    oracle_mean = np.zeros(N); oracle_med = np.zeros(N)
    for v in vals:
        m = tr["s"] == v
        oracle_mean[m] = tr["y"][m].mean(); oracle_med[m] = np.median(tr["y"][m])
    R["decomposition_train"] = dict(
        raw_score_over_100=mae(tr["s"] / 100, tr["y"]),
        quantile_mapped_label=mae(tr["lab"], tr["y"]),
        best_possible_one_label_per_score_median=mae(oracle_med, tr["y"]),
        best_possible_one_label_per_score_mean=mae(oracle_mean, tr["y"]),
        note="'best possible' uses simulator openness to pick each score's label: a floor set by the VLM's "
             "resolution (ties), not available to the method")

    # ---- A. error by true openness -------------------------------------------------------------------
    edges = np.linspace(0, 1, 11)
    A = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (tr["y"] >= lo) & (tr["y"] < hi + (hi == 1))
        e = tr["lab"][m] - tr["y"][m]
        A.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(m.sum()), bias=float(e.mean()), mae=float(np.abs(e).mean()),
                      within_0_10=float((np.abs(e) <= .1).mean()), raw_score_mean=float(tr["s"][m].mean()),
                      most_common_score=float(vals[np.argmax([(tr["s"][m] == v).sum() for v in vals])])))
    R["A_by_true_openness"] = A
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].scatter(tr["y"], tr["s"] + np.random.default_rng(0).uniform(-1.2, 1.2, N), s=5, alpha=.35, color=CLAY)
    ax[0].plot([0, 1], [0, 100], color=INK, lw=.8, ls="--", label="ideal: score = 100 x openness")
    ax[0].set_xlabel("measured openness"); ax[0].set_ylabel("raw VLM score (jittered)"); ax[0].set_title("Raw scores are compressed below 50"); ax[0].legend(fontsize=7)
    ax[1].scatter(tr["y"], tr["lab"], s=5, alpha=.35, color=OLIVE)
    ax[1].plot([0, 1], [0, 1], color=INK, lw=.8, ls="--")
    ax[1].set_xlabel("measured openness"); ax[1].set_ylabel("final label (after quantile mapping)"); ax[1].set_title("Quantile mapping removes the compression,\nnot the ties")
    x = np.arange(10)
    ax[2].bar(x, [a["bias"] for a in A], color=[RUST if a["bias"] < 0 else OLIVE for a in A], edgecolor=INK, lw=.5)
    ax[2].plot(x, [a["mae"] for a in A], "o-", color=INK, ms=4, label="mean absolute error")
    ax[2].axhline(0, color=INK, lw=.6); ax[2].set_xticks(x); ax[2].set_xticklabels([a["bin"] for a in A], rotation=45, fontsize=7)
    ax[2].set_xlabel("measured openness bin"); ax[2].set_ylabel("label minus measured openness"); ax[2].set_title("Bias (bars) and error (line) by true openness"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG + "/A_error_by_openness.png", dpi=140); plt.close()

    # ---- B. per door ---------------------------------------------------------------------------------
    B = []
    for d in sorted(set(tr["door"])):
        m = tr["door"] == d
        e = tr["lab"][m] - tr["y"][m]
        B.append(dict(door=short(d), n=int(m.sum()), mae=float(np.abs(e).mean()), spearman=float(spearmanr(tr["s"][m], tr["y"][m])[0]),
                      bias=float(e.mean()), within_0_10=float((np.abs(e) <= .1).mean()), share_score_15=float((tr["s"][m] == 15).mean()),
                      distinct_scores=int(len(np.unique(tr["s"][m]))),
                      mean_abs_error_mid_range=float(np.abs(e[(tr["y"][m] > .3) & (tr["y"][m] < .8)]).mean())))
    R["B_per_door"] = B
    R["B_between_door_sd_of_mae"] = float(np.std([b["mae"] for b in B]))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    o = np.argsort([b["mae"] for b in B])
    ax[0].bar(range(len(B)), [B[k]["mae"] for k in o], color=OAT, edgecolor=INK, lw=.5)
    ax[0].set_xticks(range(len(B))); ax[0].set_xticklabels([B[k]["door"] for k in o], rotation=45)
    ax[0].axhline(mae(tr["lab"], tr["y"]), color=CLAY, ls="--", lw=1, label="all doors"); ax[0].set_ylabel("mean absolute label error"); ax[0].set_title("Label error per door"); ax[0].legend(fontsize=7)
    ax[1].bar(range(len(B)), [B[k]["bias"] for k in o], color=[RUST if B[k]["bias"] < 0 else OLIVE for k in o], edgecolor=INK, lw=.5)
    ax[1].set_xticks(range(len(B))); ax[1].set_xticklabels([B[k]["door"] for k in o], rotation=45)
    ax[1].axhline(0, color=INK, lw=.6); ax[1].set_ylabel("label minus measured openness"); ax[1].set_title("Bias per door (same door order)")
    plt.tight_layout(); plt.savefig(FIG + "/B_per_door.png", dpi=140); plt.close()

    # ---- C. the score-15 group -----------------------------------------------------------------------
    g = tr["s"] == 15
    R["C_score_15"] = dict(n=int(g.sum()), share_of_train=float(g.mean()), label=float(tr["lab"][g][0]),
                           measured_min=float(tr["y"][g].min()), measured_p10=float(np.quantile(tr["y"][g], .1)),
                           measured_median=float(np.median(tr["y"][g])), measured_p90=float(np.quantile(tr["y"][g], .9)),
                           measured_max=float(tr["y"][g].max()), mae_inside=mae(tr["lab"][g], tr["y"][g]),
                           mae_outside=mae(tr["lab"][~g], tr["y"][~g]),
                           share_of_all_images_with_openness_0_3_to_0_8=float(g[(tr["y"] > .3) & (tr["y"] < .8)].mean()),
                           scores_given_in_openness_0_3_to_0_8={f"{v:g}": int(((tr["s"] == v) & (tr["y"] > .3) & (tr["y"] < .8)).sum()) for v in vals},
                           mean_confidence_inside=float(np.nanmean(tr["conf"][g])), mean_confidence_outside=float(np.nanmean(tr["conf"][~g])))
    doors = sorted(set(tr["door"]))
    K = 7
    fig, ax = plt.subplots(len(doors), K, figsize=(K * 1.45, len(doors) * 1.5))
    for r, d in enumerate(doors):
        idx = np.where(g & (tr["door"] == d))[0]
        idx = idx[np.argsort(tr["y"][idx])]
        pick = idx[np.unique(np.linspace(0, len(idx) - 1, min(K, len(idx))).round().astype(int))] if len(idx) else []
        for c in range(K):
            a = ax[r, c]; a.axis("off")
            if c < len(pick):
                a.imshow(img(tr["jpg"][pick[c]])); a.set_title(f"{tr['y'][pick[c]]:.2f}", fontsize=8, pad=1.5)
        ax[r, 0].text(-0.08, .5, f"{short(d)}\n(n={len(idx)})", transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle("Every image here received VLM score 15 (label 0.49). Number above each image = measured openness. One row per door.", fontsize=10)
    plt.tight_layout(rect=(0.03, 0, 1, .985)); plt.savefig(FIG + "/C_score15_montage_by_door.png", dpi=110); plt.close()
    # report-ready strip: one door, six images across the range
    d = max(doors, key=lambda dd: (g & (tr["door"] == dd)).sum())
    idx = np.where(g & (tr["door"] == d))[0]; idx = idx[np.argsort(tr["y"][idx])]
    pick = idx[np.linspace(0, len(idx) - 1, 6).round().astype(int)]
    fig, ax = plt.subplots(1, 6, figsize=(12, 2.4))
    for a, k in zip(ax, pick):
        a.imshow(img(tr["jpg"][k])); a.axis("off"); a.set_title(f"measured {tr['y'][k]:.2f}\nVLM score 15", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG + "/C_score15_strip.png", dpi=150); plt.close()
    R["C_strip_door"] = short(d)

    # ---- D. ordering accuracy from direct scores ------------------------------------------------------
    R["D_ordering_same_door"] = pair_accuracy(tr["s"], tr["y"], tr["door"], True)
    R["D_ordering_different_doors"] = pair_accuracy(tr["s"], tr["y"], tr["door"], False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, key, t in zip(ax, ["D_ordering_same_door", "D_ordering_different_doors"], ["Same door", "Different doors"]):
        rows = R[key]; x = np.arange(len(rows))
        c = np.array([r["correct"] for r in rows]); ti = np.array([r["tie"] for r in rows]); w = np.array([r["wrong"] for r in rows])
        a.bar(x, c, color=OLIVE, edgecolor=INK, lw=.5, label="correct order"); a.bar(x, ti, bottom=c, color=OAT, edgecolor=INK, lw=.5, label="same score (tie)")
        a.bar(x, w, bottom=c + ti, color=RUST, edgecolor=INK, lw=.5, label="wrong order")
        a.set_xticks(x); a.set_xticklabels([r["gap"] for r in rows]); a.set_xlabel("true openness gap between the two images"); a.set_title(f"{t} (all {sum(r['n'] for r in rows):,} training pairs)")
    ax[0].set_ylabel("share of pairs"); ax[0].legend(fontsize=7, loc="lower right")
    plt.tight_layout(); plt.savefig(FIG + "/D_ordering_accuracy.png", dpi=140); plt.close()

    # ---- E. worst errors ------------------------------------------------------------------------------
    e = tr["lab"] - tr["y"]
    worst = np.argsort(-np.abs(e))[:12]
    R["E_worst"] = [dict(rollout=str(tr["rid"][k]), door=short(tr["door"][k]), measured=float(tr["y"][k]), at_frame=float(tr["y_frame"][k]),
                         score=float(tr["s"][k]), label=float(tr["lab"][k]), error=float(e[k]), confidence=float(tr["conf"][k])) for k in worst]
    R["E_worst_50_direction"] = dict(overestimated=int((e[np.argsort(-np.abs(e))[:50]] > 0).sum()), underestimated=int((e[np.argsort(-np.abs(e))[:50]] < 0).sum()))
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.6))
    for a, k in zip(ax.ravel(), worst):
        a.imshow(img(tr["jpg"][k])); a.axis("off")
        a.set_title(f"{short(tr['door'][k])}  measured {tr['y'][k]:.2f}\nscore {tr['s'][k]:g} -> label {tr['lab'][k]:.2f}", fontsize=8, color=RUST if e[k] < 0 else INK)
    fig.suptitle("The 12 largest label errors (red title = underestimated)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, .96), h_pad=2.5); plt.savefig(FIG + "/E_worst_errors.png", dpi=130); plt.close()

    # ---- F. frame-time vs settled openness -------------------------------------------------------------
    d_fs = tr["y_frame"] - tr["y"]
    R["F_frame_vs_settled"] = dict(
        frame_minus_settled_median=float(np.median(d_fs)), frame_minus_settled_p5=float(np.quantile(d_fs, .05)),
        frame_minus_settled_p95=float(np.quantile(d_fs, .95)), share_differing_by_over_0_05=float((np.abs(d_fs) > .05).mean()),
        label_mae_vs_settled=mae(tr["lab"], tr["y"]), label_mae_vs_frame=mae(tr["lab"], tr["y_frame"]),
        spearman_score_vs_settled=float(spearmanr(tr["s"], tr["y"])[0]), spearman_score_vs_frame=float(spearmanr(tr["s"], tr["y_frame"])[0]),
        worst12_mean_abs_frame_minus_settled=float(np.abs(d_fs[worst]).mean()))

    # ---- G. confidence, validation, saturation ----------------------------------------------------------
    ok = ~np.isnan(tr["conf"])
    R["G_confidence"] = dict(distinct_values=sorted(set(np.round(tr["conf"][ok], 2).tolist())),
                             spearman_confidence_vs_abs_error=float(spearmanr(tr["conf"][ok], np.abs(e[ok]))[0]),
                             mae_by_confidence={f"{c:.2f}": dict(n=int((np.round(tr["conf"], 2) == c).sum()), mae=float(np.abs(e[np.round(tr["conf"], 2) == c]).mean()))
                                                for c in sorted(set(np.round(tr["conf"][ok], 2).tolist()))})
    R["G_score_usage"] = dict(distinct_scores=int(len(vals)), share_in_top4_scores=float(np.sort(cnt)[-4:].sum() / N),
                              scores_never_used_between_45_and_75=bool(not np.any((vals > 45) & (vals < 75))),
                              counts={f"{v:g}": int(c) for v, c in zip(vals, cnt)})
    ev = va["lab"] - va["y"]
    R["validation"] = dict(n=int(len(ev)), mae=float(np.abs(ev).mean()), bias=float(ev.mean()), spearman=float(spearmanr(va["s"], va["y"])[0]),
                           share_score_15=float((va["s"] == 15).mean()))
    json.dump(R, open(OUT + "/vlm_error_analysis_EVAL_ONLY.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
