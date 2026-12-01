"""Full visual labelling for the CS230 report: direct visual scoring + quantile mapping.

Chosen after the 2026-11-27 pilot (scratch/2026-11-27-cs230-vlm-pilot/): one VLM call per final-frame image
(0-100 openness estimate), then the score rank is mapped to the same quantile of the REQUESTED-openness
distribution (a disclosed prior, not a measurement). Simulator-measured openness is never read for label
generation; `report` reads it afterwards for diagnostic evaluation only.

  query  --model M [--execute]   score every train and seen-validation image (dry run without --execute).
                                 Answers already paid for in the pilot are copied, not re-sent.
  labels --model M               write label npz files (rollout_id, label) for train_anchor_edit.load_labels
  report --model M               DIAGNOSTIC: compare the labels with simulator openness

Unseen doors (R066 validation, R039 sealed test) are never loaded.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_openness_pilot as P  # noqa: E402

SPLITS = ["train", "val_seen"]
LABEL_DIR = P.DATA / "visual_labels"


def load_split(split):
    import yaml
    z = np.load(P.DATA / f"cs230_v1_{split}.npz", allow_pickle=True)
    f = np.load(P.DATA / f"frames/cs230_v1_{split}_frames.npz", allow_pickle=True)
    rid = [str(r) for r in z["meta_rollout_id"]]
    assert rid == [str(r) for r in f["rollout_id"]], f"{split}: frame file row order differs from the split npz"
    man = yaml.safe_load(open(P.SPLIT_CFG))
    assert not (set(map(str, z["meta_door"])) & (set(man["unseen_val"]) | set(man["unseen_test"]))), "unseen door"
    return rid, f["frames_jpeg"][:, -1]          # final rendered frame, as in the pilot


def db_path(model):
    return P.OUT.parent / "visual_labels" / f"direct_scores_{model}.sqlite3"


def open_db(model):
    os.makedirs(LABEL_DIR, exist_ok=True)
    db = sqlite3.connect(db_path(model))
    db.execute("""CREATE TABLE IF NOT EXISTS scores(split TEXT, rollout_id TEXT, sha TEXT, key TEXT, raw TEXT,
        answer TEXT, confidence REAL, prompt_tokens INTEGER, completion_tokens INTEGER, source TEXT, created_at REAL,
        PRIMARY KEY (split, rollout_id))""")
    return db


def jobs_for(model):
    out = []
    for split in SPLITS:
        rid, frames = load_split(split)
        for r, jpg in zip(rid, frames):
            sha = hashlib.sha256(bytes(jpg)).hexdigest()[:16]
            key = hashlib.sha1("|".join(["abs", model, P.PROMPT_VERSION, sha, ""]).encode()).hexdigest()
            out.append(dict(split=split, rid=r, sha=sha, key=key, jpg=bytes(jpg)))
    return out


def cmd_query(a):
    jobs = jobs_for(a.model)
    db = open_db(a.model)
    have = {(s, r) for s, r in db.execute("SELECT split, rollout_id FROM scores WHERE answer != 'PARSE_ERROR'")}
    pilot = P.OUT / f"answers_{a.model}.sqlite3"
    cached = {}
    if pilot.exists():                           # same prompt, same model, same image bytes: reuse the paid answer
        cached = {k: (raw, ans, conf, pt, ct) for k, raw, ans, conf, pt, ct in sqlite3.connect(pilot).execute(
            "SELECT key, raw, answer, confidence, prompt_tokens, completion_tokens FROM calls "
            "WHERE kind='abs' AND answer != 'PARSE_ERROR'")}
    todo, copied = [], 0
    for j in jobs:
        if (j["split"], j["rid"]) in have:
            continue
        if j["key"] in cached:
            raw, ans, conf, pt, ct = cached[j["key"]]
            if a.execute:
                db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (j["split"], j["rid"], j["sha"], j["key"], raw, ans, conf, pt, ct, "pilot", time.time()))
            copied += 1
        else:
            todo.append(j)
    db.commit()
    if a.max_calls is not None:
        assert a.max_calls >= 0
        todo = todo[:a.max_calls]
    pi, po = P.PRICE_CNY_PER_M.get(a.model, (float("nan"), float("nan")))
    cny = len(todo) * (258 * pi + 17 * po) / 1e6      # measured tokens per direct-score call in the pilot
    print(f"{len(jobs)} images ({', '.join(SPLITS)}); {len(have)} already stored, {copied} reused from the pilot, "
          f"{len(todo)} to send; estimated cost CNY {cny:.2f}")
    if not a.execute:
        print("DRY RUN: nothing sent.")
        return
    key = os.environ.get("DASHSCOPE_API_KEY")
    assert key, "DASHSCOPE_API_KEY is not set in the environment"
    url = os.environ.get("QWEN_BASE_URL", P.BASE_URL).rstrip("/") + "/chat/completions"

    def store(j, res):
        raw, _, pt, ct, _ = res
        ans, conf = P.parse("abs", raw)
        db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (j["split"], j["rid"], j["sha"], j["key"], raw, ans, conf, pt, ct, "full", time.time()))

    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(P.call_api, url, key, a.model, "abs", j["jpg"], None): j for j in todo}
        try:
            for fu in as_completed(futs):
                store(futs[fu], fu.result())
                n += 1
                if n % 50 == 0:
                    db.commit()
                    print(f"{n}/{len(todo)}", flush=True)
        except RuntimeError as e:
            ex.shutdown(wait=True, cancel_futures=True)       # in-flight calls are already billed: keep them
            for fu, j in futs.items():
                if fu.done() and not fu.cancelled() and fu.exception() is None:
                    store(j, fu.result())
            db.commit()
            sys.exit(f"stopped after {n} answers: {e}")
    db.commit()
    bad = db.execute("SELECT COUNT(*) FROM scores WHERE answer='PARSE_ERROR'").fetchone()[0]
    tp, tc = db.execute("SELECT SUM(prompt_tokens), SUM(completion_tokens) FROM scores WHERE source='full'").fetchone()
    print(f"done: {n} calls sent, {bad} unparsed; tokens for new calls: input {tp}, output {tc}")


def scores(model, split):
    rid, _ = load_split(split)
    got = dict(open_db(model).execute("SELECT rollout_id, answer FROM scores WHERE split=? AND answer != 'PARSE_ERROR'",
                                      (split,)))
    missing = [r for r in rid if r not in got]
    assert not missing, f"{split}: {len(missing)} images have no score yet, e.g. {missing[:3]}"
    return rid, np.array([float(got[r]) for r in rid])


def cmd_labels(a):
    prior_q = np.array(json.load(open(P.PRIOR_FILE))["quantiles"])
    rid_tr, s_tr = scores(a.model, "train")
    lab_tr = np.interp((rankdata(s_tr) - 0.5) / len(s_tr), np.linspace(0, 1, 101), prior_q)   # midranks, as in the pilot
    table = {float(v): float(lab_tr[s_tr == v][0]) for v in np.unique(s_tr)}                  # VLM score -> label
    vs = np.array(sorted(table)); ls = np.array([table[v] for v in vs])
    out = {"train": (rid_tr, lab_tr)}
    rid_va, s_va = scores(a.model, "val_seen")
    out["val_seen"] = (rid_va, np.interp(s_va, vs, ls))        # validation uses the TRAIN score -> label table
    for split, (rid, lab) in out.items():
        lab = np.clip(lab, 0, 1).astype(np.float32)
        np.savez(LABEL_DIR / f"direct_quantile_{a.model}_{split}.npz", rollout_id=np.array(rid), label=lab)
        print(f"{split}: {len(lab)} labels, {len(np.unique(lab))} distinct values")
    json.dump(dict(model=a.model, prompt_version=P.PROMPT_VERSION, calibration="quantile mapping of the train score rank "
                   "onto the requested-openness distribution (prior); validation uses the train score->label table",
                   score_to_label={str(k): v for k, v in table.items()}),
              open(LABEL_DIR / f"direct_quantile_{a.model}_table.json", "w"), indent=1)


def cmd_report(a):                     # DIAGNOSTIC ONLY: the one place simulator openness is read
    rep = {}
    for split in SPLITS:
        z = np.load(P.DATA / f"cs230_v1_{split}.npz", allow_pickle=True)
        y = z["openness"].astype(float)
        f = np.load(LABEL_DIR / f"direct_quantile_{a.model}_{split}.npz", allow_pickle=True)
        assert list(map(str, f["rollout_id"])) == list(map(str, z["meta_rollout_id"]))
        lab = f["label"].astype(float)
        _, s = scores(a.model, split)
        rep[split] = dict(n=int(len(y)), distinct_scores=int(len(np.unique(s))), spearman=float(spearmanr(lab, y)[0]),
                          pearson=float(np.corrcoef(lab, y)[0, 1]), mean_abs_error=float(np.abs(lab - y).mean()),
                          bias=float((lab - y).mean()), share_within_0_10=float((np.abs(lab - y) <= 0.10).mean()),
                          raw_score_mean_abs_error=float(np.abs(s / 100 - y).mean()))
        print(split, json.dumps(rep[split]))
    json.dump(rep, open(LABEL_DIR / f"direct_quantile_{a.model}_report_EVAL_ONLY.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("--execute", action="store_true")
    q.add_argument("--max_calls", type=int, default=None)
    q.add_argument("--workers", type=int, default=8)
    for p in (q, sub.add_parser("labels"), sub.add_parser("report")):
        p.add_argument("--model", required=True)
    a = ap.parse_args()
    dict(query=cmd_query, labels=cmd_labels, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
