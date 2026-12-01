#!/usr/bin/env python3
"""CS230 pilot: can a VLM give usable door-openness supervision from final images of scripted rollouts?

PAID API. `query` is a dry run unless --execute is given. Nothing else in this file sends anything.

    P=scripts/robocasa/cs230/vlm_openness_pilot.py
    python $P design                                            # manifests A and B (no API)
    python $P query --experiment A --model qwen3.8-omni-flash   # dry run; add --execute to send
    python $P query --experiment B --model qwen3.8-omni-flash
    python $P design_c --model qwen3.8-omni-flash               # needs B's answers of that model
    python $P query --experiment C --model qwen3.8-omni-flash
    python $P analyze --model qwen3.8-omni-flash
    (--simulate on query / design_c / analyze: no API, answers drawn from a fitted noise model into a
     separate *_SIMULATED_* file; only for testing this script, never a result.)

Experiment A, 2 x 2 comparison (question type x comparison domain): 300 pairs of TRAIN rollouts,
  5 openness-gap bins x (same door, different door) x 30. Each pair is asked as a pairwise comparison,
  and each of its images is also scored 0-100 on its own, so "compare" and "score then compare" are
  judged on identical pairs. Simulator openness CHOOSES these pairs: A evaluates the VLM and produces
  no training labels.
Experiment B, direct visual scoring: 200 TRAIN images chosen blind to openness (14 per door in the
  preregistered sha256 order of train_anchor_edit.subset_rollouts, then the next 4 in global sha256
  order); one absolute 0-100 estimate each.
Experiment C, visual label recovery: 80 of B's images. 8 reference images are picked from B's VLM scores
  (nearest to 8 evenly spaced points of the VLM score range; ties by sha256), the other 72 are the first
  72 non-reference images in sha256 order. Queried pairs: 320 random pairs (average 8 per image,
  redrawn until the graph is connected), 72 x 8 image-vs-reference pairs, 28 reference-vs-reference
  pairs. Only queried pairs are ever analysed. Simulator openness is not read by design, design_c or
  query (except --simulate); `analyze` reads it for evaluation only.

Every pair is asked in both presentation orders. One image per rollout: the last rendered frame
(robot0_agentview_center, 224x224) = the LAST PULL STEP, 40 steps before the settled label.

Reused logic (copied, originals untouched): both-order protocol, per-call sqlite log, resume, stop on
"Arrearage" from scripts/robocasa/left_door/query_vlm_pairs.py; order-consistency acceptance from
left_door/make_pairs.py; win rate = wins / appearances from scripts/ablations/vlm/simulate_vlm_winrate.py;
prompts adapted from run_vlm_accuracy_exps.py (branch worktree-vlm-accuracy-exps).
Credentials: DASHSCOPE_API_KEY (and optional QWEN_BASE_URL) from the environment; never .env, never logged.
Only the train split is read; unseen doors (R066, R039) are refused by an assert.
"""
import argparse
import base64
import hashlib
import itertools
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA = REPO / "data/cs230/cs230_v1"
OUT = DATA / "vlm_pilot"
SPLIT_CFG = REPO / "configs/robocasa/cs230/door_split_v1.yaml"
EVAL_FILE = OUT / "simulator_openness_EVAL_ONLY.json"
PRIOR_FILE = OUT / "requested_openness_distribution_PRIOR.json"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
GAP_EDGES = [0.0, 0.05, 0.10, 0.20, 0.40, 1.01]
GAP_NAMES = ["<0.05", "0.05-0.10", "0.10-0.20", "0.20-0.40", ">=0.40"]
PER_CELL = 30                      # A: pairs per (gap bin, same/different door)
B_PER_DOOR, B_TOTAL = 14, 200
C_IMAGES, C_REFS, C_K = 80, 8, 8
BT_RIDGE = 1.0                     # fixed in advance; not tuned against simulator openness
SEED = 0
SALT = "cs230-vlm-pilot-v1"
PROMPT_VERSION = "cs230_v1_json"       # _json: response_format json_object (8 free-text test calls on 11-27 rambled)
PAIR_PROMPT = (
    "You are comparing two images from a kitchen simulation, taken by the same camera in the same kitchen. "
    "Each shows a refrigerator with two doors after a robot arm has pulled on the RIGHT-side door. The "
    "refrigerator model may differ between the two images. Decide which image shows the right refrigerator "
    "door MORE open (swung further out from the refrigerator body). Ignore the robot arm's pose; if it blocks "
    "your view, judge from however much of the door and the gap behind it you can see. If the two are equally "
    "open or you cannot tell, answer \"tie\".\n\n"
    "Respond with JSON only, in this exact schema:\n"
    '{"winner": "A", "confidence": 0.0}\n'
    'where "winner" is one of "A", "B", or "tie", and "confidence" is a number between 0.0 and 1.0.')
ABS_PROMPT = (
    "This image is from a kitchen simulation and shows a refrigerator with two doors after a robot arm has "
    "pulled on the RIGHT-side door. Estimate how far open the right refrigerator door is, on a scale from 0 "
    "to 100, where 0 means fully closed (flush with the refrigerator body) and 100 means swung open by about "
    "90 degrees. Ignore the robot arm's pose; if it blocks your view, judge from however much of the door and "
    "the gap behind it you can see.\n\n"
    "Respond with JSON only, in this exact schema:\n"
    '{"openness": 0, "confidence": 0.0}\n'
    'where "openness" is an integer 0-100 and "confidence" is a number between 0.0 and 1.0.')
# CNY per 1M tokens (input, output), mainland-China deployment, Model Studio price page
# (help.aliyun.com/zh/model-studio/model-pricing), read 2026-11-27 through a web search; not checked against a bill.
PRICE_CNY_PER_M = {"qwen3.8-max": (12.0, 36.0), "qwen3.8-omni-flash": (0.8, 2.7)}
CNY_PER_USD = 7.2                  # rough, order of magnitude only
# Token guess per call until measured: one 224x224 image call used 125-176 total tokens on 2026-11-26.
EST_TOKENS = {"pair": (450, 20), "abs": (300, 15)}
# --simulate noise model: fitted to real qwen3.7-plus answers on human-demo frames
# (scratch/2026-09-30-vlm-pairwise-simulation/fit.json). Answer "second" iff S*(p2-p1)+B+eps>0.
SIM_S, SIM_B, SIM_SIGMA = 6.83, 1.07, 0.152


def sha_order(ids):
    return sorted(ids, key=lambda r: hashlib.sha256(f"{SALT}|{r}".encode()).hexdigest())


def tagged(a):
    return ("SIMULATED_" if getattr(a, "simulate", False) else "") + a.model


# ------------------------------------------------------------------ design (A, B)
def load_train():
    import yaml
    z = np.load(DATA / "cs230_v1_train.npz", allow_pickle=True)
    f = np.load(DATA / "frames/cs230_v1_train_frames.npz", allow_pickle=True)
    rid = [str(r) for r in z["meta_rollout_id"]]
    assert rid == [str(r) for r in f["rollout_id"]], "frame file row order differs from the train npz"
    door = np.array([str(d) for d in z["meta_door"]])
    man = yaml.safe_load(open(SPLIT_CFG))
    unseen = set(man["unseen_val"]) | set(man["unseen_test"])
    assert not (set(door) & unseen), "unseen doors must never be labelled"
    return z, f, rid, door


def cmd_design(a):
    from train_anchor_edit import subset_rollouts
    z, f, rid, door = load_train()
    rng = np.random.default_rng(SEED)
    n = len(rid)
    h = [hashlib.sha256(bytes(j)).hexdigest()[:16] for j in f["frames_jpeg"][:, -1]]
    last_step = f["frame_steps"][:, -1].astype(int)
    settled = z["openness"].astype(float)
    at_frame = np.array([float(np.load(DATA / "raw/train" / (r + ".npz"))["openness"][s])
                         for r, s in zip(rid, last_step)])
    OUT.mkdir(parents=True, exist_ok=True)

    # A: stratified by simulator gap (diagnostic design, not label generation)
    iu, ju = np.triu_indices(n, 1)
    gap = np.abs(settled[iu] - settled[ju])
    gb = np.clip(np.searchsorted(GAP_EDGES, gap, side="right") - 1, 0, len(GAP_NAMES) - 1)
    same = door[iu] == door[ju]
    pairs_a = []
    for b in range(len(GAP_NAMES)):
        for s in (True, False):
            cand = np.where((gb == b) & (same == s) & (gap > 1e-3))[0]
            for c in rng.choice(cand, PER_CELL, replace=False):
                u, v = int(iu[c]), int(ju[c])
                if rng.random() < 0.5:
                    u, v = v, u
                pairs_a.append(dict(a=u, b=v, bin=GAP_NAMES[b], same_door=bool(s)))
    rows_a = sorted({p[k] for p in pairs_a for k in "ab"})

    # B: openness-blind image set
    rows_b = [int(i) for i in subset_rollouts(np.array(rid), door, B_PER_DOOR)]
    rest = [i for i in sha_order(range(n)) if i not in set(rows_b)]
    rows_b = sorted(rows_b + rest[:B_TOTAL - len(rows_b)])

    def images(rows):
        return [dict(row=i, rollout_id=rid[i], door=door[i], sha=h[i], frame_step=int(last_step[i])) for i in rows]
    common = dict(split="train", frame="last rendered frame (last pull step)", camera=str(f["camera"]),
                  seed=SEED, prompt_version=PROMPT_VERSION)
    json.dump(dict(common, experiment="A", images=images(rows_a), pairs=pairs_a, absolute=rows_a),
              open(OUT / "manifest_A.json", "w"), indent=1)
    json.dump(dict(common, experiment="B", images=images(rows_b), pairs=[], absolute=rows_b,
                   selection=f"{B_PER_DOOR} per door (subset_rollouts sha256 order) + next "
                             f"{B_TOTAL - 14 * B_PER_DOOR} in global sha256 order; openness not used"),
              open(OUT / "manifest_B.json", "w"), indent=1)
    rows = sorted(set(rows_a) | set(rows_b))
    json.dump(dict(note="EVALUATION ONLY. Never read when selecting images, references or labels.",
                   settled={str(i): settled[i] for i in rows}, at_frame={str(i): at_frame[i] for i in rows}),
              open(EVAL_FILE, "w"), indent=1)
    json.dump(dict(note="Distribution of the openness REQUESTED from the scripted policy over the train split "
                        "(a command, not a measurement). Used only by the quantile-mapping calibration; "
                        "must be disclosed as a prior.",
                   quantiles=np.quantile(z["requested_openness"].astype(float), np.linspace(0, 1, 101)).tolist()),
              open(PRIOR_FILE, "w"), indent=1)
    d = at_frame - settled
    print(f"train rows {n}, doors {len(set(door))}")
    print(f"final frame vs settled label (all train rows): median {np.median(d):+.4f}, "
          f"95th pct |diff| {np.percentile(abs(d), 95):.4f}, max |diff| {abs(d).max():.4f}")
    print(f"A: {len(pairs_a)} pairs over {len(rows_a)} images -> {2 * len(pairs_a)} ordered pair calls "
          f"+ {len(rows_a)} direct-score calls per model (same images, so both question types are scored on the same pairs)")
    for b in GAP_NAMES:
        print(f"   gap {b:>9}: same door {sum(p['bin'] == b and p['same_door'] for p in pairs_a)}, "
              f"different door {sum(p['bin'] == b and not p['same_door'] for p in pairs_a)}")
    per_door = sorted(int((door[rows_b] == d_).sum()) for d_ in set(door))
    print(f"B: {len(rows_b)} images, {per_door[0]}-{per_door[-1]} per door -> {len(rows_b)} absolute-score calls per model")
    n_c = C_IMAGES * C_K // 2 + (C_IMAGES - C_REFS) * C_REFS + C_REFS * (C_REFS - 1) // 2
    print(f"C (built by design_c after B): {C_IMAGES} images; at most {n_c} pairs -> {2 * n_c} ordered calls, one model")
    print(f"manifests -> {OUT}")


# ------------------------------------------------------------------ design C (needs B's VLM scores)
def connected(nodes, edges):
    parent = {x: x for x in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for u, v in edges:
        parent[find(u)] = find(v)
    return len({find(x) for x in nodes}) == 1


def cmd_design_c(a):
    B = json.load(open(OUT / "manifest_B.json"))
    _, score, _ = load_answers(OUT / f"answers_{tagged(a)}.sqlite3")
    rows = [r for r in B["absolute"] if r in score]
    assert len(rows) >= C_IMAGES, f"only {len(rows)} of B's images have a parsed VLM score"
    order = sha_order(rows)
    lo, hi = min(score[r] for r in rows), max(score[r] for r in rows)
    refs = []
    for t in lo + (hi - lo) * (np.arange(C_REFS) + 0.5) / C_REFS:
        refs.append(min((r for r in order if r not in refs), key=lambda r: abs(score[r] - t)))
    others = [r for r in order if r not in refs][:C_IMAGES - C_REFS]
    nodes = refs + others
    rng = np.random.default_rng(SEED)
    cand = list(itertools.combinations(sorted(nodes), 2))
    while True:
        rand = [cand[i] for i in rng.choice(len(cand), C_IMAGES * C_K // 2, replace=False)]
        if connected(nodes, rand):
            break
    sets = dict(random=rand, reference=[(q, r) for q in others for r in refs],
                reference_internal=list(itertools.combinations(refs, 2)))
    uniq = {}
    for name, ps in sets.items():
        for u, v in ps:
            uniq.setdefault(frozenset((u, v)), []).append(name)
    pairs = []
    for k, names in uniq.items():
        u, v = sorted(k)
        if rng.random() < 0.5:
            u, v = v, u
        pairs.append(dict(a=int(u), b=int(v), sets=names))
    im = {i["row"]: i for i in B["images"]}
    json.dump(dict(experiment="C", model=tagged(a), images=[im[r] for r in sorted(nodes)], pairs=pairs, absolute=[],
                   references=[int(r) for r in refs], reference_vlm_scores=[score[r] for r in refs],
                   selection="references: nearest VLM score to 8 evenly spaced points of the VLM score range; "
                             "others: sha256 order; openness not used", prompt_version=PROMPT_VERSION, seed=SEED),
              open(OUT / f"manifest_C_{tagged(a)}.json", "w"), indent=1)
    print(f"C: {len(nodes)} images, references VLM scores {[round(score[r], 2) for r in refs]}")
    print(f"   random {len(rand)}, image-vs-reference {len(sets['reference'])}, reference-vs-reference "
          f"{len(sets['reference_internal'])}; {len(pairs)} unique pairs -> {2 * len(pairs)} ordered calls")


# ------------------------------------------------------------------ query
def manifest_path(a):
    return OUT / (f"manifest_C_{tagged(a)}.json" if a.experiment == "C" else f"manifest_{a.experiment}.json")


def build_jobs(man, model):
    sha = {im["row"]: im["sha"] for im in man["images"]}
    jobs = [("pair", f, s) for p in man["pairs"] for f, s in ((p["a"], p["b"]), (p["b"], p["a"]))]
    jobs += [("abs", r, -1) for r in man["absolute"]]
    out = []
    for kind, first, second in jobs:
        key = hashlib.sha1("|".join([kind, model, PROMPT_VERSION, sha[first], sha.get(second, "")]).encode()).hexdigest()
        out.append(dict(key=key, kind=kind, first=first, second=second))
    return out, sha


def open_db(path):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS calls(key TEXT PRIMARY KEY, kind TEXT, first INTEGER, second INTEGER,
        sha_first TEXT, sha_second TEXT, model_requested TEXT, model_returned TEXT, prompt_version TEXT,
        raw TEXT, answer TEXT, confidence REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
        latency REAL, created_at REAL)""")
    return db


def parse(kind, raw):
    try:
        j = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        c = float(j.get("confidence", "nan"))
        if kind == "pair":
            w = str(j.get("winner", "")).strip()
            w = "tie" if w.lower() == "tie" else w.upper()
            return (w if w in ("A", "B", "tie") else "PARSE_ERROR"), c
        v = float(j["openness"])
        return (str(v) if 0 <= v <= 100 else "PARSE_ERROR"), c
    except Exception:  # noqa: BLE001
        return "PARSE_ERROR", float("nan")


def call_api(url, key, model, kind, img_first, img_second):
    def img(b):
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
    if kind == "pair":
        content = [{"type": "text", "text": PAIR_PROMPT}, {"type": "text", "text": "Image A:"}, img(img_first),
                   {"type": "text", "text": "Image B:"}, img(img_second)]
    else:
        content = [{"type": "text", "text": ABS_PROMPT}, img(img_first)]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "enable_thinking": False,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Authorization": "Bearer " + key,
                                                          "Content-Type": "application/json"})
    for attempt in range(4):
        t0 = time.time()
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=120).read())
            u = r.get("usage", {})
            return (r["choices"][0]["message"]["content"], r.get("model"), u.get("prompt_tokens"),
                    u.get("completion_tokens"), time.time() - t0)
        except urllib.error.HTTPError as ex:
            msg = ex.read().decode(errors="replace")[:300]
            if "Arrearage" in msg or ex.code in (401, 403, 404):
                raise RuntimeError(f"HTTP {ex.code}: {msg}")             # account / key / model problem: stop the run
            if ex.code == 400 or attempt == 3:                           # this request only: store as unparsed, go on
                return f"REQUEST_ERROR HTTP {ex.code}: {msg}", None, 0, 0, time.time() - t0
        except Exception as ex:  # noqa: BLE001
            if attempt == 3:
                raise RuntimeError(str(ex))
        time.sleep(2 ** attempt)


def cmd_query(a):
    man = json.load(open(manifest_path(a)))
    jobs, sha = build_jobs(man, a.model)
    db_path = OUT / f"answers_{tagged(a)}.sqlite3"
    done = {k for (k,) in open_db(db_path).execute("SELECT key FROM calls" + (" WHERE answer != 'PARSE_ERROR'" if a.retry_parse_errors else ""))} if db_path.exists() else set()
    todo = [j for j in jobs if j["key"] not in done]
    cached = len(jobs) - len(todo)
    if a.max_calls is not None:
        assert a.max_calls >= 0
        todo = todo[:a.max_calls]
    n_pair = sum(j["kind"] == "pair" for j in todo)
    n_abs = len(todo) - n_pair
    pt = n_pair * EST_TOKENS["pair"][0] + n_abs * EST_TOKENS["abs"][0]
    ct = n_pair * EST_TOKENS["pair"][1] + n_abs * EST_TOKENS["abs"][1]
    print(f"experiment {a.experiment}, model {a.model}: {len(jobs)} calls in design, {cached} already cached, "
          f"{len(todo)} to send ({n_pair} pair, {n_abs} absolute)")
    print(f"estimated tokens: input {pt:,}, output {ct:,} (guess; replaced by measured usage after the first run)")
    if a.model in PRICE_CNY_PER_M:
        pi, po = PRICE_CNY_PER_M[a.model]
        cny = pt / 1e6 * pi + ct / 1e6 * po
        print(f"estimated cost: CNY {cny:.2f} (~USD {cny / CNY_PER_USD:.2f}) at {pi}/{po} CNY per 1M input/output tokens")
    else:
        print("no price on file for this model")
    if not (a.execute or a.simulate):
        print("DRY RUN: nothing sent. Re-run with --execute after approval.")
        return
    db = open_db(db_path)

    def store(j, raw, mret, ptok, ctok, lat, mreq):
        ans, conf = parse(j["kind"], raw)
        db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (j["key"], j["kind"], j["first"], j["second"], sha[j["first"]], sha.get(j["second"], ""), mreq,
                    mret, PROMPT_VERSION, raw, ans, conf, ptok, ctok, lat, time.time()))

    if a.simulate:                 # no network; reads the evaluation file because it fakes the VLM
        z = np.load(DATA / "cs230_v1_train.npz", allow_pickle=True)
        rng = np.random.default_rng(SEED + 1)
        seen = z["openness"].astype(float) + rng.normal(0, SIM_SIGMA, len(z["openness"]))
        for j in todo:
            if j["kind"] == "pair":
                sec = SIM_S * (seen[j["second"]] - seen[j["first"]]) + SIM_B + rng.normal() > 0
                raw = json.dumps({"winner": "B" if sec else "A", "confidence": 0.9})
            else:
                raw = json.dumps({"openness": int(np.clip(round(seen[j["first"]] * 10) * 10, 0, 100)), "confidence": 0.9})
            store(j, raw, "SIMULATED", 0, 0, 0.0, "SIMULATED")
        db.commit()
        print(f"SIMULATED answers (not VLM output) -> {db_path}")
        return

    key = os.environ.get("DASHSCOPE_API_KEY")
    assert key, "DASHSCOPE_API_KEY is not set in the environment"
    url = os.environ.get("QWEN_BASE_URL", BASE_URL).rstrip("/") + "/chat/completions"
    frames = np.load(DATA / "frames/cs230_v1_train_frames.npz", allow_pickle=True)["frames_jpeg"][:, -1]
    for im in man["images"]:       # the images sent must be the ones the manifest was built from
        assert hashlib.sha256(bytes(frames[im["row"]])).hexdigest()[:16] == im["sha"], f"frame {im['row']} changed"

    def run(j):
        return j, call_api(url, key, a.model, j["kind"], bytes(frames[j["first"]]),
                           bytes(frames[j["second"]]) if j["second"] >= 0 else None)
    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, j) for j in todo]
        try:
            for fu in as_completed(futs):
                j, (raw, mret, ptok, ctok, lat) = fu.result()
                store(j, raw, mret, ptok, ctok, lat, a.model)
                n += 1
                if n % 25 == 0:
                    db.commit()
                    print(f"{n}/{len(todo)}", flush=True)
        except RuntimeError as e:
            ex.shutdown(wait=True, cancel_futures=True)   # let in-flight (already billed) calls finish
            for fu in futs:                  # keep answers that were already paid for
                if fu.done() and not fu.cancelled() and fu.exception() is None:
                    j, (raw, mret, ptok, ctok, lat) = fu.result()
                    store(j, raw, mret, ptok, ctok, lat, a.model)
            db.commit()
            sys.exit(f"stopped ({n} answers stored before the error): {e}")
    db.commit()
    tp, tc = db.execute("SELECT SUM(prompt_tokens), SUM(completion_tokens) FROM calls").fetchone()
    print(f"done: {n} calls -> {db_path}; tokens in file so far: input {tp}, output {tc}")


# ------------------------------------------------------------------ aggregation
def load_answers(path):
    pair, absolute, tok = {}, {}, []
    for kind, first, second, ans, ptok, ctok in sqlite3.connect(path).execute(
            "SELECT kind, first, second, answer, prompt_tokens, completion_tokens FROM calls"):
        tok.append((kind, ptok or 0, ctok or 0))
        if kind == "pair":   # +1 first image judged more open, -1 second, 0 tie, None unparsed
            pair[(first, second)] = {"A": 1, "B": -1, "tie": 0}.get(ans)
        elif ans != "PARSE_ERROR":
            absolute[first] = float(ans) / 100
    return pair, absolute, tok


def ordered_calls(ans, pairs, both=True):
    """(first, second, y) per parsed ordered answer; y = 1 first wins, 0 second wins, 0.5 tie.
    both=False keeps only the manifest's (a, b) order (which image comes first was randomised at design)."""
    out = []
    for u, v in pairs:
        for f, s in ((u, v), (v, u))[:2 if both else 1]:
            x = ans.get((f, s))
            if x is not None:
                out.append((f, s, (x + 1) / 2))
    return out


def consistent_calls(ans, pairs):
    """One comparison per pair, only if both orders name the same image (make_pairs.py --source vlm)."""
    out = []
    for u, v in pairs:
        x, y = ans.get((u, v)), ans.get((v, u))
        if x is not None and y is not None and x != 0 and y != 0 and x == -y:
            out.append((u, v, 1.0 if x == 1 else 0.0))
    return out


def win_rate(rows, calls):
    """wins / appearances (simulate_vlm_winrate.simulate_vlm_labeling); 0.5 if never compared."""
    ix = {r: k for k, r in enumerate(rows)}
    w = np.zeros(len(rows)); n = np.zeros(len(rows))
    for f, s, y in calls:
        w[ix[f]] += y; w[ix[s]] += 1 - y; n[ix[f]] += 1; n[ix[s]] += 1
    return np.where(n > 0, w / np.maximum(n, 1), 0.5), n


def bradley_terry(rows, calls, prior=None):
    """Ridge-regularised Bradley-Terry with a presentation-order term:
    P(first wins) = sigmoid(s_first - s_second - b). With `prior` (direct VLM scores), s = a*prior + r and the
    ridge acts on r, so comparisons only correct the direct score. Ties count as half a win each."""
    from scipy.optimize import minimize
    ix = {r: k for k, r in enumerate(rows)}
    n = len(rows)
    if not calls:
        return np.zeros(n) if prior is None else np.asarray(prior, float), 0.0
    f = np.array([ix[c[0]] for c in calls], int); s = np.array([ix[c[1]] for c in calls], int); y = np.array([c[2] for c in calls])
    p0 = None if prior is None else np.asarray(prior, float) - np.mean(prior)

    def unpack(th):
        return (th[:n] if p0 is None else th[n + 1] * p0 + th[:n]), th[n]

    def loss(th):
        sc, b = unpack(th)
        d = sc[f] - sc[s] - b
        return np.sum(np.logaddexp(0, d) - y * d) + BT_RIDGE * np.sum(th[:n] ** 2)
    th = minimize(loss, np.zeros(n + (1 if p0 is None else 2)), method="L-BFGS-B").x
    return unpack(th)[0], float(th[n])


# ------------------------------------------------------------------ analyze
def cmd_analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, rankdata, spearmanr
    tag = tagged(a)
    ans, absolute, tok = load_answers(OUT / f"answers_{tag}.sqlite3")
    ev = json.load(open(EVAL_FILE))
    settled = {int(k): v for k, v in ev["settled"].items()}
    at_frame = {int(k): v for k, v in ev["at_frame"].items()}
    prior_q = np.array(json.load(open(PRIOR_FILE))["quantiles"])
    fig_dir = Path(a.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    rep = dict(model=tag, simulated=bool(a.simulate))
    for kind in ("pair", "abs"):
        t = [(p, c) for k, p, c in tok if k == kind]
        if t:
            rep[f"mean_tokens_per_{kind}_call_in_out"] = [float(np.mean([p for p, _ in t])), float(np.mean([c for _, c in t]))]

    # ---- A: pairwise comparison reliability
    A = json.load(open(OUT / "manifest_A.json"))
    ra, n_unparsed = [], 0
    for p in A["pairs"]:
        u, v = p["a"], p["b"]
        if (u, v) not in ans or (v, u) not in ans:
            continue
        if ans[(u, v)] is None or ans[(v, u)] is None:   # unparsed answer: excluded and counted, not scored as wrong
            n_unparsed += 1
            continue
        hi, lo = (u, v) if settled[u] > settled[v] else (v, u)
        x1, x2 = ans[(hi, lo)], ans[(lo, hi)]            # more-open image shown first / second
        fl = at_frame[hi] < at_frame[lo]                 # order at the shown frame is the reverse of the settled order
        ra.append(dict(bin=p["bin"], same=p["same_door"], c1=x1 == 1, c2=x2 == -1, t1=x1 == 0, t2=x2 == 0,
                       s1=x1 == -1, s2=x2 == -1, keep=x1 in (1, -1) and x2 in (1, -1) and x1 == -x2, flip=bool(fl),
                       f1=(x1 == -1) if fl else (x1 == 1), f2=(x2 == 1) if fl else (x2 == -1),
                       # direct scoring on the SAME pair: order implied by the two independent 0-100 scores
                       d=(None if hi not in absolute or lo not in absolute else
                          1 if absolute[hi] > absolute[lo] else 0 if absolute[hi] == absolute[lo] else -1)))
    if ra:
        def summ(rs):
            if not rs:
                return None
            keep = [r for r in rs if r["keep"]]
            ds = [r["d"] for r in rs if r["d"] is not None]
            return dict(direct_score_pairs=len(ds),
                        direct_score_accuracy=float(np.mean([x == 1 for x in ds])) if ds else None,
                        direct_score_tie_rate=float(np.mean([x == 0 for x in ds])) if ds else None,
                        direct_score_accuracy_when_not_tied=(float(np.mean([x == 1 for x in ds if x != 0]))
                                                             if any(x != 0 for x in ds) else None),
                        n_pairs=len(rs), single_call_accuracy=float(np.mean([r["c1"] for r in rs] + [r["c2"] for r in rs])),
                        single_call_accuracy_vs_openness_at_frame=float(np.mean([r["f1"] for r in rs] + [r["f2"] for r in rs])),
                        tie_rate=float(np.mean([r["t1"] for r in rs] + [r["t2"] for r in rs])),
                        picked_second_rate=float(np.mean([r["s1"] for r in rs] + [r["s2"] for r in rs])),
                        both_orders_agree_rate=len(keep) / len(rs),
                        accuracy_when_both_orders_agree=float(np.mean([r["c1"] for r in keep])) if keep else None)
        rep["A"] = dict(overall=summ(ra), by_gap={b: summ([r for r in ra if r["bin"] == b]) for b in GAP_NAMES},
                        same_door=summ([r for r in ra if r["same"]]), different_door=summ([r for r in ra if not r["same"]]),
                        by_gap_and_door={f"{b} {'same' if s else 'different'}": summ([r for r in ra if r["bin"] == b and r["same"] == s])
                                         for b in GAP_NAMES for s in (True, False)},
                        note="overall pools a gap-balanced design; it is not the accuracy on random pairs",
                        pairs_excluded_for_unparsed_answer=n_unparsed,
                        pairs_whose_order_differs_between_frame_and_settled=int(sum(r["flip"] for r in ra)))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        x = np.arange(len(GAP_NAMES))
        for name, sel, ls in (("same door", True, "-"), ("different door", False, "--")):
            s = [summ([r for r in ra if r["bin"] == b and r["same"] == sel]) or {} for b in GAP_NAMES]
            g = lambda k: [t.get(k) if t.get(k) is not None else np.nan for t in s]  # noqa: E731
            ax[0].plot(x, g("single_call_accuracy"), "o" + ls, color="#D97757", label=f"single call, {name}")
            ax[0].plot(x, g("accuracy_when_both_orders_agree"), "s" + ls, color="#6B7A3A", label=f"both orders agree, {name}")
            ax[0].plot(x, g("direct_score_accuracy"), "*" + ls, color="black", label=f"direct scores compared, {name}")
            ax[1].plot(x, g("direct_score_tie_rate"), "*" + ls, color="black", label=f"direct scores tied, {name}")
            ax[1].plot(x, g("both_orders_agree_rate"), "o" + ls, color="#6B7A3A", label=f"both orders agree, {name}")
            ax[1].plot(x, g("tie_rate"), "^" + ls, color="#8A8170", label=f"tie, {name}")
            ax[1].plot(x, g("picked_second_rate"), "v" + ls, color="#B5533C", label=f"picked second image, {name}")
        ax[0].axhline(0.5, color="gray", lw=0.8); ax[0].set_ylabel("fraction correct"); ax[1].set_ylabel("fraction")
        for k in ax:
            k.set_xticks(x); k.set_xticklabels(GAP_NAMES); k.set_xlabel("simulator openness gap"); k.set_ylim(0, 1.02)
            k.legend(fontsize=6)
        fig.suptitle(f"A: pairwise comparison reliability ({tag})"); fig.tight_layout()
        fig.savefig(fig_dir / f"A_reliability_{tag}.png", dpi=140); plt.close(fig)

    def quantile_map(score):                 # rank -> quantile of the REQUESTED-openness distribution (prior)
        rk = (rankdata(score) - 0.5) / len(score)        # midranks: tied scores map to the same openness
        return np.interp(rk, np.linspace(0, 1, 101), prior_q)

    def minmax(score):
        return (score - score.min()) / max(score.max() - score.min(), 1e-9)

    def metrics(score, y, raw_is_openness=False):
        m = dict(spearman=float(spearmanr(score, y)[0]), pearson=float(pearsonr(score, y)[0]),
                 mae_normalized_score=float(np.abs(minmax(score) - y).mean()),
                 mae_quantile_mapped=float(np.abs(quantile_map(score) - y).mean()))
        if raw_is_openness:
            m.update(mae_direct_number=float(np.abs(score - y).mean()), bias_direct_number=float((score - y).mean()))
        return m

    # ---- B: direct visual scoring
    B = json.load(open(OUT / "manifest_B.json"))
    rb = [r for r in B["absolute"] if r in absolute]
    if rb:
        door = {i["row"]: i["door"] for i in B["images"]}
        s = np.array([absolute[r] for r in rb]); y = np.array([settled[r] for r in rb])
        err = s - y
        rep["B"] = dict(metrics(s, y, True), n=len(rb), distinct_score_values=int(len(set(s))),
                        spearman_vs_openness_at_frame=float(spearmanr(s, [at_frame[r] for r in rb])[0]),
                        by_openness={f"{lo:.2f}-{hi:.2f}": dict(n=int(m.sum()), bias=float(err[m].mean()), mae=float(abs(err[m]).mean()))
                                     for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01))
                                     for m in [(y >= lo) & (y < hi)] if m.any()},
                        by_door={d: dict(n=int(m.sum()), bias=float(err[m].mean()), mae=float(abs(err[m]).mean()),
                                         spearman=float(spearmanr(s[m], y[m])[0]))
                                 for d in sorted(set(door.values())) for m in [np.array([door[r] == d for r in rb])]})
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].scatter(y, s, s=12, color="#D97757"); ax[0].plot([0, 1], [0, 1], color="gray", lw=0.8)
        ax[0].set_xlabel("settled simulator openness"); ax[0].set_ylabel("VLM direct score / 100")
        dn = sorted(set(door.values()))
        ax[1].boxplot([err[[door[r] == d for r in rb]] for d in dn]); ax[1].axhline(0, color="gray", lw=0.8)
        ax[1].set_xticklabels([d[-3:] for d in dn], fontsize=7); ax[1].set_xlabel("door"); ax[1].set_ylabel("score - openness")
        fig.suptitle(f"B: direct visual scoring ({tag})"); fig.tight_layout()
        fig.savefig(fig_dir / f"B_direct_scoring_{tag}.png", dpi=140); plt.close(fig)

    # ---- C: visual label recovery (only queried pairs)
    cpath = OUT / f"manifest_C_{tag}.json"
    if cpath.exists():
        C = json.load(open(cpath))
        rows = [i["row"] for i in C["images"]]; refs = C["references"]
        qp = {name: [(p["a"], p["b"]) for p in C["pairs"] if name in p["sets"] and (p["a"], p["b"]) in ans and (p["b"], p["a"]) in ans]
              for name in ("random", "reference", "reference_internal")}
        if qp["random"] or qp["reference"]:
            y = np.array([settled[r] for r in rows]); direct = np.array([absolute[r] for r in rows])
            rng = np.random.default_rng(SEED)
            res = {"direct visual scoring": dict(metrics(direct, y, True), ordered_calls=len(rows), coverage=1.0)}

            n_incomplete = sum(1 for p in C["pairs"] if (p["a"], p["b"]) not in ans or (p["b"], p["a"]) not in ans)

            def run(name, pairs, reps=1, pick=None, use=None, extra_calls=0):
                """use: rows this strategy labels (default all 80). extra_calls: direct-score calls the strategy needs."""
                use = rows if use is None else use
                yy = np.array([settled[r] for r in use]); dd = np.array([absolute[r] for r in use])
                acc = {}
                for _ in range(reps):
                    ps = sorted(set(pick(rng) if pick else pairs))
                    each, one, cons = ordered_calls(ans, ps), ordered_calls(ans, ps, both=False), consistent_calls(ans, ps)
                    cands = {"win rate": (each, win_rate(use, each)[0], 2 * len(ps)),
                             "win rate, one image order": (one, win_rate(use, one)[0], len(ps)),
                             "win rate, both orders agree": (cons, win_rate(use, cons)[0], 2 * len(ps)),
                             "Bradley-Terry": (each, bradley_terry(use, each)[0], 2 * len(ps)),
                             "direct score + Bradley-Terry": (each, bradley_terry(use, each, dd)[0], 2 * len(ps) + len(use))}
                    for agg, (calls, sc, n_calls) in cands.items():
                        m = metrics(sc, yy)
                        m.update(ordered_calls=n_calls + (0 if agg.startswith("direct") else extra_calls),
                                 coverage=float((win_rate(use, calls)[1] > 0).mean()),
                                 pairs_kept_when_both_orders_agree=len(cons) / max(len(ps), 1))
                        acc.setdefault(agg, []).append(m)
                for agg, ms in acc.items():
                    res[f"{name} | {agg}"] = {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}
                    res[f"{name} | {agg}"]["n_images"] = len(use)
                    if reps > 1:
                        res[f"{name} | {agg}"]["spearman_sd"] = float(np.nanstd([m["spearman"] for m in ms]))

            R = qp["random"]
            for k in (2, 4):
                m = len(rows) * k // 2
                run(f"random pairs, {k} per image", None, 30, lambda r, m=m: [R[i] for i in r.choice(len(R), min(m, len(R)), replace=False)])
            run(f"random pairs, {C_K} per image", R)
            for nref in (2, 4, 8):                       # references were found with direct scores: charge those calls
                sub = set(refs) if nref >= len(refs) else {refs[i] for i in np.round(np.linspace(0, len(refs) - 1, nref)).astype(int)}
                drop = set(refs) - sub
                ps = [(u, v) for u, v in qp["reference"] + qp["reference_internal"] if (u in sub or v in sub) and u not in drop and v not in drop]
                use = [r for r in rows if r not in drop]
                run(f"{nref} shared references", ps, use=use, extra_calls=len(use))
            run("all queried pairs", R + qp["reference"] + qp["reference_internal"], extra_calls=len(rows))
            res["_notes"] = dict(pairs_without_both_orders_excluded=n_incomplete,
                                 cost="reference and direct+BT strategies include one direct-score call per image; "
                                      "random-pair strategies do not",
                                 caveat="one 80-image cohort; the sd over sparse replays is over pair subsets only")
            rep["C"] = res
            fig, ax = plt.subplots(1, 3, figsize=(14, 4))
            best = max((k for k in res if " | " in k), key=lambda k: np.nan_to_num(res[k]["spearman"], nan=-1.0))
            col = {"random": "#D97757", "shared": "#6B7A3A", "all": "#8A8170"}
            mk = {"win rate": "o", "Bradley-Terry": "s", "direct score + Bradley-Terry": "D", "win rate, both orders agree": "^",
                  "win rate, one image order": "x"}
            for k, v in res.items():
                if k == "direct visual scoring":
                    for j, key in enumerate(("spearman", "mae_quantile_mapped")):
                        ax[j].scatter(v["ordered_calls"] / len(rows), v[key], marker="*", s=120, color="black", label="direct visual scoring")
                    continue
                if " | " not in k:
                    continue
                name, agg = k.split(" | ")
                c = col["random" if name.startswith("random") else "shared" if "shared" in name else "all"]
                for j, key in enumerate(("spearman", "mae_quantile_mapped")):
                    ax[j].scatter(v["ordered_calls"] / len(rows), v[key], marker=mk[agg], color=c, s=28)
            for j, lab in enumerate(("Spearman with simulator openness", "MAE after quantile mapping")):
                ax[j].set_xscale("log"); ax[j].set_xlabel("VLM calls per image"); ax[j].set_ylabel(lab)
            ax[0].set_title("orange random pairs, olive shared references, grey all;\ncircle win rate, square Bradley-Terry, "
                            "diamond direct+BT, triangle agree-only, cross one order", fontsize=7)
            ax[2].plot([0, 1], [0, 1], color="gray", lw=0.8)
            ax[2].scatter(y, direct, s=10, color="black", label="direct score / 100")
            ax[2].set_xlabel("settled simulator openness"); ax[2].set_ylabel("recovered openness"); ax[2].legend(fontsize=7)
            ax[2].set_title(f"best by Spearman: {best}", fontsize=7)
            fig.suptitle(f"C: visual label recovery ({tag})"); fig.tight_layout()
            fig.savefig(fig_dir / f"C_label_recovery_{tag}.png", dpi=140); plt.close(fig)
    json.dump(rep, open(OUT / f"report_{tag}.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("design")
    dc = sub.add_parser("design_c")
    q = sub.add_parser("query")
    q.add_argument("--experiment", choices=["A", "B", "C"], required=True)
    q.add_argument("--execute", action="store_true", help="actually call the paid API")
    q.add_argument("--max_calls", type=int, default=None, help="hard cap on calls sent in this invocation")
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--retry_parse_errors", action="store_true", help="re-send calls whose stored answer did not parse")
    an = sub.add_parser("analyze")
    an.add_argument("--fig_dir", default=str(REPO / "scratch/2026-11-27-cs230-vlm-pilot/figs"))
    for p in (dc, q, an):
        p.add_argument("--model", required=True)
        p.add_argument("--simulate", action="store_true", help="no API: use the *_SIMULATED_* answer file (script test only)")
    a = ap.parse_args()
    assert not (getattr(a, "execute", False) and getattr(a, "simulate", False))
    os.chdir(REPO)
    dict(design=cmd_design, design_c=cmd_design_c, query=cmd_query, analyze=cmd_analyze)[a.cmd](a)


if __name__ == "__main__":
    main()
