"""Build the self-contained dataset-report HTML page from the generated result files.

    python scripts/robocasa/cs230/build_dataset_page.py [--out outputs/cs230/cs230_v1/dataset_report.html]

No numbers are typed into the page: this script copies the generated JSON files verbatim into
<script type="application/json"> blocks, and the page's JavaScript computes every card, chart and table
from them. Inputs (all produced by the pipeline):
  <out_dir>/dataset_report.json      scripts/robocasa/cs230/dataset_report.py
  <out_dir>/dataset_summary.json     scripts/robocasa/cs230/build_v5_dataset.py --summary
  <out_dir>/checks_<splits>.json     scripts/robocasa/cs230/check_pipeline.py
  <out_dir>/pilot_results.json       scripts/robocasa/cs230/make_report.py pilot
  <raw_dir>/manifest_<split>.jsonl   scripts/robocasa/cs230/run_rollouts.py   (one row per rollout)
  configs/robocasa/cs230/door_split_v1.yaml (door geometry + split)
Visual system: the "Fridge Door Openness Eval" page (same fonts, tokens, panels, pills, tables).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402
from quantification_mit.envs.robocasa.cs230 import records as REC  # noqa: E402

TEMPLATE = os.path.join(os.path.dirname(__file__), "dataset_page_template.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--splits", default="train,val_seen,test_seen,unseen_val")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = C.load(a.config)
    od, raw = cfg["paths"]["out_dir"], cfg["paths"]["raw_dir"]
    splits = a.splits.split(",")
    srcs = {
        "report": os.path.join(od, "dataset_report.json"),
        "summary": os.path.join(od, "dataset_summary.json"),
        "checks": os.path.join(od, "checks_" + "_".join(splits) + ".json"),
        "pilot": os.path.join(od, "pilot_results.json"),
        "ceilings": os.path.join(od, "door_ceilings.json"),
    }
    blocks = {}
    for k, p in srcs.items():
        if not os.path.exists(p):
            sys.exit(f"missing input {p}")
        blocks[k] = open(p).read()
    # rollouts: one compact row per manifest line (the manifest IS a generated file; keys renamed only)
    rows = []
    for s in splits:
        for m in REC.read_manifest(raw, s):
            rows.append([s, m["door"], m.get("requested_openness"), m.get("achieved_openness"),
                         int(bool(m.get("handle_kept"))), int(bool(m.get("usable"))), int(bool(m.get("success"))),
                         m.get("failure") or ("missing" if m["status"] != "done" else None), m["status"]])
    # visual audit: images become base64 JPEG data URIs inside the audit JSON (no file paths in the page)
    import base64
    ap_ = os.path.join(od, "audit.json")
    if not os.path.exists(ap_):
        sys.exit(f"missing input {ap_} (run scripts/robocasa/cs230/render_audit.py)")
    audit = json.load(open(ap_))
    adir = os.path.join(od, "audit")
    n_img, n_bytes = 0, 0

    def uri(name):
        nonlocal n_img, n_bytes
        b = open(os.path.join(adir, name), "rb").read()
        n_img += 1
        n_bytes += len(b)
        return "data:image/jpeg;base64," + base64.b64encode(b).decode()
    for dd in audit["doors"]:
        dd["src"] = uri(dd["img"])
    for grp in ("rollouts", "difficult"):
        for r in audit[grp]:
            for p in r["panels"]:
                p["src"] = uri(p["img"])
                if p.get("top_img"):
                    p["top_src"] = uri(p["top_img"])
    audit["embedded"] = dict(images=n_img, jpeg_bytes=n_bytes)
    blocks["audit"] = json.dumps(audit)
    srcs["audit"] = ap_
    blocks["rollouts"] = json.dumps(dict(columns=["split", "door", "requested", "achieved", "kept", "usable", "success",
                                                  "failure", "status"], rows=rows))
    blocks["doors"] = json.dumps(cfg["_split"])
    blocks["cfg"] = json.dumps(dict(version=cfg["version"], config_sha1=cfg["_config_sha1"], split_sha1=cfg["_split_sha1"],
                                    seeds=cfg["seeds"], success_tol=cfg["success_tol"], settle_steps=cfg["settle_steps"],
                                    paths={k: os.path.relpath(v, ".") for k, v in srcs.items()} | {
                                        "manifests": os.path.join(raw, "manifest_<split>.jsonl"),
                                        "dataset_report_md": os.path.join(od, "dataset_report.md"),
                                        "v5_npz": os.path.join(cfg["v5"]["data_dir"], cfg["version"] + "_<split>.npz")}))
    html = open(TEMPLATE).read()
    for k, v in blocks.items():
        tag = f"<!--DATA:{k}-->"
        assert tag in html, tag
        safe = v.replace("</", "<\\/")
        html = html.replace(tag, '<script type="application/json" id="d-' + k + '">' + safe + '</script>')
    out = a.out or os.path.join(od, "dataset_report.html")
    open(out, "w").write(html)
    print("wrote", out, f"({len(html) / 1e3:.0f} kB, {len(rows)} rollouts, {n_img} embedded images, {n_bytes / 1e6:.2f} MB JPEG)")
    assert "file://" not in html and 'src="audit/' not in html


if __name__ == "__main__":
    main()
