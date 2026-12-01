"""Build the self-contained evaluation page (Fridge Door Openness Eval) from generated files.

    python scripts/robocasa/cs230/build_eval_page.py --run v5_synthetic_v1

Inputs (generated): eval/<run>/eval_summary.json (summarize_eval.py), eval/<run>/render.json + render/*.jpg
(render_eval.py). Images become base64 data URIs; JSON is embedded verbatim. Writes
eval/<run>/eval_report.html (local, full document) and eval_report_artifact.html (no outer skeleton).
"""
import argparse
import base64
import json
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    ed = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    summ = open(os.path.join(ed, "eval_summary.json")).read()
    rend = json.load(open(os.path.join(ed, "render.json")))
    n, nb = 0, 0
    for c in rend["cases"]:
        for p in c["panels"]:
            b = open(os.path.join(ed, "render", p["img"]), "rb").read()
            p["src"] = "data:image/jpeg;base64," + base64.b64encode(b).decode()
            n, nb = n + 1, nb + len(b)
    rend["embedded"] = dict(images=n, jpeg_bytes=nb)
    vj = os.path.join(ed, "videos", "videos.json")
    vids = dict(cases=[])
    if os.path.exists(vj):
        vids = json.load(open(vj))
        assert vids["all_verified"], "videos.json: a recorded case failed verification"
        vb = 0
        for c in vids["cases"]:
            mp4 = open(os.path.join(ed, "videos", c["mp4"]), "rb").read()
            pos = open(os.path.join(ed, "videos", c["poster"]), "rb").read()
            c["src"] = "data:video/mp4;base64," + base64.b64encode(mp4).decode()
            c["poster_src"] = "data:image/jpeg;base64," + base64.b64encode(pos).decode()
            vb += len(mp4) + len(pos)
        vids["embedded_bytes"] = vb
    meta = dict(run=a.run, paths=dict(eval_summary=os.path.join(ed, "eval_summary.json"), render=os.path.join(ed, "render.json"),
                                      jsonl=os.path.join(ed, "<split>.jsonl"), rows=os.path.join(ed, "<split>_rows.npz"),
                                      freeze=os.path.join(cfg["paths"]["out_dir"], "train", "PRETRAIN_FREEZE.json"),
                                      dataset_report=os.path.join(cfg["paths"]["out_dir"], "dataset_report.html")))
    html = open(os.path.join(os.path.dirname(__file__), "eval_page_template.html")).read()
    for k, v in (("summary", summ), ("render", json.dumps(rend)), ("meta", json.dumps(meta)), ("videos", json.dumps(vids))):
        tag = f"<!--DATA:{k}-->"
        assert tag in html
        html = html.replace(tag, '<script type="application/json" id="d-' + k + '">' + v.replace("</", "<\\/") + "</script>")
    assert "file://" not in html
    out = os.path.join(ed, "eval_report.html")
    open(out, "w").write(html)
    art = re.sub(r"<!doctype html>\s*<html[^>]*>\s*<head>\s*<meta charset=\"utf-8\">\s*<meta name=\"viewport\"[^>]*>\s*", "", html, count=1)
    art = art.replace("</head>\n<body>", "", 1).replace("</body>\n</html>", "", 1)
    open(os.path.join(ed, "eval_report_artifact.html"), "w").write(art)
    print(f"wrote {out} ({len(html) / 1e6:.2f} MB, {n} embedded images, {nb / 1e6:.2f} MB JPEG, "
          f"{len(vids['cases'])} videos {vids.get('embedded_bytes', 0) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
