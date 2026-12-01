"""Interactive HTML explorer widget for wandb."""

import base64
import io
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantification_mit.analysis.visualization.trajectory import _plot_traj_3d


def build_explorer_html(gen_data, video_results, title="Generation Explorer",
                        slider_label="quantile", metric_label="Openness",
                        gt_video_results=None,
                        action_video_results=None,
                        lane_labels=None):
    """Build interactive HTML widget with a slider for exploring generated trajectories.

    Works for both Beta-VAE (z0 quantile slider) and CVAE (openness slider).

    Args:
        gen_data: Standardized gen_data dict with targets, Xg, X_anchor.
        video_results: dict from simulate_videos: {name: (mp4_path, result)}.
        title: Widget title.
        slider_label: Label shown next to slider value (e.g. "z0 quantile" or "target openness").
        metric_label: Label for the simulation result card (e.g. "Openness" or "Closedness").
        gt_video_results: optional dict from simulate_gt_videos — same structure
            as video_results but for GT anchor trajectory replays. When provided,
            GT replay videos + GT metric cards are shown alongside generated ones.
        action_video_results: optional dict from simulate_state_replay_videos —
            direct MuJoCo state-injection replay of the anchor demo. When provided,
            a third lane ("Demo State Replay") is shown alongside the two PD-replay
            lanes. This is the env-deterministic ceiling — any gap between GT PD
            and state replay is the PD controller's fault.

        lane_labels: optional {"gen","gt","act"} -> column heading overrides. The
            three slots are named for their original PD meanings, but any replay
            lane can be routed through them (e.g. the WBIK native-length lane in
            the "act" slot). Relabel whenever a slot's contents are not what its
            default heading claims, or the page misdescribes its own videos.

    Returns:
        HTML string, or None if no data.
    """
    _L = {"gen": "Generated PD Replay", "gt": "GT PD Replay",
          "act": "Demo State Replay"}
    if lane_labels:
        _L.update(lane_labels)

    targets = gen_data["targets"]
    Xg = gen_data["Xg"]
    X_anchor = gen_data["X_anchor"]

    entries = {}
    for name, target_info in targets.items():
        # Extract numeric part for slider: "q10" -> 10, "o10" -> 10
        pct = int(name[1:])

        gen_batch = np.asarray(Xg[name])
        gt = np.asarray(X_anchor[name])

        # Trajectory figure -> base64 PNG
        # Layout: 3D xyz plot on top, then rx/ry/rz/speed/gripper timeseries.
        fig_exp = plt.figure(figsize=(7, 12))
        gs = fig_exp.add_gridspec(6, 1, height_ratios=[3, 1, 1, 1, 1, 1])
        ax_exp = fig_exp.add_subplot(gs[0], projection="3d")
        _plot_traj_3d(ax_exp, gt, pos_cols=(0, 1, 2),
                      color="#3b82f6", lw=2.2, ls="-", label="GT anchor")
        first = True
        for t in gen_batch[:5]:
            _plot_traj_3d(ax_exp, t, pos_cols=(0, 1, 2),
                          color="#ef4444", lw=1.4, ls="--",
                          label="Generated" if first else None)
            first = False
        ax_exp.set_xlabel("x"); ax_exp.set_ylabel("y"); ax_exp.set_zlabel("z")
        ax_exp.legend(loc="upper left", fontsize=8)
        ax_exp.grid(True, alpha=0.15)

        rot_axes = [fig_exp.add_subplot(gs[i + 1]) for i in range(3)]
        rot_labels = ["rx (rad)", "ry (rad)", "rz (rad)"]
        t_gt = np.arange(gt.shape[0])
        for ax_r, dim, lbl in zip(rot_axes, (3, 4, 5), rot_labels):
            if gt.shape[1] > dim:
                ax_r.plot(t_gt, gt[:, dim], color="#3b82f6", lw=1.5,
                          label="GT" if dim == 3 else None)
            for i, tr in enumerate(gen_batch[:5]):
                if tr.shape[1] > dim:
                    ax_r.plot(np.arange(tr.shape[0]), tr[:, dim],
                              color="#ef4444", lw=0.8, alpha=0.7, ls="--",
                              label=("Gen" if (dim == 3 and i == 0) else None))
            ax_r.set_ylabel(lbl, fontsize=9)
            ax_r.grid(True, alpha=0.15)
            ax_r.tick_params(labelsize=7)
        rot_axes[0].legend(loc="upper right", fontsize=7)

        ax_spd = fig_exp.add_subplot(gs[4])
        gt_spd = np.linalg.norm(np.diff(gt[:, 0:3], axis=0), axis=1)
        ax_spd.plot(np.arange(len(gt_spd)), gt_spd, color="#3b82f6", lw=1.5, label="GT")
        for i, tr in enumerate(gen_batch[:5]):
            gen_spd = np.linalg.norm(np.diff(tr[:, 0:3], axis=0), axis=1)
            ax_spd.plot(np.arange(len(gen_spd)), gen_spd,
                        color="#ef4444", lw=0.8, alpha=0.7, ls="--",
                        label=("Gen" if i == 0 else None))
        ax_spd.set_ylabel("|Δxyz| (m/step)", fontsize=9)
        ax_spd.grid(True, alpha=0.15)
        ax_spd.tick_params(labelsize=7)
        ax_spd.legend(loc="upper right", fontsize=7)

        ax_grip = fig_exp.add_subplot(gs[5])
        if gt.shape[1] > 6:
            ax_grip.plot(t_gt, gt[:, 6], color="#3b82f6", lw=1.5, label="GT")
        for i, tr in enumerate(gen_batch[:5]):
            if tr.shape[1] > 6:
                ax_grip.plot(np.arange(tr.shape[0]), tr[:, 6],
                             color="#ef4444", lw=0.8, alpha=0.7, ls="--",
                             label=("Gen" if i == 0 else None))
        ax_grip.set_ylabel("gripper (dim 6)", fontsize=9)
        ax_grip.set_xlabel("timestep", fontsize=9)
        ax_grip.grid(True, alpha=0.15)
        ax_grip.tick_params(labelsize=7)
        ax_grip.legend(loc="center right", fontsize=7)

        for ax_r in rot_axes + [ax_spd]:
            ax_r.set_xticklabels([])

        fig_exp.tight_layout()
        buf = io.BytesIO()
        fig_exp.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode()
        buf.close()
        plt.close(fig_exp)

        # Video -> base64 MP4
        vid_b64 = None
        sim_open = None
        sim_steps = None
        vid_path, vid_result = video_results.get(name, (None, None))
        if vid_path and os.path.isfile(vid_path):
            with open(vid_path, "rb") as vf:
                vid_b64 = base64.b64encode(vf.read()).decode()
            if vid_result:
                sim_open = round(vid_result.openness * 100, 1)
                sim_steps = vid_result.steps

        # GT anchor replay video (optional) -> base64 MP4
        gt_vid_b64 = None
        gt_sim_open = None
        gt_sim_steps = None
        if gt_video_results is not None:
            gt_vid_path, gt_vid_result = gt_video_results.get(name, (None, None))
            if gt_vid_path and os.path.isfile(gt_vid_path):
                with open(gt_vid_path, "rb") as vf:
                    gt_vid_b64 = base64.b64encode(vf.read()).decode()
                if gt_vid_result:
                    gt_sim_open = round(gt_vid_result.openness * 100, 1)
                    gt_sim_steps = gt_vid_result.steps

        # Action (state-injection) replay video (optional) -> base64 MP4
        act_vid_b64 = None
        act_sim_open = None
        act_sim_steps = None
        if action_video_results is not None:
            act_vid_path, act_vid_result = action_video_results.get(name, (None, None))
            if act_vid_path and os.path.isfile(act_vid_path):
                with open(act_vid_path, "rb") as vf:
                    act_vid_b64 = base64.b64encode(vf.read()).decode()
                if act_vid_result:
                    act_sim_open = round(act_vid_result.openness * 100, 1)
                    act_sim_steps = act_vid_result.steps

        entries[pct] = dict(
            label=target_info["label"],
            img=img_b64, vid=vid_b64,
            sim_open=sim_open, sim_steps=sim_steps,
            gt_vid=gt_vid_b64, gt_sim_open=gt_sim_open, gt_sim_steps=gt_sim_steps,
            act_vid=act_vid_b64, act_sim_open=act_sim_open, act_sim_steps=act_sim_steps,
        )

    pcts = sorted(entries.keys())
    if not pcts:
        return None
    default = 50 if 50 in entries else pcts[len(pcts) // 2]

    # --- Build HTML fragments ---
    img_tags, vid_tags, gt_vid_tags, act_vid_tags, info_tags = "", "", "", "", ""
    show_gt = gt_video_results is not None
    show_act = action_video_results is not None
    for p in pcts:
        e = entries[p]
        vis = "flex" if p == default else "none"
        img_tags += (
            f'<img id="img-{p}" class="media" '
            f'style="display:{vis}" '
            f'src="data:image/png;base64,{e["img"]}"/>\n')
        if e["vid"]:
            vid_tags += (
                f'<video id="vid-{p}" class="media" '
                f'style="display:{vis}" controls loop '
                f'src="data:video/mp4;base64,{e["vid"]}"></video>\n')
        else:
            vid_tags += (
                f'<div id="vid-{p}" class="media no-vid" '
                f'style="display:{vis}">No simulation video</div>\n')

        if show_gt:
            if e["gt_vid"]:
                gt_vid_tags += (
                    f'<video id="gtvid-{p}" class="media" '
                    f'style="display:{vis}" controls loop '
                    f'src="data:video/mp4;base64,{e["gt_vid"]}"></video>\n')
            else:
                gt_vid_tags += (
                    f'<div id="gtvid-{p}" class="media no-vid" '
                    f'style="display:{vis}">No GT replay video</div>\n')

        if show_act:
            if e["act_vid"]:
                act_vid_tags += (
                    f'<video id="actvid-{p}" class="media" '
                    f'style="display:{vis}" controls loop '
                    f'src="data:video/mp4;base64,{e["act_vid"]}"></video>\n')
            else:
                act_vid_tags += (
                    f'<div id="actvid-{p}" class="media no-vid" '
                    f'style="display:{vis}">No state replay video</div>\n')

        sim_html = ""
        if e["sim_open"] is not None:
            sim_html = (
                f'<div class="card accent">'
                f'<div class="card-label">Gen {metric_label}</div>'
                f'<div class="card-value">{e["sim_open"]}%</div></div>'
                f'<div class="card">'
                f'<div class="card-label">Gen Steps</div>'
                f'<div class="card-value">{e["sim_steps"]}</div></div>')
        gt_html = ""
        if show_gt and e["gt_sim_open"] is not None:
            gt_html = (
                f'<div class="card accent-gt">'
                f'<div class="card-label">GT {metric_label}</div>'
                f'<div class="card-value">{e["gt_sim_open"]}%</div></div>'
                f'<div class="card">'
                f'<div class="card-label">GT Steps</div>'
                f'<div class="card-value">{e["gt_sim_steps"]}</div></div>')
        act_html = ""
        if show_act and e["act_sim_open"] is not None:
            act_html = (
                f'<div class="card accent-act">'
                f'<div class="card-label">State {metric_label}</div>'
                f'<div class="card-value">{e["act_sim_open"]}%</div></div>'
                f'<div class="card">'
                f'<div class="card-label">State Steps</div>'
                f'<div class="card-value">{e["act_sim_steps"]}</div></div>')
        info_tags += (
            f'<div id="info-{p}" class="info-row" '
            f'style="display:{vis}">'
            f'<div class="card">'
            f'<div class="card-label">{slider_label}</div>'
            f'<div class="card-value">{e["label"]}</div></div>'
            f'{act_html}{gt_html}{sim_html}</div>\n')

    ticks = "".join(f'<span class="tick">{p}</span>' for p in pcts)
    pct_js = ",".join(str(p) for p in pcts)

    if show_gt:
        gt_section = (
            f'<div class="media-col">'
            f'<div class="media-label">{_L["gt"]}</div>{gt_vid_tags}'
            f'</div>'
        )
    else:
        gt_section = ""

    if show_act:
        act_section = (
            f'<div class="media-col">'
            f'<div class="media-label">{_L["act"]}</div>{act_vid_tags}'
            f'</div>'
        )
    else:
        act_section = ""

    # Tighten media width when 4 columns are shown (traj + act + gt + gen)
    n_cols = 2 + int(show_gt) + int(show_act)
    col_width_pct = {2: 48, 3: 32, 4: 23}.get(n_cols, 32)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:#0d1117;color:#c9d1d9;padding:28px 20px}}
.wrap{{max-width:1100px;margin:0 auto}}
h2{{text-align:center;color:#58a6ff;font-size:22px;margin-bottom:4px}}
.sub{{text-align:center;color:#8b949e;font-size:13px;margin-bottom:28px}}
.slider-box{{text-align:center;margin-bottom:24px}}
.pct-big{{font-size:48px;font-weight:800;color:#58a6ff;line-height:1.1}}
.pct-big small{{font-size:15px;font-weight:400;color:#8b949e;margin-left:6px}}
input[type=range]{{-webkit-appearance:none;width:82%;height:6px;
  background:#21262d;border-radius:3px;outline:none;margin:14px 0 4px}}
input[type=range]::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;
  height:22px;background:#58a6ff;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(88,166,255,.45)}}
.tick-row{{display:flex;justify-content:space-between;width:82%;margin:0 auto;
  font-size:11px;color:#484f58}}
.media-row{{display:flex;gap:16px;justify-content:center;align-items:flex-start;
  flex-wrap:wrap;margin-bottom:20px}}
.media{{max-width:500px;width:{col_width_pct}%;border-radius:10px;border:1px solid #30363d}}
video.media{{background:#161b22}}
.no-vid{{display:flex;align-items:center;justify-content:center;
  height:320px;color:#484f58;font-size:14px;background:#161b22;border-radius:10px;
  border:1px solid #30363d}}
.media-label{{text-align:center;font-size:12px;color:#8b949e;
  text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}}
.info-row{{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;
  padding:12px 20px;text-align:center;min-width:130px}}
.card-label{{font-size:11px;color:#8b949e;text-transform:uppercase;
  letter-spacing:.5px;margin-bottom:4px}}
.card-value{{font-size:22px;font-weight:700;color:#c9d1d9}}
.card.accent .card-value{{color:#3fb950}}
.card.accent-gt .card-value{{color:#58a6ff}}
.card.accent-act .card-value{{color:#f0883e}}
.media-col{{display:flex;flex-direction:column;align-items:center;width:{col_width_pct}%}}
.media-col .media{{width:100%}}
</style></head><body>
<div class="wrap">
<h2>{title}</h2>
<div class="sub">drag the slider to explore generated trajectories</div>

<div class="slider-box">
  <div class="pct-big"><span id="pv">{default}</span>%<small>{slider_label}</small></div>
  <input type="range" min="{pcts[0]}" max="{pcts[-1]}" step="10"
         value="{default}" oninput="go(this.value)">
  <div class="tick-row">{ticks}</div>
</div>

<div class="media-row">
<div class="media-col"><div class="media-label">Trajectory (3D)</div>{img_tags}</div>
{act_section}
{gt_section}
<div class="media-col"><div class="media-label">{_L["gen"]}</div>{vid_tags}</div>
</div>

<div style="display:flex;justify-content:center">
{info_tags}
</div>

</div>
<script>
var P=[{pct_js}];
function go(v){{
  document.getElementById('pv').textContent=v;
  P.forEach(function(p){{
    var show=p==v;
    ['img-','vid-','gtvid-','actvid-','info-'].forEach(function(pre){{
      var el=document.getElementById(pre+p);
      if(!el)return;
      el.style.display=show?(el.tagName==='DIV'?'flex':''):'none';
      if(el.tagName==='VIDEO'&&!show)el.pause();
    }});
  }});
}}
</script>
</body></html>"""
    return html


def build_action_vs_trajectory_html(
    entries,
    title="Action vs Trajectory Replay (GT)",
    metric_label="Openness",
):
    """Build a controller-debug explorer: action replay vs trajectory replay on GT demos.

    No model / no z0 / no quantiles. Slider iterates over a small set of
    ground-truth demos. For each demo, two videos are shown side by side:

      * Action State Replay — direct qpos injection from the demo's states.npz
        (env-deterministic ceiling, bypasses both controller and model).
      * Trajectory PD Replay — the PD controller tracking the demo's recorded
        end-effector waypoint trajectory.

    Any gap between the two metrics is the fault of the trajectory→action
    inversion inside the PD controller (or of how the trajectory was derived
    from the recorded action).

    Args:
        entries: list of dicts, one per demo. Each dict must contain:
            demo_idx (int)            - row index in the NPZ used as label/id
            ep_index (int|None)       - underlying episode index from meta
            gt_openness (float|None)  - openness recorded in the NPZ
            traj (np.ndarray)         - GT trajectory (T, D), used for the 3D plot
            action_vid_path (str|None)
            action_openness (float|None)
            action_steps (int|None)
            traj_vid_path (str|None)
            traj_openness (float|None)
            traj_steps (int|None)
        title: widget title.
        metric_label: label shown in the metric cards (e.g. "Openness").

    Returns:
        HTML string, or None if no entries.
    """
    if not entries:
        return None

    encoded = []
    for e in entries:
        traj = np.asarray(e["traj"])

        fig = plt.figure(figsize=(7, 8))
        gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1])
        ax3d = fig.add_subplot(gs[0], projection="3d")
        _plot_traj_3d(ax3d, traj, pos_cols=(0, 1, 2),
                      color="#3b82f6", lw=2.0, label="GT trajectory")
        ax3d.set_xlabel("x"); ax3d.set_ylabel("y"); ax3d.set_zlabel("z")
        ax3d.legend(loc="upper left", fontsize=8)
        ax3d.grid(True, alpha=0.15)

        ax_spd = fig.add_subplot(gs[1])
        spd = np.linalg.norm(np.diff(traj[:, 0:3], axis=0), axis=1)
        ax_spd.plot(np.arange(len(spd)), spd, color="#3b82f6", lw=1.5)
        ax_spd.set_ylabel("|Δxyz|/step", fontsize=9)
        ax_spd.grid(True, alpha=0.15)
        ax_spd.tick_params(labelsize=7)

        ax_grip = fig.add_subplot(gs[2])
        if traj.shape[1] > 6:
            ax_grip.plot(np.arange(traj.shape[0]), traj[:, 6],
                         color="#3b82f6", lw=1.5)
        ax_grip.set_ylabel("gripper (dim 6)", fontsize=9)
        ax_grip.set_xlabel("timestep", fontsize=9)
        ax_grip.grid(True, alpha=0.15)
        ax_grip.tick_params(labelsize=7)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode()
        buf.close()
        plt.close(fig)

        def _vid_b64(p):
            if p and os.path.isfile(p):
                with open(p, "rb") as vf:
                    return base64.b64encode(vf.read()).decode()
            return None

        encoded.append(dict(
            demo_idx=int(e["demo_idx"]),
            ep_index=e.get("ep_index"),
            gt_openness=e.get("gt_openness"),
            img=img_b64,
            act_vid=_vid_b64(e.get("action_vid_path")),
            act_open=e.get("action_openness"),
            act_steps=e.get("action_steps"),
            traj_vid=_vid_b64(e.get("traj_vid_path")),
            traj_open=e.get("traj_openness"),
            traj_steps=e.get("traj_steps"),
        ))

    ids = [e["demo_idx"] for e in encoded]
    by_id = {e["demo_idx"]: e for e in encoded}
    default = ids[len(ids) // 2]

    def _fmt_pct(v):
        return "—" if v is None else f"{round(v * 100, 1)}%"

    img_tags = vid_act_tags = vid_traj_tags = info_tags = ""
    for did in ids:
        e = by_id[did]
        vis = "flex" if did == default else "none"

        img_tags += (
            f'<img id="img-{did}" class="media" '
            f'style="display:{vis}" '
            f'src="data:image/png;base64,{e["img"]}"/>\n'
        )

        if e["act_vid"]:
            vid_act_tags += (
                f'<video id="actvid-{did}" class="media" '
                f'style="display:{vis}" controls loop '
                f'src="data:video/mp4;base64,{e["act_vid"]}"></video>\n'
            )
        else:
            vid_act_tags += (
                f'<div id="actvid-{did}" class="media no-vid" '
                f'style="display:{vis}">No action replay video</div>\n'
            )

        if e["traj_vid"]:
            vid_traj_tags += (
                f'<video id="trajvid-{did}" class="media" '
                f'style="display:{vis}" controls loop '
                f'src="data:video/mp4;base64,{e["traj_vid"]}"></video>\n'
            )
        else:
            vid_traj_tags += (
                f'<div id="trajvid-{did}" class="media no-vid" '
                f'style="display:{vis}">No trajectory replay video</div>\n'
            )

        ep_str = "" if e["ep_index"] is None else f" · ep{e['ep_index']}"
        info_tags += (
            f'<div id="info-{did}" class="info-row" style="display:{vis}">'
            f'<div class="card">'
            f'<div class="card-label">Demo</div>'
            f'<div class="card-value">{did}{ep_str}</div></div>'
            f'<div class="card">'
            f'<div class="card-label">GT {metric_label}</div>'
            f'<div class="card-value">{_fmt_pct(e["gt_openness"])}</div></div>'
            f'<div class="card accent-act">'
            f'<div class="card-label">Action {metric_label}</div>'
            f'<div class="card-value">{_fmt_pct(e["act_open"])}</div></div>'
            f'<div class="card">'
            f'<div class="card-label">Action Steps</div>'
            f'<div class="card-value">{e["act_steps"] if e["act_steps"] is not None else "—"}</div></div>'
            f'<div class="card accent-traj">'
            f'<div class="card-label">Traj {metric_label}</div>'
            f'<div class="card-value">{_fmt_pct(e["traj_open"])}</div></div>'
            f'<div class="card">'
            f'<div class="card-label">Traj Steps</div>'
            f'<div class="card-value">{e["traj_steps"] if e["traj_steps"] is not None else "—"}</div></div>'
            f'</div>\n'
        )

    ticks = "".join(f'<span class="tick">{i}</span>' for i in range(len(ids)))
    ids_js = ",".join(str(i) for i in ids)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:#0d1117;color:#c9d1d9;padding:28px 20px}}
.wrap{{max-width:1200px;margin:0 auto}}
h2{{text-align:center;color:#58a6ff;font-size:22px;margin-bottom:4px}}
.sub{{text-align:center;color:#8b949e;font-size:13px;margin-bottom:28px}}
.slider-box{{text-align:center;margin-bottom:24px}}
.pct-big{{font-size:42px;font-weight:800;color:#58a6ff;line-height:1.1}}
.pct-big small{{font-size:14px;font-weight:400;color:#8b949e;margin-left:6px}}
input[type=range]{{-webkit-appearance:none;width:70%;height:6px;
  background:#21262d;border-radius:3px;outline:none;margin:14px 0 4px}}
input[type=range]::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;
  height:22px;background:#58a6ff;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(88,166,255,.45)}}
.tick-row{{display:flex;justify-content:space-between;width:70%;margin:0 auto;
  font-size:11px;color:#484f58}}
.media-row{{display:flex;gap:16px;justify-content:center;align-items:flex-start;
  flex-wrap:wrap;margin-bottom:20px}}
.media{{max-width:520px;width:31%;border-radius:10px;border:1px solid #30363d}}
video.media{{background:#161b22}}
.no-vid{{display:flex;align-items:center;justify-content:center;
  height:320px;color:#484f58;font-size:14px;background:#161b22;border-radius:10px;
  border:1px solid #30363d}}
.media-label{{text-align:center;font-size:12px;color:#8b949e;
  text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}}
.media-col{{display:flex;flex-direction:column;align-items:center;width:31%}}
.media-col .media{{width:100%}}
.info-row{{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;
  padding:12px 18px;text-align:center;min-width:120px}}
.card-label{{font-size:11px;color:#8b949e;text-transform:uppercase;
  letter-spacing:.5px;margin-bottom:4px}}
.card-value{{font-size:20px;font-weight:700;color:#c9d1d9}}
.card.accent-act .card-value{{color:#f0883e}}
.card.accent-traj .card-value{{color:#3fb950}}
</style></head><body>
<div class="wrap">
<h2>{title}</h2>
<div class="sub">5 ground-truth demos &middot; action state replay vs PD trajectory replay</div>

<div class="slider-box">
  <div class="pct-big"><span id="pv">{ids.index(default)}</span><small>demo slot</small></div>
  <input type="range" min="0" max="{len(ids)-1}" step="1"
         value="{ids.index(default)}" oninput="go(this.value)">
  <div class="tick-row">{ticks}</div>
</div>

<div class="media-row">
<div class="media-col"><div class="media-label">GT Trajectory (3D)</div>{img_tags}</div>
<div class="media-col"><div class="media-label">Action State Replay</div>{vid_act_tags}</div>
<div class="media-col"><div class="media-label">Trajectory PD Replay</div>{vid_traj_tags}</div>
</div>

<div style="display:flex;justify-content:center">
{info_tags}
</div>

</div>
<script>
var IDS=[{ids_js}];
function go(slot){{
  slot=parseInt(slot);
  document.getElementById('pv').textContent=slot;
  IDS.forEach(function(d, i){{
    var show=(i==slot);
    ['img-','actvid-','trajvid-','info-'].forEach(function(pre){{
      var el=document.getElementById(pre+d);
      if(!el)return;
      el.style.display=show?(el.tagName==='DIV'?'flex':''):'none';
      if(el.tagName==='VIDEO'&&!show)el.pause();
    }});
  }});
}}
</script>
</body></html>"""
    return html


def build_composite_explorer_html(
    gen_data_a, gen_data_b,
    composite_video_results,
    title="Composite Explorer",
    slider_label_a="Door Openness",
    slider_label_b="Cube Placement",
    metric_label_a=None,
    metric_label_b=None,
):
    """Build interactive HTML widget with TWO independent sliders.

    Each slider controls one subtask's z0 scale independently.
    Videos correspond to all (z0_a x z0_b) combinations.

    Args:
        gen_data_a: Gen data from subtask A (provides target names/labels).
        gen_data_b: Gen data from subtask B (provides target names/labels).
        composite_video_results: dict from simulate_composite_videos:
            {(name_a, name_b): (mp4_path, (result_a, result_b))}.
        title: Widget title.
        slider_label_a: Label for subtask A slider.
        slider_label_b: Label for subtask B slider.
        metric_label_a: Label for subtask A sim result card (defaults to slider_label_a).
        metric_label_b: Label for subtask B sim result card (defaults to slider_label_b).

    Returns:
        HTML string, or None if no data.
    """
    if metric_label_a is None:
        metric_label_a = slider_label_a
    if metric_label_b is None:
        metric_label_b = slider_label_b

    targets_a = gen_data_a["targets"]
    targets_b = gen_data_b["targets"]

    # Collect unique quantile percentages present in results
    pcts_a = sorted(set(int(k[0][1:]) for k in composite_video_results.keys()))
    pcts_b = sorted(set(int(k[1][1:]) for k in composite_video_results.keys()))

    if not pcts_a or not pcts_b:
        return None

    # Encode all videos as base64
    vid_data = {}  # (pa, pb) -> {vid_b64, open_a, steps_a, open_b, steps_b}
    for (name_a, name_b), value in composite_video_results.items():
        if value is None or value[0] is None:
            continue
        mp4_path, (result_a, result_b) = value
        pa = int(name_a[1:])
        pb = int(name_b[1:])
        vid_b64 = None
        if mp4_path and os.path.isfile(mp4_path):
            with open(mp4_path, "rb") as vf:
                vid_b64 = base64.b64encode(vf.read()).decode()
        vid_data[(pa, pb)] = {
            "vid": vid_b64,
            "open_a": round(result_a.openness * 100, 1) if result_a else None,
            "steps_a": result_a.steps if result_a else None,
            "open_b": round(result_b.openness * 100, 1) if result_b else None,
            "steps_b": result_b.steps if result_b else None,
            "label_a": targets_a.get(name_a, {}).get("label", name_a),
            "label_b": targets_b.get(name_b, {}).get("label", name_b),
        }

    if not vid_data:
        return None

    default_a = 50 if 50 in pcts_a else pcts_a[len(pcts_a) // 2]
    default_b = 50 if 50 in pcts_b else pcts_b[len(pcts_b) // 2]

    # Build video elements for all (pa, pb) combos
    vid_tags = ""
    info_tags = ""
    for pa in pcts_a:
        for pb in pcts_b:
            e = vid_data.get((pa, pb))
            vis = "flex" if (pa == default_a and pb == default_b) else "none"
            vid_id = f"vid-{pa}-{pb}"
            info_id = f"info-{pa}-{pb}"

            if e and e["vid"]:
                vid_tags += (
                    f'<video id="{vid_id}" class="media" '
                    f'style="display:{vis}" controls loop '
                    f'src="data:video/mp4;base64,{e["vid"]}"></video>\n')
            else:
                vid_tags += (
                    f'<div id="{vid_id}" class="media no-vid" '
                    f'style="display:{vis}">No video</div>\n')

            # Info cards
            sim_html_a = ""
            sim_html_b = ""
            if e and e["open_a"] is not None:
                sim_html_a = (
                    f'<div class="card accent-a">'
                    f'<div class="card-label">{metric_label_a}</div>'
                    f'<div class="card-value">{e["open_a"]}%</div></div>'
                    f'<div class="card">'
                    f'<div class="card-label">Steps A</div>'
                    f'<div class="card-value">{e["steps_a"]}</div></div>')
            if e and e["open_b"] is not None:
                sim_html_b = (
                    f'<div class="card accent-b">'
                    f'<div class="card-label">{metric_label_b}</div>'
                    f'<div class="card-value">{e["open_b"]}%</div></div>'
                    f'<div class="card">'
                    f'<div class="card-label">Steps B</div>'
                    f'<div class="card-value">{e["steps_b"]}</div></div>')

            info_tags += (
                f'<div id="{info_id}" class="info-row" '
                f'style="display:{vis}">'
                f'{sim_html_a}{sim_html_b}</div>\n')

    ticks_a = "".join(f'<span class="tick">{p}</span>' for p in pcts_a)
    ticks_b = "".join(f'<span class="tick">{p}</span>' for p in pcts_b)
    pcts_a_js = ",".join(str(p) for p in pcts_a)
    pcts_b_js = ",".join(str(p) for p in pcts_b)
    step_a = min(pcts_a[i+1] - pcts_a[i] for i in range(len(pcts_a)-1)) if len(pcts_a) > 1 else 10
    step_b = min(pcts_b[i+1] - pcts_b[i] for i in range(len(pcts_b)-1)) if len(pcts_b) > 1 else 10

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:#0d1117;color:#c9d1d9;padding:28px 20px}}
.wrap{{max-width:1100px;margin:0 auto}}
h2{{text-align:center;color:#58a6ff;font-size:22px;margin-bottom:4px}}
.sub{{text-align:center;color:#8b949e;font-size:13px;margin-bottom:28px}}
.sliders{{display:flex;gap:40px;justify-content:center;margin-bottom:24px;flex-wrap:wrap}}
.slider-box{{flex:1;min-width:300px;max-width:450px;text-align:center}}
.slider-title{{font-size:12px;color:#8b949e;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px}}
.pct-big{{font-size:42px;font-weight:800;line-height:1.1}}
.pct-big.a{{color:#58a6ff}}
.pct-big.b{{color:#da70d6}}
.pct-big small{{font-size:14px;font-weight:400;color:#8b949e;margin-left:6px}}
input[type=range]{{-webkit-appearance:none;width:90%;height:6px;
  background:#21262d;border-radius:3px;outline:none;margin:14px 0 4px}}
input[type=range].slider-a::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;
  height:22px;background:#58a6ff;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(88,166,255,.45)}}
input[type=range].slider-b::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;
  height:22px;background:#da70d6;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(218,112,214,.45)}}
.tick-row{{display:flex;justify-content:space-between;width:90%;margin:0 auto;
  font-size:11px;color:#484f58}}
.media-row{{display:flex;gap:16px;justify-content:center;align-items:flex-start;
  flex-wrap:wrap;margin-bottom:20px}}
.media{{max-width:700px;width:100%;border-radius:10px;border:1px solid #30363d}}
video.media{{background:#161b22}}
.no-vid{{display:flex;align-items:center;justify-content:center;
  height:320px;color:#484f58;font-size:14px;background:#161b22;border-radius:10px;
  border:1px solid #30363d}}
.info-row{{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;
  padding:12px 20px;text-align:center;min-width:120px}}
.card-label{{font-size:11px;color:#8b949e;text-transform:uppercase;
  letter-spacing:.5px;margin-bottom:4px}}
.card-value{{font-size:22px;font-weight:700;color:#c9d1d9}}
.card.accent-a .card-value{{color:#58a6ff}}
.card.accent-b .card-value{{color:#da70d6}}
</style></head><body>
<div class="wrap">
<h2>{title}</h2>
<div class="sub">drag the sliders independently to explore scale combinations</div>

<div class="sliders">
  <div class="slider-box">
    <div class="slider-title">{slider_label_a}</div>
    <div class="pct-big a"><span id="pva">{default_a}</span>%</div>
    <input type="range" class="slider-a" min="{pcts_a[0]}" max="{pcts_a[-1]}"
           step="{step_a}" value="{default_a}" oninput="go()">
    <div class="tick-row">{ticks_a}</div>
  </div>
  <div class="slider-box">
    <div class="slider-title">{slider_label_b}</div>
    <div class="pct-big b"><span id="pvb">{default_b}</span>%</div>
    <input type="range" class="slider-b" min="{pcts_b[0]}" max="{pcts_b[-1]}"
           step="{step_b}" value="{default_b}" oninput="go()">
    <div class="tick-row">{ticks_b}</div>
  </div>
</div>

<div class="media-row">
{vid_tags}
</div>

<div style="display:flex;justify-content:center">
{info_tags}
</div>

</div>
<script>
var PA=[{pcts_a_js}], PB=[{pcts_b_js}];
var curA={default_a}, curB={default_b};

function snap(v, arr) {{
  var best=arr[0], d=Math.abs(v-best);
  for(var i=1;i<arr.length;i++){{
    var dd=Math.abs(v-arr[i]);
    if(dd<d){{best=arr[i];d=dd;}}
  }}
  return best;
}}

function go() {{
  var sa=document.querySelector('.slider-a');
  var sb=document.querySelector('.slider-b');
  var a=snap(parseInt(sa.value),PA);
  var b=snap(parseInt(sb.value),PB);
  sa.value=a; sb.value=b;
  document.getElementById('pva').textContent=a;
  document.getElementById('pvb').textContent=b;

  PA.forEach(function(pa){{
    PB.forEach(function(pb){{
      var show=(pa==a&&pb==b);
      var vel=document.getElementById('vid-'+pa+'-'+pb);
      var iel=document.getElementById('info-'+pa+'-'+pb);
      if(vel){{vel.style.display=show?'':'none';if(!show&&vel.tagName==='VIDEO')vel.pause();}}
      if(iel){{iel.style.display=show?'flex':'none';}}
    }});
  }});
  curA=a; curB=b;
}}
</script>
</body></html>"""
    return html


def build_triple_composite_explorer_html(
    gen_data_a, gen_data_b, gen_data_c,
    triple_video_results,
    title="Triple Composite Explorer",
    slider_label_a="Door Openness",
    slider_label_b="Cube A Placement",
    slider_label_c="Cube B Placement",
    metric_label_a=None,
    metric_label_b=None,
    metric_label_c=None,
):
    """Build interactive HTML widget with THREE independent sliders.

    Each slider controls one subtask's z0 scale independently.
    Videos correspond to all (z0_a x z0_b x z0_c) combinations.

    Args:
        gen_data_a/b/c: Gen data from each subtask.
        triple_video_results: dict from simulate_triple_composite_videos:
            {(name_a, name_b, name_c): (mp4_path, (result_a, result_b, result_c))}.
        title: Widget title.
        slider_label_a/b/c: Labels for each slider.
        metric_label_a/b/c: Labels for each sim result card.

    Returns:
        HTML string, or None if no data.
    """
    if metric_label_a is None:
        metric_label_a = slider_label_a
    if metric_label_b is None:
        metric_label_b = slider_label_b
    if metric_label_c is None:
        metric_label_c = slider_label_c

    targets_a = gen_data_a["targets"]
    targets_b = gen_data_b["targets"]
    targets_c = gen_data_c["targets"]

    pcts_a = sorted(set(int(k[0][1:]) for k in triple_video_results.keys()))
    pcts_b = sorted(set(int(k[1][1:]) for k in triple_video_results.keys()))
    pcts_c = sorted(set(int(k[2][1:]) for k in triple_video_results.keys()))

    if not pcts_a or not pcts_b or not pcts_c:
        return None

    # Encode all videos as base64
    vid_data = {}
    for (name_a, name_b, name_c), value in triple_video_results.items():
        if value is None or value[0] is None:
            continue
        mp4_path, (result_a, result_b, result_c) = value
        pa, pb, pc = int(name_a[1:]), int(name_b[1:]), int(name_c[1:])
        vid_b64 = None
        if mp4_path and os.path.isfile(mp4_path):
            with open(mp4_path, "rb") as vf:
                vid_b64 = base64.b64encode(vf.read()).decode()
        vid_data[(pa, pb, pc)] = {
            "vid": vid_b64,
            "open_a": round(result_a.openness * 100, 1) if result_a else None,
            "steps_a": result_a.steps if result_a else None,
            "open_b": round(result_b.openness * 100, 1) if result_b else None,
            "steps_b": result_b.steps if result_b else None,
            "open_c": round(result_c.openness * 100, 1) if result_c else None,
            "steps_c": result_c.steps if result_c else None,
        }

    if not vid_data:
        return None

    default_a = 50 if 50 in pcts_a else pcts_a[len(pcts_a) // 2]
    default_b = 50 if 50 in pcts_b else pcts_b[len(pcts_b) // 2]
    default_c = 50 if 50 in pcts_c else pcts_c[len(pcts_c) // 2]

    # Build video and info elements for all (pa, pb, pc) combos
    vid_tags = ""
    info_tags = ""
    for pa in pcts_a:
        for pb in pcts_b:
            for pc in pcts_c:
                e = vid_data.get((pa, pb, pc))
                vis = "flex" if (pa == default_a and pb == default_b and pc == default_c) else "none"
                vid_id = f"vid-{pa}-{pb}-{pc}"
                info_id = f"info-{pa}-{pb}-{pc}"

                if e and e["vid"]:
                    vid_tags += (
                        f'<video id="{vid_id}" class="media" '
                        f'style="display:{vis}" controls loop '
                        f'src="data:video/mp4;base64,{e["vid"]}"></video>\n')
                else:
                    vid_tags += (
                        f'<div id="{vid_id}" class="media no-vid" '
                        f'style="display:{vis}">No video</div>\n')

                sim_a = sim_b = sim_c = ""
                if e and e["open_a"] is not None:
                    sim_a = (
                        f'<div class="card accent-a">'
                        f'<div class="card-label">{metric_label_a}</div>'
                        f'<div class="card-value">{e["open_a"]}%</div></div>')
                if e and e["open_b"] is not None:
                    sim_b = (
                        f'<div class="card accent-b">'
                        f'<div class="card-label">{metric_label_b}</div>'
                        f'<div class="card-value">{e["open_b"]}%</div></div>')
                if e and e["open_c"] is not None:
                    sim_c = (
                        f'<div class="card accent-c">'
                        f'<div class="card-label">{metric_label_c}</div>'
                        f'<div class="card-value">{e["open_c"]}%</div></div>')

                info_tags += (
                    f'<div id="{info_id}" class="info-row" '
                    f'style="display:{vis}">'
                    f'{sim_a}{sim_b}{sim_c}</div>\n')

    ticks_a = "".join(f'<span class="tick">{p}</span>' for p in pcts_a)
    ticks_b = "".join(f'<span class="tick">{p}</span>' for p in pcts_b)
    ticks_c = "".join(f'<span class="tick">{p}</span>' for p in pcts_c)
    pcts_a_js = ",".join(str(p) for p in pcts_a)
    pcts_b_js = ",".join(str(p) for p in pcts_b)
    pcts_c_js = ",".join(str(p) for p in pcts_c)
    step_a = min(pcts_a[i+1] - pcts_a[i] for i in range(len(pcts_a)-1)) if len(pcts_a) > 1 else 10
    step_b = min(pcts_b[i+1] - pcts_b[i] for i in range(len(pcts_b)-1)) if len(pcts_b) > 1 else 10
    step_c = min(pcts_c[i+1] - pcts_c[i] for i in range(len(pcts_c)-1)) if len(pcts_c) > 1 else 10

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background:#0d1117;color:#c9d1d9;padding:28px 20px}}
.wrap{{max-width:1100px;margin:0 auto}}
h2{{text-align:center;color:#58a6ff;font-size:22px;margin-bottom:4px}}
.sub{{text-align:center;color:#8b949e;font-size:13px;margin-bottom:28px}}
.sliders{{display:flex;gap:24px;justify-content:center;margin-bottom:24px;flex-wrap:wrap}}
.slider-box{{flex:1;min-width:240px;max-width:340px;text-align:center}}
.slider-title{{font-size:12px;color:#8b949e;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px}}
.pct-big{{font-size:36px;font-weight:800;line-height:1.1}}
.pct-big.a{{color:#58a6ff}}
.pct-big.b{{color:#da70d6}}
.pct-big.c{{color:#3fb950}}
.pct-big small{{font-size:13px;font-weight:400;color:#8b949e;margin-left:6px}}
input[type=range]{{-webkit-appearance:none;width:90%;height:6px;
  background:#21262d;border-radius:3px;outline:none;margin:14px 0 4px}}
input[type=range].slider-a::-webkit-slider-thumb{{-webkit-appearance:none;width:20px;
  height:20px;background:#58a6ff;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(88,166,255,.45)}}
input[type=range].slider-b::-webkit-slider-thumb{{-webkit-appearance:none;width:20px;
  height:20px;background:#da70d6;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(218,112,214,.45)}}
input[type=range].slider-c::-webkit-slider-thumb{{-webkit-appearance:none;width:20px;
  height:20px;background:#3fb950;border-radius:50%;cursor:pointer;
  box-shadow:0 0 6px rgba(63,185,80,.45)}}
.tick-row{{display:flex;justify-content:space-between;width:90%;margin:0 auto;
  font-size:11px;color:#484f58}}
.media-row{{display:flex;gap:16px;justify-content:center;align-items:flex-start;
  flex-wrap:wrap;margin-bottom:20px}}
.media{{max-width:700px;width:100%;border-radius:10px;border:1px solid #30363d}}
video.media{{background:#161b22}}
.no-vid{{display:flex;align-items:center;justify-content:center;
  height:320px;color:#484f58;font-size:14px;background:#161b22;border-radius:10px;
  border:1px solid #30363d}}
.info-row{{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;
  padding:12px 20px;text-align:center;min-width:110px}}
.card-label{{font-size:11px;color:#8b949e;text-transform:uppercase;
  letter-spacing:.5px;margin-bottom:4px}}
.card-value{{font-size:22px;font-weight:700;color:#c9d1d9}}
.card.accent-a .card-value{{color:#58a6ff}}
.card.accent-b .card-value{{color:#da70d6}}
.card.accent-c .card-value{{color:#3fb950}}
</style></head><body>
<div class="wrap">
<h2>{title}</h2>
<div class="sub">drag the sliders independently to explore scale combinations</div>

<div class="sliders">
  <div class="slider-box">
    <div class="slider-title">{slider_label_a}</div>
    <div class="pct-big a"><span id="pva">{default_a}</span>%</div>
    <input type="range" class="slider-a" min="{pcts_a[0]}" max="{pcts_a[-1]}"
           step="{step_a}" value="{default_a}" oninput="go()">
    <div class="tick-row">{ticks_a}</div>
  </div>
  <div class="slider-box">
    <div class="slider-title">{slider_label_b}</div>
    <div class="pct-big b"><span id="pvb">{default_b}</span>%</div>
    <input type="range" class="slider-b" min="{pcts_b[0]}" max="{pcts_b[-1]}"
           step="{step_b}" value="{default_b}" oninput="go()">
    <div class="tick-row">{ticks_b}</div>
  </div>
  <div class="slider-box">
    <div class="slider-title">{slider_label_c}</div>
    <div class="pct-big c"><span id="pvc">{default_c}</span>%</div>
    <input type="range" class="slider-c" min="{pcts_c[0]}" max="{pcts_c[-1]}"
           step="{step_c}" value="{default_c}" oninput="go()">
    <div class="tick-row">{ticks_c}</div>
  </div>
</div>

<div class="media-row">
{vid_tags}
</div>

<div style="display:flex;justify-content:center">
{info_tags}
</div>

</div>
<script>
var PA=[{pcts_a_js}], PB=[{pcts_b_js}], PC=[{pcts_c_js}];

function snap(v, arr) {{
  var best=arr[0], d=Math.abs(v-best);
  for(var i=1;i<arr.length;i++){{
    var dd=Math.abs(v-arr[i]);
    if(dd<d){{best=arr[i];d=dd;}}
  }}
  return best;
}}

function go() {{
  var sa=document.querySelector('.slider-a');
  var sb=document.querySelector('.slider-b');
  var sc=document.querySelector('.slider-c');
  var a=snap(parseInt(sa.value),PA);
  var b=snap(parseInt(sb.value),PB);
  var c=snap(parseInt(sc.value),PC);
  sa.value=a; sb.value=b; sc.value=c;
  document.getElementById('pva').textContent=a;
  document.getElementById('pvb').textContent=b;
  document.getElementById('pvc').textContent=c;

  PA.forEach(function(pa){{
    PB.forEach(function(pb){{
      PC.forEach(function(pc){{
        var show=(pa==a&&pb==b&&pc==c);
        var vel=document.getElementById('vid-'+pa+'-'+pb+'-'+pc);
        var iel=document.getElementById('info-'+pa+'-'+pb+'-'+pc);
        if(vel){{vel.style.display=show?'':'none';if(!show&&vel.tagName==='VIDEO')vel.pause();}}
        if(iel){{iel.style.display=show?'flex':'none';}}
      }});
    }});
  }});
}}
</script>
</body></html>"""
    return html
