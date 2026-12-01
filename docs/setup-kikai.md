# Environment setup — kikai.csail.mit.edu (base machine from 2026-09-30)

Linux · RTX 5090 (32 GB, compute capability 12.0) · NVIDIA driver 595.71 (CUDA 13.2) · 32 cores · 60 GB RAM.
Everything below was run on kikai on 2026-09-30. The older macOS notes are in `docs/Robocasa/local-setup.md`.

## Layout

| what | where |
|---|---|
| conda env | `quantification` (`~/miniconda3/envs/quantification`, Python 3.11.16) |
| robosuite (master, editable) | `~/repos/robosuite` @ `5ce6643f` |
| robocasa (main, editable) | `~/repos/robocasa` @ `456174f` (robocasa 1.0.1) |
| kitchen assets (~10 GB) | `~/repos/robocasa/robocasa/models/assets/` |
| OpenFridge human demos | `data/robocasa_demos/v1.0/pretrain/atomic/OpenFridge/20250819/lerobot` (gitignored) |

## Steps

```bash
# 1. env
conda create -y -c conda-forge --override-channels -n quantification python=3.11
PY=~/miniconda3/envs/quantification/bin/python

# 2. simulators (RoboCasa's own instructions: robosuite master + robocasa main)
mkdir -p ~/repos && cd ~/repos
git clone https://github.com/ARISE-Initiative/robosuite && $PY -m pip install -e robosuite
git clone https://github.com/robocasa/robocasa        && $PY -m pip install -e robocasa

# 3. torch for the RTX 5090: robocasa's lerobot pulls torch 2.7.1+cu126, which has no
#    kernels for compute capability 12.0 ("no kernel image"). Same version, CUDA 12.8 build:
$PY -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple

# 4. robocasa macros + kitchen assets (the scripts prompt y/n)
cd ~/repos/robocasa
$PY -m robocasa.scripts.setup_macros
echo y | $PY -m robocasa.scripts.download_kitchen_assets

# 5. project + remaining deps
cd ~/Quantification-MIT
$PY -m pip install metaworld==3.0.0 matplotlib scikit-learn pytest
$PY -m pip install gymnasium==1.2.0      # same pin as the old requirements.txt
$PY -m pip install -e .

# 6. OpenFridge human demos (133 MB, from RoboCasa's Box registry)
D=data/robocasa_demos/v1.0/pretrain/atomic/OpenFridge/20250819
mkdir -p $D && curl -sSL -o $D/lerobot.tar \
  https://utexas.box.com/shared/static/8b1qfa4ql1zubpufz0xhobh9f8rslz1c.tar
tar -xf $D/lerobot.tar -C $D && rm $D/lerobot.tar
```

## Known, accepted conflict

`pip check` reports `lerobot 0.3.3 requires gymnasium<1.0.0` (lerobot comes in with robocasa);
`metaworld==3.0.0` needs gymnasium ≥ 1.0. **No file in `src/` or `scripts/` imports `lerobot`** (demo
parquet files are read with pandas), so pin `gymnasium==1.2.0` — the same as the old env.

## Differences from the old environment (read before comparing numbers)

The old env was effectively **robosuite 1.5.2** + a patched pre-RoboCasa365 robocasa (the repo already
needs 1.5.2-only features). `robosuite master` also reports `__version__ = "1.5.2"` — do not confuse it
with the release. `requirements.txt` (`robosuite==1.5.1`) is stale. Other version changes:
pandas 2.3.1 → 3.0.6, mujoco 3.3.6 → 3.3.1, scipy 1.16.0 → 1.15.3, torch 2.5.1 → 2.7.1. Not installed
(nothing imports them): mink, openai, python-dotenv, fancy_gym, mp_pytorch.

Behaviour changes found by a regression audit (2026-09-30):

| id | change | who is affected |
|---|---|---|
| R1 | Demo XMLs (collected before robosuite 5794d93d) have `mobile_forward` axis `0 1 0` / `mobile_side` `1 0 0`; freshly built kitchens have them the other way round. Painting demo qpos onto a **fresh** kitchen swaps base x/y. | `fridge_open._load_demo_state_at` (PD left-door split-state path). **Safe:** anything that rebuilds from the demo XML first — `scene.reset_to_demo_xml_and_state`, `evaluation/simulation.py` state replay |
| R2 | RoboCasa `Kitchen` now builds the sim lazily: `env.sim` is `None` until the first `reset()` (also `action_spec`). | `scripts/robocasa/record_dessert_upgrade_demo.py:155` (`BaseFreezer` before reset) — crashes |
| R3 | PandaOmron base now uses `JOINT_VELOCITY_LEGACY`: base velocity commands are rotated differently once yaw drifts, and are axis-correct on demo-XML models (were swapped before). | Anything that **commands** the base. Old raw-action replay numbers (e.g. "ep12 0.89", "ep42 0/0.40") may not reproduce. Zero base command (the action-chunk plan) is unaffected |
| R4 | RoboCasa365 kitchens enable multiccd collision; new layouts/assets. | Fresh-kitchen paths (`_reset_to_demo`, dessert collection). Demo-XML paths already carried the flag |
| R5 | In the demo XMLs `mobile_forward` is base-lateral, so the audit's "forward"/"side" travel columns are physically swapped. The "base frozen" verdict thresholds both, so it holds. | `scripts/robocasa/audit_demo_actions.py` labels only |

Rule: re-measure GT / raw-action replay ceilings on kikai before comparing any new controller number
to an old-machine number.

## Headless rendering

Use `MUJOCO_GL=egl` (the NVIDIA EGL library `libEGL_nvidia.so` is present).

## Verified on kikai (2026-09-30)

| check | result |
|---|---|
| torch on GPU | `2.7.1+cu128`, RTX 5090 (12, 0): matmul + Conv1d OK; `Conv1DBetaVAE(seq_len=50, feature_dim=7, condition_dim=3)` forward on CUDA OK |
| `pip check` | clean except the accepted lerobot/gymnasium note above |
| RoboCasa OpenFridge, `HYBRID_MOBILE_BASE` | action_spec 12-D (after reset); `scene.reset_to_demo_xml_and_state` on ep65 restores qpos **exactly**; `doors.door_addrs` finds both doors; zero command for 20 steps → hand drift 0.4 mm; headless EGL frame renders the demo's start scene. *Scope: zero commands on a demo-XML reset only — R1–R3 paths not exercised* |
| RoboCasa WBIK (`whole_body_ik._make_env_wbik`) | builds and resets on robosuite master (11-D action) |
| MetaWorld (`gym.make("Meta-World/MT1", env_name="door-open-v3", render_mode="rgb_array")`) | step + render (480×480) + close OK with `MUJOCO_GL=egl` |
| demo audit | `scripts/robocasa/audit_demo_actions.py` on the downloaded OpenFridge demos (report in `scratch/2026-09-30-action-chunk-vae/audit/`) |

Not yet on kikai: the old `data/trajectories/*.npz` (V5 etc.) and `models/` checkpoints — regenerate from
the demos (`scripts/robocasa/convert_fridge_leftright.py --frame base`, `scripts/resample.py`, `scripts/split.py`,
`scripts/robocasa/extract_handle_pose.py`) or copy from the old machine.

## Codex second opinion: give its sandbox repo access (one-time, needs sudo)

Codex CLI 0.156 runs shell commands inside bubblewrap, even in `--sandbox read-only`. Ubuntu 24.04
blocks unprivileged user namespaces for unconfined programs (`kernel.apparmor_restrict_unprivileged_userns = 1`),
so Codex fails with `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted` and cannot read any file.
The legacy Landlock mode also requires bubblewrap now. The fix is to allow namespaces for `/usr/bin/bwrap` only:

```bash
sudo tee /etc/apparmor.d/bwrap >/dev/null <<'PROFILE'
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
PROFILE
sudo apparmor_parser -r /etc/apparmor.d/bwrap

# check: must print the first 3 lines of setup.py
cd ~/Quantification-MIT && codex exec --sandbox read-only --skip-git-repo-check "Run: head -3 setup.py"
```

Also required (already applied): `.claude/scripts/codex-consult.sh` uses `mktemp -t name.XXXXXX` — the
Linux `mktemp` rejects templates without X's. That file is gitignored (Propel-installed).
