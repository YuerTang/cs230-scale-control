# Scale-controllable fridge-door opening from trajectories with weak visual labels (CS230 final project)

A trajectory variational autoencoder with one latent dimension reserved for *how far the door is opened*.
Given one demonstration ("anchor") and a requested openness, the model edits that latent, decodes a new end-effector trajectory, and a whole-body inverse-kinematics tracker executes it in RoboCasa/MuJoCo.
Openness labels for training and for the request-to-latent lookup come either from the simulator (privileged reference) or from a vision-language model that looks at the final camera frame (weak labels). Images are never model inputs in the proposed method.

All reported numbers are physical executions in simulation with the same tracker; failed executions count as failures.

## Layout

| path | content |
|---|---|
| `src/quantification_mit/` | library: model (`model_anchor.py`), trainer (`trainer_anchor.py`), scripted door opener and simulation helpers (`envs/robocasa/`) |
| `scripts/robocasa/cs230/` | data generation, dataset build, training, physical evaluation, baselines, labelling |
| `scripts/launchers/` | shell launchers that reproduce each experiment group |
| `configs/robocasa/cs230/` | flat YAML configs: experiment definition, door split, one file per trained model (`final_v1/`) |
| `data/cs230/cs230_v1/` | processed dataset (50 × 7 rows), normalisation statistics, label files, raw rollouts (`raw/`: per-rollout record and per-step series), frozen image features for the image-input ablation |
| `analysis/` | aggregated results (`results_all.json`, `.md`), figure scripts, figures (`figs/`) |

## Setup

Python 3.10, PyTorch 2.7, MuJoCo, robosuite 1.5.2 (commit `5ce6643f`), RoboCasa 1.0.1 (commit `456174f`) with its kitchen assets downloaded. See `docs/setup-kikai.md`.

```sh
pip install -e .          # installs the library from src/
```

## Reproduce

Run everything from the repository root.

```sh
# 1. data (already included; regenerates scripted rollouts and the processed files)
bash scripts/launchers/pipeline_cs230_synthetic.sh
# 2. train one model (5,000 epochs = 110,000 steps, about 40 minutes on one GPU)
python scripts/robocasa/cs230/train_anchor_edit.py --config configs/robocasa/cs230/final_v1/nopair_visual_s42.yaml
# 3. all models of the report, then physical evaluation
bash scripts/launchers/cs230_final_v1.sh
bash scripts/launchers/cs230_final_v1_eval.sh
bash scripts/launchers/cs230_retrieval_baseline.sh
# 4. tables and figures
python analysis/aggregate_all.py > analysis/results_all.md
python analysis/fig_main.py; python analysis/fig_sweep.py; python analysis/fig_dataset.py; python analysis/data_audit.py
```

Stored so that nothing has to be retrained to check a number:

- `models/cs230/`: final-epoch checkpoint and provenance file of every trained model (the fixed evaluation protocol uses the final epoch).
- `outputs/cs230/cs230_v1/final_v1/`: training curves of every run.
- `outputs/cs230/cs230_v1/eval/`: per-run summaries of the physical evaluations. `python analysis/aggregate_all.py` rebuilds `analysis/results_all.{json,md}` from them.
- `data/cs230/cs230_v1/frames/*_frames.npz`: the first and the last camera frame of every rollout (the last one is the image the vision-language model labelled). The full 51-frame files (905 MB) are not stored; `python scripts/robocasa/cs230/render_anchor_frames.py --splits train,val_seen,unseen_val` re-executes the stored rollouts and regenerates them.

Not stored: per-case evaluation logs (about 1 GB) and best-validation checkpoints; steps 2 and 3 recreate them.

Vision-language labels are included as files (`data/cs230/cs230_v1/visual_labels/`), so no API access is needed. To relabel, set `DASHSCOPE_API_KEY` in the environment and run `scripts/robocasa/cs230/vlm_label_full.py`.

## Data

- 16 refrigerator door models in one fixed kitchen: 14 for training, 1 unseen validation door, 1 unseen test door.
- 1,393 training demonstrations (100 independent scripted rollouts per door, 7 discarded), 208 seen-door validation, 459 seen-door test, 33 on the unseen validation door.
- Each row: 50 steps × 7 channels (position, rotation vector, gripper command) in the robot base frame.
- Normalisation statistics are computed from training rows only.

## Licenses and attribution

Code in this repository: MIT License (see `LICENSE`).
The dataset is derived from RoboCasa assets (CC BY 4.0, https://github.com/robocasa/robocasa). RoboCasa and robosuite code are MIT licensed; MuJoCo is Apache 2.0.

## Final report and held-out evaluation (added 2026-12-04)

- `report/` — LaTeX source of the final report (`main.tex`, NeurIPS style file, figures).
- Held-out test, run once after freezing (`outputs/cs230/cs230_v1/FROZEN.json` records the protocol and file hashes):
  `scripts/launchers/cs230_final_test.sh`; results in `outputs/cs230/cs230_v1/eval/final_test*/` and `outputs/cs230/cs230_v1/final_test_eval.log`.
- Subset-only label calibration (validation only, after the test): `scripts/robocasa/cs230/make_subset_labels.py`,
  `scripts/launchers/cs230_sublab.sh`; results in `outputs/cs230/cs230_v1/eval/sublab_v1/` and `outputs/cs230/cs230_v1/sublab_v1.log`.
- Latent intervention study: `analysis/intervene.py`, `analysis/latent_intervention.md`.
- Figures: `analysis/dataset_pipeline.py`, `analysis/architecture.py`, `analysis/failure_frames.md`.

Per-case evaluation records (`*.jsonl`) are not included because of their size.
