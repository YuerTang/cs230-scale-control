## Per-split statistics (raw units)

| split | rows | doors | openness mean ± sd | duration (s) mean [min, max] | x mean (sd) | y mean (sd) | z mean (sd) |
|---|---|---|---|---|---|---|---|
| training (14 doors) | 1393 | 14 | 0.500 ± 0.350 | 10.8 [8.5, 13.0] | 0.438 (0.099) | -0.025 (0.083) | 1.224 (0.107) |
| seen-door validation | 208 | 14 | 0.484 ± 0.369 | 10.8 [8.5, 12.9] | 0.440 (0.099) | -0.025 (0.087) | 1.224 (0.108) |
| unseen validation door | 33 | 1 | 0.498 ± 0.315 | 10.8 [8.7, 12.8] | 0.432 (0.095) | -0.020 (0.072) | 1.171 (0.046) |

## Each split after standardising with the training statistics

Mean of each standardised feature (0 = same as training) and ratio of its spread to training (1 = same).

| split | x | y | z | rx | ry | rz | grip |
|---|---|---|---|---|---|---|---|
| training (14 doors) | +0.00 / 1.00 | +0.00 / 1.00 | +0.00 / 1.00 | +0.00 / 1.00 | +0.00 / 1.00 | +0.00 / 1.00 | +0.00 / 1.00 |
| seen-door validation | +0.02 / 1.00 | +0.00 / 1.04 | +0.01 / 1.01 | -0.01 / 1.01 | -0.00 / 1.00 | -0.00 / 1.02 | -0.00 / 1.00 |
| unseen validation door | -0.06 / 0.96 | +0.06 / 0.86 | -0.49 / 0.42 | -0.08 / 0.94 | -0.01 / 1.00 | -0.04 / 0.92 | +0.00 / 1.00 |

## Statistics of reduced training subsets (recomputed per subset by the trainer)

| demos per door | demos | largest mean shift vs full (in full-data sd) | spread ratio range | matches checkpoint buffers |
|---|---|---|---|---|
| 2 | 28 | 0.09 | 0.99–1.08 | yes |
| 3 | 42 | 0.07 | 0.97–1.04 | yes |
| 5 | 70 | 0.08 | 0.98–1.07 | yes |
| 10 | 140 | 0.05 | 1.00–1.05 | yes |
| 18 | 252 | 0.02 | 0.99–1.03 | yes |
| 30 | 420 | 0.02 | 0.98–1.00 | yes |
| 50 | 700 | 0.02 | 0.99–1.00 | yes |
| all | 1393 | 0.00 | 1.00–1.00 | yes |

## Scripted-policy variation actually sampled (training demonstrations)

| factor | values |
|---|---|
| speed profile | ease_in 361, ease_out 342, linear 340, min_jerk 350 |
| pull duration (steps at 20 Hz) | 60.0 to 150.0, mean 105.4, sd 26.4 |
| grasp offset along handle (cm) | -2.0 to 2.0, mean -0.0, sd 1.2 |
| pre-grasp distance (cm) | 6.0 to 12.0, mean 9.0, sd 1.8 |
| lateral waypoint offset (cm) | -3.0 to 3.0, mean 0.0, sd 1.7 |
| wrist roll (deg) | -5.0 to 5.0, mean -0.0, sd 2.9 |

## Trajectory diversity (mean point-to-point distance between two end-effector paths, cm)

| comparison | median | 5th–95th percentile |
|---|---|---|
| same door, openness within 0.05 (speed profile, grasp and approach variation) | 3.6 | 1.5–9.7 |
| same door, openness below 0.2 vs above 0.8 (the scale factor) | 11.7 | 7.1–18.0 |
| mean path of different doors | 10.8 | 2.1–27.7 |
