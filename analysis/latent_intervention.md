# Latent intervention study (2026-12-03)

Decode only: no training, no simulation. For each of the 14 seen-door validation anchors, z1..31 and the anchor context are fixed and only z0 is moved from the 10th to the 90th percentile of the model's own training z0 (9 steps). Values are per seed (42 / 43 / 44), means over doors. Diagnostic: uses measured openness.

| metric | ranking, VLM labels (ours) | no ranking loss | ranking, measured labels |
|---|---|---|---|
| pull end moves (cm) | 43.22 / 42.67 / 42.77 | 43.41 / 41.35 / 42.05 | 43.34 / 42.94 / 43.80 |
| grasp point moves (cm) | 0.10 / 0.11 / 0.26 | 0.06 / 0.10 / 0.15 | 0.11 / 0.19 / 0.18 |
| pre-pull position (cm) | 0.12 / 0.14 / 0.13 | 0.09 / 0.09 / 0.12 | 0.12 / 0.11 / 0.11 |
| pre-pull orientation (deg) | 0.11 / 0.12 / 0.12 | 0.08 / 0.06 / 0.09 | 0.11 / 0.11 / 0.11 |
| largest reversal (cm) | 0.04 / 0.04 / 0.00 | 0.88 / 2.22 / 2.05 | 0.00 / 0.00 / 0.00 |
| doors strictly monotone | 0.86 / 0.93 / 1.00 | 0.43 / 0.29 / 0.21 | 1.00 / 1.00 / 1.00 |
| z0 variance explained by openness | 0.90 / 0.91 / 0.91 | 0.87 / 0.88 / 0.75 | 0.99 / 0.99 / 0.99 |
| extra from grasp + duration | 0.000 / 0.000 / 0.000 | 0.001 / 0.001 / 0.002 | 0.000 / 0.000 / 0.000 |
| end moves when z1..31 swapped (cm) | 0.02 / 0.01 / 0.02 | 0.04 / 0.11 / 0.07 | 0.06 / 0.04 / 0.04 |

**This shows** that changing only z0 moves the end of the pull by about 43 cm in every model, while the grasp point and the pre-pull motion move by about 0.1 cm and 0.1 degrees. On these preservation measures the model without the ranking loss is not worse. The ranking loss changes two other things: the decoded pull length responds monotonically to z0 (no-ranking models reverse by 0.9 to 2.2 cm somewhere along the sweep and are strictly monotone on only 3 to 6 of 14 doors), and the sign of z0 is the same in every seed (no-ranking: negative, negative, positive).

Caveat: the decoder also receives the anchor's pre-pull trajectory as context, which by itself keeps the pre-pull motion fixed in every model. Physical monotonicity was not re-tested here; test-split Spearman of requested vs achieved openness is 0.957/0.950/0.920 (ours) and 0.974/0.974/0.916 (no ranking).
