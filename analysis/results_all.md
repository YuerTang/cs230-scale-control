| lane | kind | input | train labels | rank w | edit w | n train | lookup labels | lookup | seed | seen | seen MAE | seen failures | R066 | z0 r | val recon |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| direct_exact_s42 | direct | T | simulator | 0 | 0 | 1393 | none | none: requested openness | 42 | 152/154 | 0.027 | contact_lost 2 | 11/11 | - | 0.055 |
| direct_exact_s43 | direct | T | simulator | 0 | 0 | 1393 | none | none: requested openness | 43 | 153/154 | 0.026 | contact_lost 1 | 11/11 | - | 0.057 |
| direct_exact_s44 | direct | T | simulator | 0 | 0 | 1393 | none | none: requested openness | 44 | 152/154 | 0.027 | contact_lost 1, reach_limit 1 | 11/11 | - | 0.048 |
| direct_visual_n2_s42 | direct | T | visual | 0 | 0 | 28 | none | none: requested openness | 42 | 43/154 | 0.223 | scale_error 60, grasp_failure 20, contact_lost 31 | 5/11 | - | 0.147 |
| direct_visual_n3_s42 | direct | T | visual | 0 | 0 | 42 | none | none: requested openness | 42 | 59/154 | 0.209 | scale_error 61, contact_lost 13, reach_limit 1, grasp_failure 20 | 10/11 | - | 0.159 |
| direct_visual_n5_s42 | direct | T | visual | 0 | 0 | 70 | none | none: requested openness | 42 | 79/154 | 0.162 | scale_error 46, reach_limit 1, grasp_failure 3, contact_lost 25 | 7/11 | - | 0.110 |
| direct_visual_n10_s42 | direct | T | visual | 0 | 0 | 140 | none | none: requested openness | 42 | 105/154 | 0.082 | scale_error 44, grasp_failure 2, contact_lost 3 | 8/11 | - | 0.098 |
| direct_visual_n18_s42 | direct | T | visual | 0 | 0 | 252 | none | none: requested openness | 42 | 101/154 | 0.110 | contact_lost 13, scale_error 40 | 6/11 | - | 0.072 |
| direct_visual_n30_s42 | direct | T | visual | 0 | 0 | 420 | none | none: requested openness | 42 | 120/154 | 0.068 | scale_error 31, reach_limit 3 | 11/11 | - | 0.070 |
| direct_visual_n50_s42 | direct | T | visual | 0 | 0 | 700 | none | none: requested openness | 42 | 104/154 | 0.084 | scale_error 48, reach_limit 2 | 9/11 | - | 0.066 |
| direct_visual_s42 | direct | T | visual | 0 | 0 | 1393 | none | none: requested openness | 42 | 105/154 | 0.079 | reach_limit 3, scale_error 46 | 9/11 | - | 0.064 |
| direct_visual_s43 | direct | T | visual | 0 | 0 | 1393 | none | none: requested openness | 43 | 106/154 | 0.081 | scale_error 45, reach_limit 3 | 9/11 | - | 0.055 |
| direct_visual_s44 | direct | T | visual | 0 | 0 | 1393 | none | none: requested openness | 44 | 102/154 | 0.082 | scale_error 49, reach_limit 3 | 11/11 | - | 0.062 |
| nopair_levels11_s42 | latent edit | T | levels11 | 1 | 0 | 1393 | levels11 | median z0 in a window ar | 42 | 153/154 | 0.028 | scale_error 1 | 11/11 | +0.99 | 0.037 |
| nopair_levels11_s42_q | latent edit | T | levels11 | 1 | 0 | 1393 | levels11 | quantile matching: targe | 42 | 152/154 | 0.027 | scale_error 2 | 11/11 | +0.99 | 0.037 |
| nopair_levels3_s42 | latent edit | T | levels3 | 1 | 0 | 1393 | levels3 | median z0 in a window ar | 42 | 84/154 | 0.101 | scale_error 70 | 6/11 | +0.93 | 0.008 |
| nopair_levels3_s42_q | latent edit | T | levels3 | 1 | 0 | 1393 | levels3 | quantile matching: targe | 42 | 139/154 | 0.045 | scale_error 14, contact_lost 1 | 11/11 | +0.93 | 0.008 |
| nopair_levels5_s42 | latent edit | T | levels5 | 1 | 0 | 1393 | levels5 | median z0 in a window ar | 42 | 120/154 | 0.063 | scale_error 34 | 9/11 | +0.97 | 0.014 |
| nopair_levels5_s42_q | latent edit | T | levels5 | 1 | 0 | 1393 | levels5 | quantile matching: targe | 42 | 147/154 | 0.042 | reach_limit 2, scale_error 5 | 11/11 | +0.97 | 0.014 |
| nopair_noise010_s42 | latent edit | T | noise010 | 1 | 0 | 1393 | noise010 | median z0 in a window ar | 42 | 127/154 | 0.059 | scale_error 23, reach_limit 2, contact_lost 2 | 10/11 | +0.97 | 0.055 |
| nopair_noise010_s42_q | latent edit | T | noise010 | 1 | 0 | 1393 | noise010 | quantile matching: targe | 42 | 127/154 | 0.061 | scale_error 25, contact_lost 2 | 10/11 | +0.97 | 0.055 |
| nopair_noise020_s42 | latent edit | T | noise020 | 1 | 0 | 1393 | noise020 | median z0 in a window ar | 42 | 91/154 | 0.102 | scale_error 60, reach_limit 3 | 7/11 | +0.88 | 0.073 |
| nopair_noise020_s42_q | latent edit | T | noise020 | 1 | 0 | 1393 | noise020 | quantile matching: targe | 42 | 98/154 | 0.099 | scale_error 54, contact_lost 1, reach_limit 1 | 3/11 | +0.88 | 0.073 |
| exact_s42_quantile | latent edit | T | simulator | 1 | 1 | 1393 | None | quantile matching: targe | 42 | 128/154 | 0.105 | scale_error 9, contact_lost 12, grasp_failure 4, reach_limit 1 | 10/11 | +0.99 | 0.024 |
| exact_s43 | latent edit | T | simulator | 1 | 1 | 1393 | None | median z0 in a window ar | 43 | 140/154 | 0.068 | scale_error 7, contact_lost 7 | 11/11 | +0.99 | 0.035 |
| exact_s43_q | latent edit | T | simulator | 1 | 1 | 1393 | None | quantile matching: targe | 43 | 147/154 | 0.050 | scale_error 1, contact_lost 5, reach_limit 1 | 11/11 | +0.99 | 0.035 |
| exact_s44 | latent edit | T | simulator | 1 | 1 | 1393 | None | median z0 in a window ar | 44 | 143/154 | 0.056 | scale_error 7, contact_lost 3, grasp_failure 1 | 11/11 | +0.99 | 0.020 |
| exact_s44_q | latent edit | T | simulator | 1 | 1 | 1393 | None | quantile matching: targe | 44 | 142/154 | 0.060 | scale_error 5, contact_lost 5, grasp_failure 2 | 11/11 | +0.99 | 0.020 |
| norank_s43 | latent edit | T | simulator | 0 | 1 | 1393 | None | median z0 in a window ar | 43 | 88/154 | 0.102 | scale_error 66 | 6/11 | -0.14 | 0.011 |
| norank_s44 | latent edit | T | simulator | 0 | 1 | 1393 | None | median z0 in a window ar | 44 | 132/154 | 0.073 | scale_error 19, contact_lost 3 | 9/11 | -0.87 | 0.014 |
| nopair_norank_n2_s42 | latent edit | T | simulator | 0 | 0 | 28 | simulator | median z0 in a window ar | 42 | 44/154 | 0.255 | scale_error 48, contact_lost 26, grasp_failure 36 | 5/11 | -0.96 | 0.126 |
| nopair_rank_n2_s42 | latent edit | T | simulator | 1 | 0 | 28 | simulator | median z0 in a window ar | 42 | 69/154 | 0.231 | scale_error 30, contact_lost 11, grasp_failure 44 | 8/11 | +0.99 | 0.117 |
| nopair_rank_n2_s42_q | latent edit | T | simulator | 1 | 0 | 28 | simulator | quantile matching: targe | 42 | 69/154 | 0.233 | scale_error 27, contact_lost 13, grasp_failure 45 | 10/11 | +0.99 | 0.117 |
| nopair_norank_n3_s42 | latent edit | T | simulator | 0 | 0 | 42 | simulator | median z0 in a window ar | 42 | 75/154 | 0.167 | scale_error 34, grasp_failure 17, contact_lost 28 | 7/11 | +0.95 | 0.076 |
| nopair_rank_n3_s42 | latent edit | T | simulator | 1 | 0 | 42 | simulator | median z0 in a window ar | 42 | 123/154 | 0.112 | scale_error 5, contact_lost 13, grasp_failure 11, reach_limit 2 | 11/11 | +0.99 | 0.105 |
| nopair_rank_n3_s42_q | latent edit | T | simulator | 1 | 0 | 42 | simulator | quantile matching: targe | 42 | 102/154 | 0.131 | scale_error 29, contact_lost 9, grasp_failure 12, reach_limit 2 | 9/11 | +0.99 | 0.105 |
| exact_n5_s42 | latent edit | T | simulator | 1 | 1 | 70 | simulator | median z0 in a window ar | 42 | 134/154 | 0.094 | scale_error 6, contact_lost 9, reach_limit 1, grasp_failure 4 | 8/11 | +0.99 | 0.123 |
| exact_n5_s42_q | latent edit | T | simulator | 1 | 1 | 70 | simulator | quantile matching: targe | 42 | 108/154 | 0.103 | scale_error 33, contact_lost 10, reach_limit 1, grasp_failure 2 | 7/11 | +0.99 | 0.123 |
| nopair_norank_n5_s42 | latent edit | T | simulator | 0 | 0 | 70 | simulator | median z0 in a window ar | 42 | 93/154 | 0.102 | scale_error 39, reach_limit 1, grasp_failure 9, contact_lost 12 | 8/11 | -0.95 | 0.055 |
| nopair_norank_n5_s43 | latent edit | T | simulator | 0 | 0 | 70 | simulator | median z0 in a window ar | 43 | 89/154 | 0.114 | scale_error 41, contact_lost 21, grasp_failure 3 | 9/11 | -0.96 | 0.051 |
| nopair_norank_n5_s44 | latent edit | T | simulator | 0 | 0 | 70 | simulator | median z0 in a window ar | 44 | 82/154 | 0.137 | scale_error 49, grasp_failure 11, contact_lost 12 | 7/11 | -0.94 | 0.050 |
| nopair_rank_n5_s42 | latent edit | T | simulator | 1 | 0 | 70 | simulator | median z0 in a window ar | 42 | 110/154 | 0.122 | scale_error 15, reach_limit 2, contact_lost 15, grasp_failure 12 | 9/11 | +1.00 | 0.076 |
| nopair_rank_n5_s42_q | latent edit | T | simulator | 1 | 0 | 70 | simulator | quantile matching: targe | 42 | 94/154 | 0.129 | scale_error 31, reach_limit 3, contact_lost 15, grasp_failure 11 | 9/11 | +1.00 | 0.076 |
| nopair_rank_n5_s43 | latent edit | T | simulator | 1 | 0 | 70 | simulator | median z0 in a window ar | 43 | 121/154 | 0.088 | scale_error 15, reach_limit 3, contact_lost 12, grasp_failure 3 | 11/11 | +1.00 | 0.068 |
| nopair_rank_n5_s43_q | latent edit | T | simulator | 1 | 0 | 70 | simulator | quantile matching: targe | 43 | 98/154 | 0.103 | scale_error 37, reach_limit 3, contact_lost 14, grasp_failure 2 | 9/11 | +1.00 | 0.068 |
| nopair_rank_n5_s44 | latent edit | T | simulator | 1 | 0 | 70 | simulator | median z0 in a window ar | 44 | 103/154 | 0.131 | scale_error 11, reach_limit 1, contact_lost 17, grasp_failure 22 | 9/11 | +1.00 | 0.070 |
| nopair_rank_n5_s44_q | latent edit | T | simulator | 1 | 0 | 70 | simulator | quantile matching: targe | 44 | 80/154 | 0.145 | scale_error 33, reach_limit 1, contact_lost 18, grasp_failure 22 | 6/11 | +1.00 | 0.070 |
| norank_n5_s42 | latent edit | T | simulator | 0 | 1 | 70 | simulator | median z0 in a window ar | 42 | 86/154 | 0.151 | scale_error 45, contact_lost 13, grasp_failure 10 | 5/11 | +0.89 | 0.097 |
| nopair_norank_n10_s42 | latent edit | T | simulator | 0 | 0 | 140 | simulator | median z0 in a window ar | 42 | 113/154 | 0.108 | scale_error 27, contact_lost 14 | 9/11 | -0.92 | 0.024 |
| nopair_rank_n10_s42 | latent edit | T | simulator | 1 | 0 | 140 | simulator | median z0 in a window ar | 42 | 143/154 | 0.050 | scale_error 6, contact_lost 3, reach_limit 1, grasp_failure 1 | 11/11 | +1.00 | 0.062 |
| nopair_rank_n10_s42_q | latent edit | T | simulator | 1 | 0 | 140 | simulator | quantile matching: targe | 42 | 141/154 | 0.049 | scale_error 5, contact_lost 7, reach_limit 1 | 11/11 | +1.00 | 0.062 |
| exact_n18_s42 | latent edit | T | simulator | 1 | 1 | 252 | simulator | median z0 in a window ar | 42 | 138/154 | 0.083 | contact_lost 12, scale_error 4 | 11/11 | +0.99 | 0.083 |
| exact_n18_s42_q | latent edit | T | simulator | 1 | 1 | 252 | simulator | quantile matching: targe | 42 | 138/154 | 0.099 | grasp_failure 7, contact_lost 9 | 9/11 | +0.99 | 0.083 |
| nopair_norank_n18_s42 | latent edit | T | simulator | 0 | 0 | 252 | simulator | median z0 in a window ar | 42 | 131/154 | 0.062 | grasp_failure 1, scale_error 21, contact_lost 1 | 10/11 | -0.91 | 0.019 |
| nopair_rank_n18_s42 | latent edit | T | simulator | 1 | 0 | 252 | simulator | median z0 in a window ar | 42 | 143/154 | 0.060 | contact_lost 6, scale_error 5 | 11/11 | +1.00 | 0.054 |
| nopair_rank_n18_s42_q | latent edit | T | simulator | 1 | 0 | 252 | simulator | quantile matching: targe | 42 | 144/154 | 0.053 | contact_lost 6, scale_error 4 | 11/11 | +1.00 | 0.054 |
| norank_n18_s42 | latent edit | T | simulator | 0 | 1 | 252 | simulator | median z0 in a window ar | 42 | 114/154 | 0.100 | scale_error 32, contact_lost 5, grasp_failure 3 | 8/11 | +0.90 | 0.077 |
| nopair_norank_n30_s42 | latent edit | T | simulator | 0 | 0 | 420 | simulator | median z0 in a window ar | 42 | 135/154 | 0.055 | scale_error 17, contact_lost 2 | 9/11 | +0.92 | 0.015 |
| nopair_rank_n30_s42 | latent edit | T | simulator | 1 | 0 | 420 | simulator | median z0 in a window ar | 42 | 144/154 | 0.056 | reach_limit 2, contact_lost 6, scale_error 2 | 11/11 | +1.00 | 0.055 |
| nopair_rank_n30_s42_q | latent edit | T | simulator | 1 | 0 | 420 | simulator | quantile matching: targe | 42 | 143/154 | 0.067 | reach_limit 1, contact_lost 6, scale_error 4 | 11/11 | +1.00 | 0.055 |
| nopair_norank_n50_s42 | latent edit | T | simulator | 0 | 0 | 700 | simulator | median z0 in a window ar | 42 | 142/154 | 0.045 | scale_error 12 | 11/11 | -0.91 | 0.012 |
| nopair_rank_n50_s42 | latent edit | T | simulator | 1 | 0 | 700 | simulator | median z0 in a window ar | 42 | 153/154 | 0.025 | reach_limit 1 | 11/11 | +1.00 | 0.053 |
| nopair_rank_n50_s42_q | latent edit | T | simulator | 1 | 0 | 700 | simulator | quantile matching: targe | 42 | 149/154 | 0.041 | reach_limit 2, scale_error 2, contact_lost 1 | 11/11 | +1.00 | 0.053 |
| nopair_norank_s42 | latent edit | T | simulator | 0 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 143/154 | 0.046 | scale_error 11 | 10/11 | -0.93 | 0.007 |
| nopair_norank_s43 | latent edit | T | simulator | 0 | 0 | 1393 | simulator | median z0 in a window ar | 43 | 143/154 | 0.044 | scale_error 11 | 10/11 | -0.94 | 0.009 |
| nopair_norank_s44 | latent edit | T | simulator | 0 | 0 | 1393 | simulator | median z0 in a window ar | 44 | 136/154 | 0.050 | scale_error 18 | 11/11 | +0.86 | 0.008 |
| nopair_rank_fixm_s42 | latent edit | T | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 152/154 | 0.030 | contact_lost 1, reach_limit 1 | 11/11 | +1.00 | 0.059 |
| nopair_rank_fixm_s42_q | latent edit | T | simulator | 1 | 0 | 1393 | simulator | quantile matching: targe | 42 | 152/154 | 0.030 | contact_lost 1, reach_limit 1 | 11/11 | +1.00 | 0.059 |
| nopair_rank_s42 | latent edit | T | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 153/154 | 0.036 | scale_error 1 | 11/11 | +1.00 | 0.054 |
| nopair_rank_s42_q | latent edit | T | simulator | 1 | 0 | 1393 | simulator | quantile matching: targe | 42 | 153/154 | 0.037 | reach_limit 1 | 11/11 | +1.00 | 0.054 |
| nopair_rank_s43 | latent edit | T | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 43 | 152/154 | 0.032 | reach_limit 1, contact_lost 1 | 11/11 | +1.00 | 0.048 |
| nopair_rank_s43_q | latent edit | T | simulator | 1 | 0 | 1393 | simulator | quantile matching: targe | 43 | 150/154 | 0.033 | scale_error 2, reach_limit 1, contact_lost 1 | 11/11 | +1.00 | 0.048 |
| nopair_rank_s44 | latent edit | T | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 44 | 153/154 | 0.028 | reach_limit 1 | 11/11 | +1.00 | 0.051 |
| nopair_rank_s44_q | latent edit | T | simulator | 1 | 0 | 1393 | simulator | quantile matching: targe | 44 | 154/154 | 0.029 |  | 11/11 | +1.00 | 0.051 |
| nopair_rank_tv_s42 | latent edit | TV | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 153/154 | 0.031 | reach_limit 1 | 11/11 | +1.00 | 0.057 |
| nopair_rank_tv_s42_q | latent edit | TV | simulator | 1 | 0 | 1393 | simulator | quantile matching: targe | 42 | 152/154 | 0.030 | scale_error 1, reach_limit 1 | 11/11 | +1.00 | 0.057 |
| nopair_norank_n2_s42_q | latent edit | T | simulator | 0 | 0 | 28 | visual | quantile matching: targe | 42 | 42/154 | 0.261 | scale_error 49, contact_lost 25, grasp_failure 38 | 6/11 | -0.96 | 0.126 |
| nopair_norank_n2_s42_vis | latent edit | T | simulator | 0 | 0 | 28 | visual | median z0 in a window ar | 42 | 42/154 | 0.259 | scale_error 48, contact_lost 29, grasp_failure 35 | 5/11 | -0.96 | 0.126 |
| nopair_norank_n3_s42_q | latent edit | T | simulator | 0 | 0 | 42 | visual | quantile matching: targe | 42 | 57/154 | 0.180 | scale_error 58, grasp_failure 18, contact_lost 21 | 8/11 | +0.95 | 0.076 |
| nopair_norank_n3_s42_vis | latent edit | T | simulator | 0 | 0 | 42 | visual | median z0 in a window ar | 42 | 62/154 | 0.187 | scale_error 51, grasp_failure 18, contact_lost 23 | 8/11 | +0.95 | 0.076 |
| nopair_norank_n5_s42_q | latent edit | T | simulator | 0 | 0 | 70 | visual | quantile matching: targe | 42 | 90/154 | 0.101 | scale_error 44, grasp_failure 7, contact_lost 13 | 5/11 | -0.95 | 0.055 |
| nopair_norank_n5_s42_vis | latent edit | T | simulator | 0 | 0 | 70 | visual | median z0 in a window ar | 42 | 87/154 | 0.112 | scale_error 46, reach_limit 1, contact_lost 12, grasp_failure 8 | 6/11 | -0.95 | 0.055 |
| nopair_norank_n5_s43_q | latent edit | T | simulator | 0 | 0 | 70 | visual | quantile matching: targe | 43 | 82/154 | 0.128 | scale_error 47, contact_lost 22, grasp_failure 3 | 8/11 | -0.96 | 0.051 |
| nopair_norank_n5_s43_vis | latent edit | T | simulator | 0 | 0 | 70 | visual | median z0 in a window ar | 43 | 80/154 | 0.128 | scale_error 46, contact_lost 24, grasp_failure 4 | 7/11 | -0.96 | 0.051 |
| nopair_norank_n5_s44_q | latent edit | T | simulator | 0 | 0 | 70 | visual | quantile matching: targe | 44 | 96/154 | 0.124 | scale_error 36, grasp_failure 9, contact_lost 13 | 6/11 | -0.94 | 0.050 |
| nopair_norank_n5_s44_vis | latent edit | T | simulator | 0 | 0 | 70 | visual | median z0 in a window ar | 44 | 85/154 | 0.141 | scale_error 48, grasp_failure 11, contact_lost 10 | 5/11 | -0.94 | 0.050 |
| norank_n5_s42_q | latent edit | T | simulator | 0 | 1 | 70 | visual | quantile matching: targe | 42 | 79/154 | 0.176 | scale_error 50, contact_lost 15, grasp_failure 10 | 5/11 | +0.89 | 0.097 |
| norank_n5_s42_vis | latent edit | T | simulator | 0 | 1 | 70 | visual | median z0 in a window ar | 42 | 79/154 | 0.170 | scale_error 52, contact_lost 13, grasp_failure 10 | 7/11 | +0.89 | 0.097 |
| nopair_norank_n10_s42_q | latent edit | T | simulator | 0 | 0 | 140 | visual | quantile matching: targe | 42 | 109/154 | 0.122 | scale_error 26, contact_lost 19 | 11/11 | -0.92 | 0.024 |
| nopair_norank_n10_s42_vis | latent edit | T | simulator | 0 | 0 | 140 | visual | median z0 in a window ar | 42 | 93/154 | 0.125 | scale_error 45, contact_lost 16 | 8/11 | -0.92 | 0.024 |
| nopair_norank_n18_s42_q | latent edit | T | simulator | 0 | 0 | 252 | visual | quantile matching: targe | 42 | 131/154 | 0.061 | grasp_failure 2, scale_error 19, contact_lost 2 | 11/11 | -0.91 | 0.019 |
| nopair_norank_n18_s42_vis | latent edit | T | simulator | 0 | 0 | 252 | visual | median z0 in a window ar | 42 | 108/154 | 0.080 | grasp_failure 2, scale_error 43, contact_lost 1 | 9/11 | -0.91 | 0.019 |
| norank_n18_s42_q | latent edit | T | simulator | 0 | 1 | 252 | visual | quantile matching: targe | 42 | 107/154 | 0.109 | scale_error 35, grasp_failure 4, contact_lost 8 | 10/11 | +0.90 | 0.077 |
| norank_n18_s42_vis | latent edit | T | simulator | 0 | 1 | 252 | visual | median z0 in a window ar | 42 | 94/154 | 0.104 | scale_error 55, contact_lost 1, grasp_failure 4 | 9/11 | +0.90 | 0.077 |
| nopair_norank_n30_s42_q | latent edit | T | simulator | 0 | 0 | 420 | visual | quantile matching: targe | 42 | 124/154 | 0.073 | scale_error 26, contact_lost 2, grasp_failure 2 | 10/11 | +0.92 | 0.015 |
| nopair_norank_n30_s42_vis | latent edit | T | simulator | 0 | 0 | 420 | visual | median z0 in a window ar | 42 | 120/154 | 0.074 | scale_error 32, contact_lost 2 | 7/11 | +0.92 | 0.015 |
| nopair_norank_n50_s42_q | latent edit | T | simulator | 0 | 0 | 700 | visual | quantile matching: targe | 42 | 138/154 | 0.050 | scale_error 15, contact_lost 1 | 10/11 | -0.91 | 0.012 |
| nopair_norank_n50_s42_vis | latent edit | T | simulator | 0 | 0 | 700 | visual | median z0 in a window ar | 42 | 128/154 | 0.061 | scale_error 26 | 10/11 | -0.91 | 0.012 |
| nopair_norank_s42_q | latent edit | T | simulator | 0 | 0 | 1393 | visual | quantile matching: targe | 42 | 133/154 | 0.052 | scale_error 20, reach_limit 1 | 9/11 | -0.93 | 0.007 |
| nopair_norank_s42_vis | latent edit | T | simulator | 0 | 0 | 1393 | visual | median z0 in a window ar | 42 | 129/154 | 0.059 | scale_error 25 | 10/11 | -0.93 | 0.007 |
| nopair_norank_s43_q | latent edit | T | simulator | 0 | 0 | 1393 | visual | quantile matching: targe | 43 | 138/154 | 0.046 | scale_error 16 | 10/11 | -0.94 | 0.009 |
| nopair_norank_s43_vis | latent edit | T | simulator | 0 | 0 | 1393 | visual | median z0 in a window ar | 43 | 129/154 | 0.058 | scale_error 25 | 9/11 | -0.94 | 0.009 |
| nopair_norank_s44_q | latent edit | T | simulator | 0 | 0 | 1393 | visual | quantile matching: targe | 44 | 102/154 | 0.093 | scale_error 51, reach_limit 1 | 7/11 | +0.86 | 0.008 |
| nopair_norank_s44_vis | latent edit | T | simulator | 0 | 0 | 1393 | visual | median z0 in a window ar | 44 | 102/154 | 0.097 | scale_error 52 | 9/11 | +0.86 | 0.008 |
| nopair_rank_s42_viscal | latent edit | T | simulator | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 119/154 | 0.062 | scale_error 33, reach_limit 2 | 9/11 | +1.00 | 0.054 |
| nopair_rank_s43_viscal | latent edit | T | simulator | 1 | 0 | 1393 | visual | median z0 in a window ar | 43 | 119/154 | 0.062 | scale_error 33, reach_limit 2 | 8/11 | +1.00 | 0.048 |
| nopair_rank_s44_viscal | latent edit | T | simulator | 1 | 0 | 1393 | visual | median z0 in a window ar | 44 | 128/154 | 0.058 | scale_error 25, reach_limit 1 | 9/11 | +1.00 | 0.051 |
| norank_s42_viscal | latent edit | T | simulator | 0 | 1 | 1393 | visual |  | 42 | 94/154 | 0.106 | scale_error 58, contact_lost 2 | 6/11 | -0.94 | 0.014 |
| norank_s42_viscal_interp | latent edit | T | simulator | 0 | 1 | 1393 | visual | median z0 per label leve | 42 | 100/154 | 0.096 | scale_error 50, contact_lost 4 | 7/11 | -0.94 | 0.014 |
| norank_s42_viscal_quantile | latent edit | T | simulator | 0 | 1 | 1393 | visual | quantile matching: targe | 42 | 129/154 | 0.069 | scale_error 22, grasp_failure 1, contact_lost 2 | 10/11 | -0.94 | 0.014 |
| norank_s43_q | latent edit | T | simulator | 0 | 1 | 1393 | visual | quantile matching: targe | 43 | 24/154 | 0.377 | scale_error 130 | 2/11 | -0.14 | 0.011 |
| norank_s43_vis | latent edit | T | simulator | 0 | 1 | 1393 | visual | median z0 in a window ar | 43 | 60/154 | 0.167 | scale_error 93, contact_lost 1 | 5/11 | -0.14 | 0.011 |
| norank_s44_q | latent edit | T | simulator | 0 | 1 | 1393 | visual | quantile matching: targe | 44 | 111/154 | 0.076 | scale_error 43 | 7/11 | -0.87 | 0.014 |
| norank_s44_vis | latent edit | T | simulator | 0 | 1 | 1393 | visual | median z0 in a window ar | 44 | 93/154 | 0.108 | scale_error 56, contact_lost 5 | 7/11 | -0.87 | 0.014 |
| nopair_visual_s42_simcal | latent edit | T | visual | 1 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 119/154 | 0.059 | scale_error 34, reach_limit 1 | 11/11 | +0.94 | 0.036 |
| nopair_visual_s43_simcal | latent edit | T | visual | 1 | 0 | 1393 | simulator | median z0 in a window ar | 43 | 118/154 | 0.068 | scale_error 34, reach_limit 2 | 10/11 | +0.95 | 0.042 |
| nopair_visual_s44_simcal | latent edit | T | visual | 1 | 0 | 1393 | simulator | median z0 in a window ar | 44 | 122/154 | 0.062 | scale_error 31, reach_limit 1 | 11/11 | +0.95 | 0.034 |
| nopair_visual_n2_s42 | latent edit | T | visual | 1 | 0 | 28 | visual | median z0 in a window ar | 42 | 49/154 | 0.256 | scale_error 54, contact_lost 37, grasp_failure 14 | 6/11 | +0.94 | 0.146 |
| nopair_visual_n2_s42_q | latent edit | T | visual | 1 | 0 | 28 | visual | quantile matching: targe | 42 | 45/154 | 0.264 | scale_error 59, contact_lost 35, grasp_failure 15 | 7/11 | +0.94 | 0.146 |
| nopair_visual_n2_s42_selected | latent edit | T | visual | 1 | 0 | 28 | visual | median z0 in a window ar | 42 | 55/154 | 0.243 | scale_error 54, contact_lost 30, grasp_failure 15 | 7/11 | +0.95 | 0.123 |
| nopair_visual_n3_s42 | latent edit | T | visual | 1 | 0 | 42 | visual | median z0 in a window ar | 42 | 51/154 | 0.222 | scale_error 53, contact_lost 35, reach_limit 3, grasp_failure 12 | 7/11 | +0.90 | 0.113 |
| nopair_visual_n3_s42_q | latent edit | T | visual | 1 | 0 | 42 | visual | quantile matching: targe | 42 | 41/154 | 0.237 | scale_error 73, contact_lost 28, grasp_failure 11, reach_limit 1 | 5/11 | +0.90 | 0.113 |
| nopair_visual_n3_s42_selected | latent edit | T | visual | 1 | 0 | 42 | visual | median z0 in a window ar | 42 | 52/154 | 0.229 | scale_error 48, contact_lost 28, grasp_failure 25, reach_limit 1 | 8/11 | +0.92 | 0.107 |
| nopair_visual_n5_s42 | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 42 | 68/154 | 0.148 | scale_error 49, contact_lost 21, grasp_failure 16 | 7/11 | +0.94 | 0.097 |
| nopair_visual_n5_s42_q | latent edit | T | visual | 1 | 0 | 70 | visual | quantile matching: targe | 42 | 49/154 | 0.179 | scale_error 64, contact_lost 31, grasp_failure 10 | 8/11 | +0.94 | 0.097 |
| nopair_visual_n5_s42_selected | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 42 | 73/154 | 0.226 | scale_error 24, reach_limit 3, contact_lost 35, grasp_failure 19 | 6/11 | +0.96 | 0.063 |
| nopair_visual_n5_s43 | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 43 | 91/154 | 0.104 | scale_error 48, reach_limit 3, contact_lost 8, grasp_failure 4 | 7/11 | +0.94 | 0.077 |
| nopair_visual_n5_s43_q | latent edit | T | visual | 1 | 0 | 70 | visual | quantile matching: targe | 43 | 75/154 | 0.123 | scale_error 66, reach_limit 3, grasp_failure 3, contact_lost 7 | 8/11 | +0.94 | 0.077 |
| nopair_visual_n5_s43_selected | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 43 | 95/154 | 0.120 | scale_error 39, reach_limit 3, grasp_failure 6, contact_lost 11 | 9/11 | +0.95 | 0.074 |
| nopair_visual_n5_s44 | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 44 | 74/154 | 0.127 | scale_error 64, grasp_failure 6, contact_lost 10 | 4/11 | +0.94 | 0.092 |
| nopair_visual_n5_s44_q | latent edit | T | visual | 1 | 0 | 70 | visual | quantile matching: targe | 44 | 81/154 | 0.141 | scale_error 60, contact_lost 9, grasp_failure 4 | 7/11 | +0.94 | 0.092 |
| nopair_visual_n5_s44_selected | latent edit | T | visual | 1 | 0 | 70 | visual | median z0 in a window ar | 44 | 93/154 | 0.122 | scale_error 38, reach_limit 3, contact_lost 7, grasp_failure 13 | 9/11 | +0.96 | 0.062 |
| nopair_visual_n10_s42 | latent edit | T | visual | 1 | 0 | 140 | visual | median z0 in a window ar | 42 | 84/154 | 0.131 | scale_error 43, contact_lost 25, reach_limit 1, grasp_failure 1 | 9/11 | +0.95 | 0.068 |
| nopair_visual_n10_s42_q | latent edit | T | visual | 1 | 0 | 140 | visual | quantile matching: targe | 42 | 105/154 | 0.105 | scale_error 25, contact_lost 21, grasp_failure 2, reach_limit 1 | 9/11 | +0.95 | 0.068 |
| nopair_visual_n10_s42_selected | latent edit | T | visual | 1 | 0 | 140 | visual | median z0 in a window ar | 42 | 89/154 | 0.139 | scale_error 43, contact_lost 21, reach_limit 1 | 7/11 | +0.95 | 0.057 |
| nopair_visual_n18_s42 | latent edit | T | visual | 1 | 0 | 252 | visual | median z0 in a window ar | 42 | 107/154 | 0.087 | grasp_failure 2, scale_error 37, contact_lost 8 | 8/11 | +0.95 | 0.053 |
| nopair_visual_n18_s42_q | latent edit | T | visual | 1 | 0 | 252 | visual | quantile matching: targe | 42 | 123/154 | 0.071 | grasp_failure 1, scale_error 24, contact_lost 6 | 11/11 | +0.95 | 0.053 |
| nopair_visual_n18_s42_selected | latent edit | T | visual | 1 | 0 | 252 | visual | median z0 in a window ar | 42 | 113/154 | 0.080 | grasp_failure 2, scale_error 37, contact_lost 2 | 10/11 | +0.95 | 0.050 |
| nopair_visual_n30_s42 | latent edit | T | visual | 1 | 0 | 420 | visual | median z0 in a window ar | 42 | 117/154 | 0.070 | scale_error 36, reach_limit 1 | 9/11 | +0.95 | 0.050 |
| nopair_visual_n30_s42_q | latent edit | T | visual | 1 | 0 | 420 | visual | quantile matching: targe | 42 | 117/154 | 0.069 | scale_error 35, contact_lost 1, reach_limit 1 | 8/11 | +0.95 | 0.050 |
| nopair_visual_n30_s42_selected | latent edit | T | visual | 1 | 0 | 420 | visual | median z0 in a window ar | 42 | 109/154 | 0.113 | scale_error 30, contact_lost 12, grasp_failure 3 | 11/11 | +0.95 | 0.043 |
| nopair_visual_n50_s42 | latent edit | T | visual | 1 | 0 | 700 | visual | median z0 in a window ar | 42 | 118/154 | 0.068 | scale_error 36 | 10/11 | +0.95 | 0.042 |
| nopair_visual_n50_s42_q | latent edit | T | visual | 1 | 0 | 700 | visual | quantile matching: targe | 42 | 119/154 | 0.067 | scale_error 35 | 11/11 | +0.95 | 0.042 |
| nopair_visual_n50_s42_selected | latent edit | T | visual | 1 | 0 | 700 | visual | median z0 in a window ar | 42 | 114/154 | 0.104 | scale_error 30, contact_lost 10 | 11/11 | +0.95 | 0.041 |
| nopair_visual_fixm_s42 | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 113/154 | 0.074 | scale_error 40, reach_limit 1 | 10/11 | +0.94 | 0.041 |
| nopair_visual_fixm_s42_q | latent edit | T | visual | 1 | 0 | 1393 | visual | quantile matching: targe | 42 | 116/154 | 0.067 | scale_error 36, reach_limit 2 | 11/11 | +0.94 | 0.041 |
| nopair_visual_fixm_s42_selected | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 114/154 | 0.065 | scale_error 31, contact_lost 8, reach_limit 1 | 11/11 | +0.95 | 0.023 |
| nopair_visual_lr01_s42 | latent edit | T | visual | 0.1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 114/154 | 0.075 | scale_error 39, reach_limit 1 | 10/11 | +0.95 | 0.024 |
| nopair_visual_lr01_s42_q | latent edit | T | visual | 0.1 | 0 | 1393 | visual | quantile matching: targe | 42 | 119/154 | 0.065 | scale_error 34, reach_limit 1 | 11/11 | +0.95 | 0.024 |
| nopair_visual_lr01_s42_selected | latent edit | T | visual | 0.1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 114/154 | 0.094 | scale_error 31, contact_lost 6, reach_limit 1, grasp_failure 2 | 11/11 | +0.96 | 0.012 |
| nopair_visual_lr05_s42 | latent edit | T | visual | 0.5 | 0 | 1393 | visual | median z0 in a window ar | 42 | 102/154 | 0.087 | scale_error 51, contact_lost 1 | 9/11 | +0.94 | 0.033 |
| nopair_visual_lr05_s42_q | latent edit | T | visual | 0.5 | 0 | 1393 | visual | quantile matching: targe | 42 | 109/154 | 0.074 | scale_error 43, reach_limit 2 | 10/11 | +0.94 | 0.033 |
| nopair_visual_lr05_s42_selected | latent edit | T | visual | 0.5 | 0 | 1393 | visual | median z0 in a window ar | 42 | 107/154 | 0.089 | scale_error 38, contact_lost 8, reach_limit 1 | 10/11 | +0.93 | 0.017 |
| nopair_visual_lr20_s42 | latent edit | T | visual | 2 | 0 | 1393 | visual | median z0 in a window ar | 42 | 117/154 | 0.072 | scale_error 36, reach_limit 1 | 9/11 | +0.94 | 0.033 |
| nopair_visual_lr20_s42_q | latent edit | T | visual | 2 | 0 | 1393 | visual | quantile matching: targe | 42 | 116/154 | 0.065 | scale_error 36, reach_limit 2 | 11/11 | +0.94 | 0.033 |
| nopair_visual_lr20_s42_selected | latent edit | T | visual | 2 | 0 | 1393 | visual | median z0 in a window ar | 42 | 125/154 | 0.069 | scale_error 27, reach_limit 2 | 10/11 | +0.94 | 0.027 |
| nopair_visual_s42 | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 114/154 | 0.073 | scale_error 39, reach_limit 1 | 9/11 | +0.94 | 0.036 |
| nopair_visual_s42_q | latent edit | T | visual | 1 | 0 | 1393 | visual | quantile matching: targe | 42 | 119/154 | 0.065 | scale_error 34, reach_limit 1 | 10/11 | +0.94 | 0.036 |
| nopair_visual_s42_selected | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 112/154 | 0.075 | scale_error 42 | 10/11 | +0.93 | 0.022 |
| nopair_visual_s43 | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 43 | 110/154 | 0.076 | scale_error 44 | 11/11 | +0.95 | 0.042 |
| nopair_visual_s43_q | latent edit | T | visual | 1 | 0 | 1393 | visual | quantile matching: targe | 43 | 114/154 | 0.072 | scale_error 40 | 11/11 | +0.95 | 0.042 |
| nopair_visual_s43_selected | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 43 | 111/154 | 0.088 | scale_error 36, contact_lost 7 | 11/11 | +0.94 | 0.022 |
| nopair_visual_s44 | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 44 | 116/154 | 0.071 | scale_error 38 | 10/11 | +0.95 | 0.034 |
| nopair_visual_s44_q | latent edit | T | visual | 1 | 0 | 1393 | visual | quantile matching: targe | 44 | 116/154 | 0.068 | scale_error 36, contact_lost 1, reach_limit 1 | 10/11 | +0.95 | 0.034 |
| nopair_visual_s44_selected | latent edit | T | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 44 | 106/154 | 0.086 | scale_error 48 | 10/11 | +0.93 | 0.024 |
| nopair_visual_tv_s42 | latent edit | TV | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 117/154 | 0.070 | scale_error 36, reach_limit 1 | 2/11 | +0.95 | 0.038 |
| nopair_visual_tv_s42_q | latent edit | TV | visual | 1 | 0 | 1393 | visual | quantile matching: targe | 42 | 123/154 | 0.063 | scale_error 31 | 1/11 | +0.95 | 0.038 |
| nopair_visual_tv_s42_selected | latent edit | TV | visual | 1 | 0 | 1393 | visual | median z0 in a window ar | 42 | 99/154 | 0.113 | scale_error 45, contact_lost 10 | 2/11 | +0.95 | 0.028 |
| norank_vislabels_s42 | latent edit | T | visual | 0 | 1 | 1393 | visual | median z0 in a window ar | 42 | 105/154 | 0.091 | scale_error 47, contact_lost 2 | 8/11 | -0.80 | 0.016 |
| norank_vislabels_s42_q | latent edit | T | visual | 0 | 1 | 1393 | visual | quantile matching: targe | 42 | 74/154 | 0.136 | scale_error 77, contact_lost 3 | 6/11 | -0.80 | 0.016 |
| visual_s42 | latent edit | T | visual | 1 | 1 | 1393 | visual | median z0 in a window ar | 42 | 92/154 | 0.130 | scale_error 42, contact_lost 18, grasp_failure 2 | 7/11 | +0.93 | 0.035 |
| visual_s42_q | latent edit | T | visual | 1 | 1 | 1393 | visual | quantile matching: targe | 42 | 111/154 | 0.118 | scale_error 27, contact_lost 13, grasp_failure 2, reach_limit 1 | 9/11 | +0.93 | 0.035 |
| visual_s42_selected | latent edit | T | visual | 1 | 1 | 1393 | visual | median z0 in a window ar | 42 | 108/154 | 0.135 | scale_error 26, contact_lost 20 | 8/11 | +0.95 | 0.021 |
| retrieval_exact | retrieval | - | - | - | - | 28 | simulator | nearest label | None | 51/154 | 0.214 | scale_error 99, reach_limit 4 | 4/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 42 | simulator | nearest label | None | 70/154 | 0.140 | scale_error 80, reach_limit 4 | 5/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 70 | simulator | nearest label | None | 94/154 | 0.094 | scale_error 56, reach_limit 4 | 7/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 140 | simulator | nearest label | None | 120/154 | 0.059 | scale_error 32, reach_limit 2 | 8/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 252 | simulator | nearest label | None | 132/154 | 0.047 | scale_error 16, reach_limit 6 | 10/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 420 | simulator | nearest label | None | 139/154 | 0.039 | scale_error 8, reach_limit 7 | 11/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 700 | simulator | nearest label | None | 147/154 | 0.030 | reach_limit 5, scale_error 2 | 11/11 | - | - |
| retrieval_exact | retrieval | - | - | - | - | 1393 | simulator | nearest label | None | 152/154 | 0.025 | scale_error 2 | 11/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 28 | visual | nearest label | None | 48/154 | 0.221 | scale_error 103, reach_limit 3 | 4/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 42 | visual | nearest label | None | 56/154 | 0.175 | scale_error 96, reach_limit 2 | 5/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 70 | visual | nearest label | None | 74/154 | 0.126 | scale_error 77, reach_limit 3 | 7/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 140 | visual | nearest label | None | 84/154 | 0.108 | scale_error 69, reach_limit 1 | 8/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 252 | visual | nearest label | None | 94/154 | 0.101 | scale_error 58, reach_limit 2 | 10/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 420 | visual | nearest label | None | 91/154 | 0.103 | scale_error 60, reach_limit 3 | 10/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 700 | visual | nearest label | None | 95/154 | 0.104 | scale_error 58, reach_limit 1 | 9/11 | - | - |
| retrieval_visual | retrieval | - | - | - | - | 1393 | visual | nearest label | None | 90/154 | 0.102 | scale_error 62, reach_limit 2 | 9/11 | - | - |
| nopair_rank_s42:unedited | unedited anchor | T | simulator | 1 | 0 | 1393 | simulator | median z0 in a window ar | 42 | 28/154 | 0.277 | scale_error 126 | 2/11 | +1.00 | 0.054 |
