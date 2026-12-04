# Failure frames on the held-out test split (2026-12-03)

![test_failure](figs/test_failure.png)

**This shows** one seen test door (Refrigerator079), same anchor, requests 0.3 / 0.6 / 0.9. Top: ranking + lookup trained with measured labels (all succeed). Bottom: ranking + lookup with VLM labels (ours): request 0.6 ends at 0.84 with the handle still held — the typical failure (115 of 124 test failures of our method are wrong openings).

Reproduce (6 simulations, about 1 minute):

    python analysis/qualitative_frames.py analysis/figs/test_failure.png test_seen Refrigerator079 "0.3,0.6,0.9" "Measured labels=final_test:nopair_rank_s42" "VLM labels (ours)=final_test:nopair_visual_s42"

Re-executed openness equals the stored evaluation result in all six cases (difference 0.0). The case was chosen after the test results were known, as an illustration, not as evidence.
