# GPU budget

| Date | Notebook | GPU hours | Result |
|---|---|---|---|
| 2026-12-22 | cutpoint-train-small v1 (30 min trial, 2x T4) | 0.53 | ok, 720 steps, loss 4.43 -> 0.06 |
| 2026-12-22 | cutpoint-train-small v2 (phase 1, 1 epoch at 1024) | 2.57 | ok, val any F1 0.765 |
| 2026-12-23 | cutpoint-compare-val v2 (val, 200 windows x 10 langs, 7 methods) | 0.65 | ok |
| 2026-12-23 | cutpoint-train-small-4096 v1 (phase 2, 3000 steps at 4096) | 2.56 | ok, val any F1 0.769 at 0.5 |
| 2026-12-24 | cutpoint-benchmark v1 (thresholds on val, 5 sets, RAG, CPU speed) | 5.40 | ok, chunkpoint best F1 on every set |
| 2026-12-26 | cutpoint-benchmark-resume v1 (wider threshold grids) | 3.26 | ok, SaT stays at 0.3, fine-chunker moves to 0.2 |

2026-12-24: Kaggle refused a new GPU kernel: "Maximum weekly GPU quota of 30.00 hours reached".
The hours above are session wall time; Kaggle counts the 2x T4 sessions against the quota
at a higher rate. From now on, read the remaining quota on the Kaggle site before a run.
