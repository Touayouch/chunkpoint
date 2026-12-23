# Experiments

| Date | Run | Config | Val F1 | Notes |
|---|---|---|---|---|
| 2026-12-22 | small-1024 trial | small-1024.yaml, time_limit=30, 720 steps (0.15 epoch) | any 0.726 (P 0.61, R 0.90), para 0.644, section 0.821 | 1.95 s/step on 2x T4, 64 windows/step. Recall >> precision: class weights [1,5,10] likely too high, or tune a threshold. |
| 2026-12-22 | small-1024 phase 1 | small-1024.yaml, 1 epoch, 4687 steps | any 0.765 (P 0.652, R 0.924), para 0.695, section 0.847 | val loss still going down at the end (0.0487). Precision is the weak side. |
| 2026-12-23 | compare on val (phase 1 model) | 200 windows per language, 1024 window, stride 512, any F1 at tol 3 | cutpoint@0.8 0.819 (P 0.82, R 0.82, worst nl/en 0.79); @0.7 0.810; @0.5 0.757. Chonky 0.432 (zh 0.07, ja 0.06). SaT-12l@0.2 0.667, @0.1 0.635 | Step 5 criterion met on val. Best threshold at the top of the sweep: try 0.85-0.9 and lower class weights. In-domain val favors cutpoint; out-of-domain checks come in Step 6. |
| 2026-12-23 | small-4096 phase 2 | small-4096.yaml, from phase 1, 3000 steps at max_len 4096, lr 5e-5 | any 0.769 (P 0.658, R 0.925), para 0.701, section 0.862 | val loss 0.0487 -> 0.0463. F1 at threshold 0.5 peaked at step 1000 (0.781) while val loss kept going down; thresholds are tuned on val in Step 6, so the last checkpoint is kept. |
