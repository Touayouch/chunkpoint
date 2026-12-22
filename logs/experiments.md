# Experiments

| Date | Run | Config | Val F1 | Notes |
|---|---|---|---|---|
| 2026-12-22 | small-1024 trial | small-1024.yaml, time_limit=30, 720 steps (0.15 epoch) | any 0.726 (P 0.61, R 0.90), para 0.644, section 0.821 | 1.95 s/step on 2x T4, 64 windows/step. Recall >> precision: class weights [1,5,10] likely too high, or tune a threshold. |
