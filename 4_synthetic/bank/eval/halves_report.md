# Upper/lower-body pattern kNN (k=5, 6000 reps)

| variant | grouped CV | leave-variant-out | unseen azimuths | both |
|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.913 | 0.597 | 0.691 | 0.428 |
| V1 gated curves, max | 0.913 | 0.579 | 0.653 | 0.396 |
| V2 gated, both-active only, max | 0.921 | 0.593 | 0.698 | 0.431 |
| V3 gated, both-active only, ROM-weighted mean | 0.883 | 0.590 | 0.658 | 0.433 |
| V4 gated, mean of halves (no max) | 0.900 | 0.542 | 0.729 | 0.408 |
| V0 + context (50/50) | 0.997 | 0.892 | 0.854 | 0.746 |
| upper only (both-active) | 0.832 | 0.479 | 0.645 | 0.351 |
| lower only (both-active) | 0.439 | 0.209 | 0.361 | 0.151 |

Recall per exercise, leave-variant-out:

| variant | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.67 | 0.67 | 0.95 | 0.25 | 0.09 | 0.72 | 0.80 |
| V1 gated curves, max | 0.60 | 0.68 | 0.93 | 0.29 | 0.09 | 0.65 | 0.80 |
| V2 gated, both-active only, max | 0.61 | 0.67 | 0.95 | 0.29 | 0.09 | 0.72 | 0.80 |
| V3 gated, both-active only, ROM-weighted mean | 0.61 | 0.67 | 1.00 | 0.23 | 0.11 | 0.72 | 0.78 |
| V4 gated, mean of halves (no max) | 0.56 | 0.89 | 0.97 | 0.28 | 0.03 | 0.68 | 0.37 |
| V0 + context (50/50) | 0.92 | 1.00 | 0.99 | 1.00 | 0.34 | 1.00 | 0.99 |
| upper only (both-active) | 0.61 | 0.67 | 1.00 | 0.04 | 0.11 | 0.72 | 0.14 |
| lower only (both-active) | 0.05 | 0.00 | 0.07 | 0.45 | 0.01 | 0.17 | 0.81 |

Share of reps whose half is active (ROM >= 15 deg):

| exercise | upper | lower |
|---|---|---|
| archer_pullup | 1.00 | 0.08 |
| handstand_pushup | 1.00 | 0.00 |
| muscleup | 1.00 | 0.82 |
| pistol | 1.00 | 1.00 |
| pullup | 1.00 | 0.50 |
| pushup | 0.99 | 0.21 |
| squat | 1.00 | 1.00 |
