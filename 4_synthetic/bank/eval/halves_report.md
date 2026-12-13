# Upper/lower-body pattern kNN (k=5, 6800 reps)

| variant | grouped CV | leave-variant-out | unseen azimuths | both |
|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.909 | 0.569 | 0.713 | 0.445 |
| V1 gated curves, max | 0.857 | 0.499 | 0.606 | 0.361 |
| V2 gated, both-active only, max | 0.916 | 0.577 | 0.723 | 0.455 |
| V3 gated, both-active only, ROM-weighted mean | 0.903 | 0.599 | 0.694 | 0.465 |
| V4 gated, mean of halves (no max) | 0.908 | 0.556 | 0.747 | 0.440 |
| V0 + context (50/50) | 0.996 | 0.887 | 0.911 | 0.777 |
| upper only (both-active) | 0.855 | 0.518 | 0.695 | 0.408 |
| lower only (both-active) | 0.405 | 0.166 | 0.336 | 0.131 |
| S1 hinge halves + context(5)  [= before segments] | 0.996 | 0.887 | 0.911 | 0.777 |
| S2 + segments in the halves and a body half, context(5)   | 0.997 | 0.892 | 0.924 | 0.790 |
| S3 segments only (trunk + body line), pattern | 0.946 | 0.590 | 0.883 | 0.534 |
| S4 pattern only, 3 halves with segments | 0.961 | 0.740 | 0.869 | 0.623 |
| S5 = S2 with left/right asymmetry in the context (7 values)  [new default] | 0.996 | 0.919 | 0.967 | 0.821 |
| S6 hinge halves + context(7) | 0.997 | 0.893 | 0.961 | 0.810 |

Recall per exercise, leave-variant-out:

| variant | archer_pullup | dragon_flag | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.63 | 0.60 | 0.69 | 0.94 | 0.16 | 0.04 | 0.71 | 0.74 |
| V1 gated curves, max | 0.59 | 0.11 | 0.69 | 0.92 | 0.23 | 0.04 | 0.61 | 0.74 |
| V2 gated, both-active only, max | 0.59 | 0.66 | 0.69 | 0.94 | 0.23 | 0.04 | 0.71 | 0.74 |
| V3 gated, both-active only, ROM-weighted mean | 0.59 | 0.85 | 0.69 | 1.00 | 0.20 | 0.05 | 0.71 | 0.71 |
| V4 gated, mean of halves (no max) | 0.56 | 0.74 | 0.89 | 0.96 | 0.27 | 0.01 | 0.69 | 0.32 |
| V0 + context (50/50) | 0.91 | 0.97 | 1.00 | 0.99 | 0.94 | 0.29 | 1.00 | 0.98 |
| upper only (both-active) | 0.59 | 0.92 | 0.69 | 1.00 | 0.04 | 0.05 | 0.71 | 0.11 |
| lower only (both-active) | 0.04 | 0.03 | 0.00 | 0.12 | 0.36 | 0.00 | 0.10 | 0.74 |
| S1 hinge halves + context(5)  [= before segments] | 0.91 | 0.97 | 1.00 | 0.99 | 0.94 | 0.29 | 1.00 | 0.98 |
| S2 + segments in the halves and a body half, context(5)   | 0.95 | 1.00 | 1.00 | 0.99 | 1.00 | 0.19 | 1.00 | 0.98 |
| S3 segments only (trunk + body line), pattern | 0.63 | 0.90 | 0.97 | 0.01 | 0.78 | 0.00 | 0.97 | 0.45 |
| S4 pattern only, 3 halves with segments | 0.79 | 0.90 | 0.99 | 0.96 | 0.36 | 0.03 | 0.99 | 0.88 |
| S5 = S2 with left/right asymmetry in the context (7 values)  [new default] | 0.77 | 1.00 | 1.00 | 0.99 | 0.99 | 0.69 | 1.00 | 0.98 |
| S6 hinge halves + context(7) | 0.72 | 0.97 | 1.00 | 0.99 | 0.92 | 0.66 | 0.99 | 0.98 |

Share of reps whose half is active (ROM >= 15 deg):

| exercise | upper | lower |
|---|---|---|
| archer_pullup | 1.00 | 0.08 |
| dragon_flag | 0.99 | 0.40 |
| handstand_pushup | 1.00 | 0.00 |
| muscleup | 1.00 | 0.83 |
| pistol | 1.00 | 1.00 |
| pullup | 1.00 | 0.50 |
| pushup | 1.00 | 0.19 |
| squat | 1.00 | 1.00 |
