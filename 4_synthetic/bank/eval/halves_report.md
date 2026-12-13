# Upper/lower-body pattern kNN (k=5, 6000 reps)

| variant | grouped CV | leave-variant-out | unseen azimuths | both |
|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.920 | 0.598 | 0.712 | 0.426 |
| V1 gated curves, max | 0.918 | 0.582 | 0.665 | 0.398 |
| V2 gated, both-active only, max | 0.927 | 0.594 | 0.722 | 0.430 |
| V3 gated, both-active only, ROM-weighted mean | 0.893 | 0.599 | 0.679 | 0.431 |
| V4 gated, mean of halves (no max) | 0.909 | 0.553 | 0.755 | 0.418 |
| V0 + context (50/50) | 0.996 | 0.892 | 0.860 | 0.753 |
| upper only (both-active) | 0.841 | 0.487 | 0.668 | 0.350 |
| lower only (both-active) | 0.433 | 0.202 | 0.358 | 0.148 |
| S1 hinge halves + context(5)  [= before segments] | 0.996 | 0.892 | 0.860 | 0.753 |
| S2 + segments in the halves and a body half, context(5)  [new default] | 0.995 | 0.884 | 0.880 | 0.739 |
| S3 segments only (trunk + body line), pattern | 0.945 | 0.607 | 0.875 | 0.538 |
| S4 pattern only, 3 halves with segments | 0.958 | 0.730 | 0.856 | 0.593 |

Recall per exercise, leave-variant-out:

| variant | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| V0 raw curves, max of halves  (as proposed) | 0.67 | 0.68 | 0.93 | 0.23 | 0.08 | 0.77 | 0.80 |
| V1 gated curves, max | 0.61 | 0.69 | 0.92 | 0.27 | 0.08 | 0.69 | 0.80 |
| V2 gated, both-active only, max | 0.62 | 0.68 | 0.93 | 0.27 | 0.08 | 0.77 | 0.80 |
| V3 gated, both-active only, ROM-weighted mean | 0.62 | 0.68 | 0.99 | 0.22 | 0.11 | 0.77 | 0.78 |
| V4 gated, mean of halves (no max) | 0.56 | 0.91 | 0.96 | 0.28 | 0.04 | 0.75 | 0.37 |
| V0 + context (50/50) | 0.93 | 1.00 | 0.98 | 0.99 | 0.33 | 0.99 | 0.99 |
| upper only (both-active) | 0.61 | 0.68 | 0.99 | 0.06 | 0.11 | 0.77 | 0.12 |
| lower only (both-active) | 0.04 | 0.00 | 0.06 | 0.41 | 0.01 | 0.16 | 0.80 |
| S1 hinge halves + context(5)  [= before segments] | 0.93 | 1.00 | 0.98 | 0.99 | 0.33 | 0.99 | 0.99 |
| S2 + segments in the halves and a body half, context(5)  [new default] | 0.93 | 1.00 | 0.99 | 1.00 | 0.26 | 0.99 | 0.99 |
| S3 segments only (trunk + body line), pattern | 0.63 | 0.99 | 0.00 | 0.81 | 0.01 | 0.98 | 0.82 |
| S4 pattern only, 3 halves with segments | 0.78 | 0.99 | 0.96 | 0.40 | 0.10 | 0.98 | 0.88 |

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
