# Upper/lower pattern distance, kNN k=5, 6000 reps

| split | upper body only (elbow+shoulder) | lower body only (hip+knee) | upper + lower (pattern only) | upper + lower + context | context only |
|---|---|---|---|---|---|
| grouped CV | 0.797 | 0.699 | 0.809 | 0.947 | 0.977 |
| leave-variant-out | 0.461 | 0.339 | 0.465 | 0.700 | 0.936 |
| unseen azimuths | 0.658 | 0.579 | 0.705 | 0.869 | 0.885 |
| both | 0.369 | 0.270 | 0.402 | 0.643 | 0.845 |

Per class, upper + lower (pattern only):

| split | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| grouped CV | 0.77 | 0.95 | 1.00 | 0.43 | 0.89 | 0.80 | 0.84 |
| leave-variant-out | 0.33 | 0.86 | 1.00 | 0.22 | 0.02 | 0.64 | 0.24 |
| unseen azimuths | 0.56 | 0.89 | 0.88 | 0.36 | 0.74 | 0.76 | 0.81 |
| both | 0.23 | 0.80 | 0.84 | 0.18 | 0.05 | 0.56 | 0.24 |

Per class, upper + lower + context:

| split | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| grouped CV | 0.88 | 1.00 | 1.00 | 0.90 | 0.92 | 1.00 | 0.96 |
| leave-variant-out | 0.53 | 1.00 | 1.00 | 0.55 | 0.14 | 1.00 | 0.76 |
| unseen azimuths | 0.69 | 1.00 | 0.97 | 0.93 | 0.86 | 1.00 | 0.71 |
| both | 0.43 | 1.00 | 0.92 | 0.64 | 0.14 | 1.00 | 0.47 |

Confusion, leave-variant-out, upper + lower (pattern only) (row = true):

| true \ pred | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| archer_pullup | 0.33 | 0.27 | 0.19 | 0.00 | 0.17 | 0.03 | 0.01 |
| handstand_pushup | 0.04 | 0.86 | 0.00 | 0.00 | 0.02 | 0.07 | 0.00 |
| muscleup | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| pistol | 0.02 | 0.00 | 0.01 | 0.22 | 0.00 | 0.07 | 0.69 |
| pullup | 0.32 | 0.20 | 0.00 | 0.00 | 0.02 | 0.29 | 0.16 |
| pushup | 0.02 | 0.33 | 0.00 | 0.00 | 0.01 | 0.64 | 0.00 |
| squat | 0.00 | 0.00 | 0.00 | 0.70 | 0.00 | 0.05 | 0.24 |
