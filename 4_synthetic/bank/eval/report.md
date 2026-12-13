# kNN on synthetic signatures (k=5, 6800 reps, 8 exercises)

| split | absolute only (rom+level) | shape only | shape + participation | shape + part + harm + lag | everything incl. absolute | context only | pattern + context | absolute + context |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.989 | 0.982 | 0.990 | 0.987 | 0.994 | 0.986 | 0.986 | 0.991 |
| leave-variant-out | 0.821 | 0.718 | 0.743 | 0.749 | 0.780 | 0.967 | 0.757 | 0.832 |
| unseen azimuths | 0.909 | 0.926 | 0.935 | 0.937 | 0.957 | 0.981 | 0.948 | 0.963 |
| both | 0.713 | 0.649 | 0.709 | 0.679 | 0.724 | 0.963 | 0.706 | 0.774 |

Per class (pattern + context):

| split | archer_pullup | dragon_flag | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 1.00 | 0.99 | 1.00 | 1.00 | 0.92 | 1.00 | 0.99 | 0.99 |
| leave-variant-out | 0.80 | 0.90 | 1.00 | 0.66 | 0.61 | 0.15 | 0.99 | 0.93 |
| unseen azimuths | 0.96 | 0.94 | 1.00 | 0.89 | 0.90 | 0.99 | 0.98 | 0.91 |
| both | 0.81 | 0.89 | 1.00 | 0.48 | 0.60 | 0.16 | 0.75 | 0.90 |

Per nominal azimuth (pattern + context):

| split | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.93 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 |
| leave-variant-out | 0.67 | 0.76 | 0.80 | 0.73 | 0.70 | 0.78 | 0.84 | 0.77 |
| unseen azimuths | 0.74 | 0.99 | 1.00 | 0.98 | 0.90 | 0.99 | 1.00 | 0.99 |
| both | 0.60 | 0.72 | 0.77 | 0.67 | 0.65 | 0.73 | 0.79 | 0.72 |
