# kNN on synthetic signatures (k=5, 6000 reps, 7 exercises)

| split | absolute only (rom+level) | shape only | shape + participation | shape + part + harm + lag | everything incl. absolute | context only | pattern + context | absolute + context |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.985 | 0.982 | 0.990 | 0.990 | 0.993 | 0.985 | 0.991 | 0.988 |
| leave-variant-out | 0.785 | 0.773 | 0.743 | 0.737 | 0.749 | 0.971 | 0.740 | 0.792 |
| unseen azimuths | 0.900 | 0.921 | 0.947 | 0.937 | 0.958 | 0.977 | 0.953 | 0.951 |
| both | 0.682 | 0.698 | 0.687 | 0.642 | 0.692 | 0.959 | 0.665 | 0.758 |

Per class (pattern + context):

| split | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| grouped CV | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 |
| leave-variant-out | 0.79 | 1.00 | 0.60 | 0.61 | 0.18 | 1.00 | 0.97 |
| unseen azimuths | 0.94 | 1.00 | 0.92 | 0.92 | 1.00 | 0.98 | 0.91 |
| both | 0.77 | 1.00 | 0.48 | 0.60 | 0.15 | 0.70 | 0.90 |

Per nominal azimuth (pattern + context):

| split | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.95 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 |
| leave-variant-out | 0.76 | 0.73 | 0.73 | 0.69 | 0.78 | 0.74 | 0.79 | 0.70 |
| unseen azimuths | 0.78 | 0.98 | 1.00 | 0.97 | 0.94 | 0.97 | 1.00 | 0.99 |
| both | 0.62 | 0.69 | 0.69 | 0.63 | 0.64 | 0.69 | 0.73 | 0.65 |
