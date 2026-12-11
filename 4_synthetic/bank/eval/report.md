# kNN on synthetic signatures (k=5, 6000 reps, 7 exercises)

| split | absolute only (rom+level) | shape only | shape + participation | shape + part + harm + lag | everything incl. absolute | context only | pattern + context | absolute + context |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.979 | 0.869 | 0.953 | 0.931 | 0.981 | 0.985 | 0.958 | 0.985 |
| leave-variant-out | 0.781 | 0.505 | 0.579 | 0.564 | 0.735 | 0.971 | 0.646 | 0.807 |
| unseen azimuths | 0.868 | 0.723 | 0.764 | 0.738 | 0.886 | 0.977 | 0.872 | 0.923 |
| both | 0.662 | 0.383 | 0.438 | 0.422 | 0.623 | 0.959 | 0.598 | 0.768 |

Per class (pattern + context):

| split | archer_pullup | handstand_pushup | muscleup | pistol | pullup | pushup | squat |
|---|---|---|---|---|---|---|---|
| grouped CV | 0.99 | 0.98 | 1.00 | 0.84 | 0.94 | 0.98 | 0.96 |
| leave-variant-out | 0.70 | 0.96 | 0.97 | 0.43 | 0.14 | 0.89 | 0.39 |
| unseen azimuths | 0.89 | 0.94 | 0.96 | 0.63 | 0.83 | 0.93 | 0.92 |
| both | 0.64 | 0.92 | 0.91 | 0.45 | 0.09 | 0.66 | 0.50 |

Per nominal azimuth (pattern + context):

| split | 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° |
|---|---|---|---|---|---|---|---|---|
| grouped CV | 0.93 | 0.96 | 0.96 | 0.94 | 0.96 | 0.99 | 0.98 | 0.96 |
| leave-variant-out | 0.69 | 0.63 | 0.54 | 0.59 | 0.76 | 0.69 | 0.68 | 0.59 |
| unseen azimuths | 0.81 | 0.85 | 0.97 | 0.79 | 0.93 | 0.88 | 0.96 | 0.79 |
| both | 0.68 | 0.45 | 0.78 | 0.41 | 0.73 | 0.49 | 0.80 | 0.44 |
