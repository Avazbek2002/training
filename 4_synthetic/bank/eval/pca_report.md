# PCA embedding of the bank (6800 reps, 8 exercises)

| features | PC1+PC2 variance | 5-NN accuracy in 2D | 5-NN accuracy, full space |
|---|---|---|---|
| pattern | 41% | 0.843 | 0.990 |
| context | 54% | 0.886 | 0.992 |
| both | 36% | 0.911 | 0.997 |

Accuracy: grouped CV (test reps never share a set with training reps), k = 5, Euclidean distance. The 2D number is what the picture can show; the gap to the full space is what PCA throws away.

Real cycles projected (7): nearest 5 bank reps in the 2D embedding, counted over all cycles: archer_pullup 26, muscleup 9
