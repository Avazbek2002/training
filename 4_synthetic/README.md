# 4_synthetic: synthetic 3D reference animations

Kinematic reference motions made in Blender (COCO-17 joints, 30 fps, metres, Z up).
One folder per exercise under `animations/`. Each variant has:

- `joints_<variant>.npy` / `.json`: one rep, shape (frames, 17, 3), plus joint order, bone lengths and axes
- `joints_<variant>_3reps.npy` / `.json`: three reps back to back with a pause at each end (rep boundaries in the JSON)
- `angles_<variant>[_3reps].csv`: elbow, shoulder, hip, knee angles from the joints (interior angles; read with `pandas.read_csv(path, comment="#")`)
- `make_<exercise>.py` and `<exercise>.blend`: the generator script and the Blender scene

Exercises: muscleup (strict, kip), pullup (strict, kip), archer_pullup (left, right, alternating),
handstand_pushup (strict, wide), pushup (strict, wide), squat (parallel, deep), pistol (full, half),
dragon_flag (full, tuck; supine on a bench, hands holding a fixed bar behind the head, body swinging about the shoulders).

These are templates (symmetric, rigid, kinematic), not measured data. Use them for
camera-sweep and segmenter tests; do not tune final thresholds on them alone.

## Projections (`project_views.py`)

`python 4_synthetic/project_views.py --plot` projects every animation through a static pinhole camera from 8
azimuths (0, 45, ..., 315) and records the 2D joint angles over 5 reps (`--reps`, `--azimuths`, `--elev`, `--dist`).
Output goes to `4_synthetic/projections/<exercise>/<variant>/`:

- `angles.csv`: per azimuth and frame, the 2D elbow/shoulder/hip/knee angles (left, right, mean) next to the true 3D angles
  (same joint triplets as the real pipeline), the rep index (-1 = pause) and `sw_ratio` (shoulder width / torso, the view type)
- `meta.json` (rep boundaries, camera), `angles.png` (curves per azimuth vs the 3D truth)
- `kp2d.npy` (A,T,17,2 pixel keypoints) and `joints3d.npy` are not committed; the script rebuilds them in about 6 s
- `projections/summary.csv`: one row per variant and azimuth with 2D vs 3D angle ranges and the RMSE between them

Camera: azimuth 0 = in front, 90 = athlete's left side, 180 = behind, 270 = athlete's right side; 4 m away, 1500 px focal
length, 1080x1920 frame, no lens distortion, no occlusion (a hidden limb is still projected).

## kNN bank (`make_bank.py`, `eval_bank.py`)

`python 4_synthetic/make_bank.py` varies every animation (body height, limb ratios, range of motion, tempo and non-uniform tempo,
camera azimuth/elevation/distance, keypoint noise, random cut point of the rep), projects it to 2D and writes one signature per rep:
the phase-normalised shape of 9 angle channels (4 hinge angles + 5 segment orientations against the vertical, see below), ROM share, harmonics, cross-joint lags, absolute levels and image-plane context
(trunk verticality, hand height, ankle height). Default 17 variants x 8 azimuths x 10 sets x 5 reps = 6800 reps (about 20 s), deterministic per `--seed`.
`bank/bank.npz` is regenerated, not committed; `bank/meta.json` and `bank/eval/` are.

`python 4_synthetic/eval_bank.py` runs a kNN (k=5) over feature sets and four splits (test reps never share a set with training reps):
grouped CV, leave-one-variant-out, unseen azimuths, and both. See `bank/eval/report.md`, `confusion.png`, `azimuth_heatmap.png`.

What it shows (synthetic templates, 8 exercises (7 in the first runs; dragon flag added later), so read it as a design check, not a performance claim):
- Within-distribution accuracy is high for every feature set (93-99 %); it says little.
- On a held-out variant or unseen azimuths the pure pattern features fall to about 50-60 %, and absolute levels do better than shape.
- Strict pull-up is confused with handstand push-up when only the four angles are used (same elbow/shoulder pattern, straight body);
  trunk orientation and hand height separate them.
- The equal block weighting is untuned; do not tune it on these templates (circular). Use real labelled sets for that.

## Segment orientations (trunk, body line, thigh, shank, upper arm)

Hinge angles (elbow, shoulder, hip, knee) are angles BETWEEN body parts, so they miss moves where a straight body swings about one
joint (dragon flag, front lever, planche). `exercise_classifier.segment_angles` adds the angle of one segment against the world's
vertical: 0 = pointing up towards the head, 90 = horizontal, 180 = pointing down, unsigned (a mirrored video gives the same numbers).
Assumption: the phone is level (no roll; no IMU yet), so image vertical = world vertical. Side-on views use the nearer limb.
Result of adding them (`halves_knn.py`, unseen variant / unseen azimuths / both unseen, 3 halves = upper, lower, body):
pattern only 0.60 / 0.71 / 0.43 -> 0.73 / 0.86 / 0.59; with context 0.89 / 0.86 / 0.75 -> 0.88 / 0.88 / 0.74 (no gain on the seven
exercises, because the context already carries trunk and hand height). With the dragon flag templates added (8 exercises, 6800 reps)
the same comparison gives 0.887 / 0.911 / 0.777 without and 0.892 / 0.924 / 0.790 with segments; pattern only 0.57 -> 0.74 on an unseen
variant. Dragon flag recall on an unseen variant: 0.97 -> 1.00 with context, 0.60 -> 0.90 on pattern alone. (In these templates the
shoulder hinge also moves, because the hands stay on the bar, so hinge angles alone already separate it; the body-line angle is the
stronger signal for a free-hanging or flat-body move that this bank does not yet contain.)

## Left/right asymmetry (archer pull-up)

The two sides used to be averaged everywhere. The classifier context now has two more values, computed in frontal/oblique views only
(side-on views give neutral values, because one arm hides the other): the elbow range difference between the arms (0 = both move
equally, 1 = one arm static) and their correlation (1 = in step, <= 0 = taking turns). An arm pointing at the camera has an unstable
2D elbow angle, so asymmetry stays neutral unless both arms are seen at length and one of them moves. `halves_knn.py`, 8 exercises:
unseen variant / unseen azimuths / both unseen 0.892 / 0.924 / 0.790 -> 0.919 / 0.967 / 0.821; pull-up recall on an unseen variant
0.19 -> 0.69, archer pull-up 0.95 -> 0.77 (the confusion moves, it does not vanish; the templates are perfectly symmetric or perfectly
one-sided, so this is optimistic). In the segmenter, set detection falls back to each arm alone when the pooled arms are not
periodic (`Cfg.per_arm`; no effect on any synthetic case so far, because loosening the drift limit was enough), and the primary angle
follows the moving side when one arm moves less than 60 % of the other.

## PCA embedding experiment (`embed_pca.py`)

`python 4_synthetic/embed_pca.py [--real out/keypoints.npz]` projects the bank to 2D with PCA (pattern only, context only, both) and
draws `bank/eval/pca_embedding.png` (+ `pca_report.md`): by exercise, and the combined embedding by camera view. A 5-NN in the 2D
embedding scores 0.84 / 0.89 / 0.91 against 0.99 / 0.99 / 1.00 in the full space, so the picture shows the main structure and
throws away the fine separation. With `--real`, the peak-to-peak cycles of real sets are projected onto the combined embedding.

## Upper/lower-body pattern kNN (`halves_knn.py`)

Separate shape distance for upper (elbow, shoulder) and lower (hip, knee) curves, absolute angles ignored, combined by the max of the
two similarities. `python 4_synthetic/halves_knn.py` compares that rule with variants (gated curves, both-halves-active rule,
ROM-weighted mean, plain mean, upper/lower only, and a 50/50 blend with the context features); results in `bank/eval/halves_report.md`.
Findings on the synthetic bank: max-of-halves holds up better than the 4-joint pattern vector when a variant changes only one half
(squat held-out recall 0.80 vs 0.38), but strict pull-up, handstand push-up and push-up share one upper-body pattern with static legs,
so they are only separated once context is added.

## In the pipeline

`1_core_pipeline/exercise_classifier.py` holds the signature code (shared with `make_bank.py`) and classifies each set found by
`session_segmenter.py`; the result is `sets[i]["exercise"]` in `sets.json` and one printed line per set. It compares peak-to-peak
cycles (the segmenter's own rep windows omit the rest ends and would not match the bank's full cycles). The bank is
`bank/reference_bank.npz` (rebuilt by `make_bank.py`, 6.8 MB, committed).

Pipeline-level check on synthetic keypoints (animation -> projection -> noise -> segmenter -> classifier, one 5-rep set per run):
- bank as shipped, camera 0/45/90 deg: 50 of 51 runs detected a set, all 50 named correctly (49 with exactly 5 reps)
- held out: the variant removed from the bank, camera 22/67/112/157 deg, 5 deg elevation: 67 of 68 detected, 61 correct
  (all 8 dragon flag runs right, but the other variant, full or tuck, stays in the bank, so that is an optimistic test).
  All 7 errors are pull-ups named archer pull-up (reported with "high" confidence), so the confidence is not calibrated.
