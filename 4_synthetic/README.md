# 4_synthetic: synthetic 3D reference animations

Kinematic reference motions made in Blender (COCO-17 joints, 30 fps, metres, Z up).
One folder per exercise under `animations/`. Each variant has:

- `joints_<variant>.npy` / `.json`: one rep, shape (frames, 17, 3), plus joint order, bone lengths and axes
- `joints_<variant>_3reps.npy` / `.json`: three reps back to back with a pause at each end (rep boundaries in the JSON)
- `angles_<variant>[_3reps].csv`: elbow, shoulder, hip, knee angles from the joints (interior angles; read with `pandas.read_csv(path, comment="#")`)
- `make_<exercise>.py` and `<exercise>.blend`: the generator script and the Blender scene

Exercises: muscleup (strict, kip), pullup (strict, kip), archer_pullup (left, right, alternating),
handstand_pushup (strict, wide), pushup (strict, wide), squat (parallel, deep), pistol (full, half).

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
(trunk verticality, hand height, ankle height). Default 15 variants x 8 azimuths x 10 sets x 5 reps = 6000 reps (19 s), deterministic per `--seed`.
`bank/bank.npz` is regenerated, not committed; `bank/meta.json` and `bank/eval/` are.

`python 4_synthetic/eval_bank.py` runs a kNN (k=5) over feature sets and four splits (test reps never share a set with training reps):
grouped CV, leave-one-variant-out, unseen azimuths, and both. See `bank/eval/report.md`, `confusion.png`, `azimuth_heatmap.png`.

What it shows (synthetic templates, 7 exercises, so read it as a design check, not a performance claim):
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
exercises, because the context already carries trunk and hand height). The new channels matter for exercises the bank does not
contain yet (a dragon flag needs its own template, see `animations/`), which this synthetic evaluation cannot test.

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
`bank/reference_bank.npz` (rebuilt by `make_bank.py`, 6 MB, committed).

Pipeline-level check on synthetic keypoints (animation -> projection -> noise -> segmenter -> classifier, one 5-rep set per run):
- bank as shipped, camera 0/45/90 deg: 43 of 45 runs detected a set, all 43 named correctly (42 with exactly 5 reps)
- held out: the variant removed from the bank, camera 22/67/112/157 deg, 5 deg elevation: 58 of 60 detected, 50 correct
  (51 before the segment channels; one archer pull-up now reads as pull-up).
  All 7 errors are pull-ups named archer pull-up (reported with "high" confidence), so the confidence is not calibrated.
