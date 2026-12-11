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
