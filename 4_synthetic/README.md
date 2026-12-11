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
