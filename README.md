# training: calisthenics session analysis from one phone camera

Off-the-shelf pretrained models only (no fine-tuning): 2D pose with RTMPose, optional 2D-to-3D lifting with MotionAGFormer
(and SAM 3D Body as an offline reference). Server-side for now.

```
1_core_pipeline/  video -> sets, reps, tempo, charts
    session_segmenter.py   main CLI: set start/end, rep count, tempo, joint-angle timeline (exercise-agnostic: loaded posture
                           + periodicity + hysteresis; squats/lunges via the leg path, --no-free-legs to switch off)
    hspu_pipeline.py       pose extraction (imported by the segmenter)
    athlete_identity.py    who is the athlete when several people are in frame: tracklets -> torso appearance (upright crop, colour histogram,
                           optional OSNet ReID) -> identities with a "never together = different people" rule -> follow ONE person
    tempo.py               per-rep rise/hold/fall phases and notation
    exercise_classifier.py names the exercise of each set (kNN on 4 hinge angles + 5 segment orientations (angle vs vertical) + posture context + left/right asymmetry vs a synthetic bank;
                           --no-classify to skip, --bank to choose the bank). Provisional: the bank is not validated on real video
    physics.py             joint-torque / tension model (opt-in with --tension; needs a side-on camera)
    eval_dataset.py, select_frames.py, make_linkedin_video.py   older handstand-era tools (import hspu_pipeline)
2_lift3d/         2D keypoints -> 3D and the comparison against 2D
    run_motionagformer.py  MotionAGFormer-B lifter (run_3d_e2e.py = segmenter -> lifter -> comparison)
    run_sam3d_body.py      SAM 3D Body per frame, box-prompted (run_sam3d_e2e.py = the same, end to end)
    run_gvhmr.py           GVHMR output converter (not exercised yet)
    compare_3d.py          report, angle charts, per-side table; --video writes the footage + angle-chart overlay video
    overlay_video.py, pose3d_common.py
3_utilities/      trim_clip.py (OpenCV trimmer when ffmpeg is missing), upload_minio.py, download_minio.py
4_synthetic/      Blender reference animations (8 exercises), 2D projections, kNN bank + evaluation, reference_bank.npz used by the classifier
tests/            synthetic tests (no models or videos needed):  bash tests/run_tests.sh
run_all.sh        every video in test_vids/ -> segmenter -> MotionAGFormer -> SAM 3D Body -> comparison + overlay, from scratch
```

## Run
```
python 1_core_pipeline/session_segmenter.py video.mp4 --out out            # sets, reps, tempo, charts, exercise name per set
bash run_all.sh                                                           # everything, for every video in test_vids/ (background, log in run_all.log)
SETS=1 SIDE=right DRYRUN=1 bash run_all.sh                                # options are documented at the top of run_all.sh
```

### Several people in frame: choose the athlete once
The pose pass keeps every person (`candidates.npz`) and groups them into identities over the whole recording. The run prints a person table
(time present, sets and reps of each person) and saves thumbnails in `out/persons/`. The default is the person present longest; if that is not you:
```
python 1_core_pipeline/session_segmenter.py --keypoints out/keypoints.npz --athlete 2 --out out2      # no new pose run
python 1_core_pipeline/session_segmenter.py video.mp4 --athlete-at 0.15,0.6,5 --out out               # the person at x=15%, y=60% of the frame at 5 s
python 1_core_pipeline/session_segmenter.py video.mp4 --reid-weights osnet_x1_0_msmt17.pt --out out    # add an OSNet ReID model to the colour histograms
```
Most reliable: **give screenshots of the athlete** (full body, cropped to one person, different poses, from the same session) in `athlete_shots/`:
```
python 1_core_pipeline/session_segmenter.py session.mov --athlete-ref athlete_shots --reid-weights weights/osnet/<weights file> --out out
python 1_core_pipeline/session_segmenter.py --keypoints out/keypoints.npz --athlete-ref athlete_shots --ref-threshold 0.55 --out out2   # re-run from the caches, no pose or video
```
The screenshots are embedded once (frozen OSNet, nothing is trained); every tracklet is then compared with them about once a second, with the median of
three neighbouring checks deciding. Between a "you" check and a "someone else" check the frames become a gap, and two detections in one frame can never both be you.
Clear matches from the footage join the gallery, so views the screenshots lack (handstand, side-on) are learned. The run prints how much of the session is verified,
per minute, and writes `out/athlete_verification.png` (score of every check over time). To re-embed new screenshots, run on the video again.
Use a ReID-trained OSNet (multi-source / msmt17 / market1501), not an ImageNet-only backbone; `--reid-input raw` is for ONNX exports that normalise inside
(BGR 0-255). `--max-people` (default 6) sets how many people per frame the pose pass keeps.

`--reid-weights` takes an OSNet checkpoint (`.pt`/`.pth`, needs torchreid) or an `.onnx` export. Without it, identities use colour histograms of the shirt
and thighs. `out/identity_similarity.png` shows whether appearance separates the people in your footage (same person vs different people);
`--athlete-mode activity` is the old "whoever moves most" rule. A crossing ends a tracklet instead of guessing, so a second or so around a crossing can be a gap.

## Environments (what run_all.sh expects)
* **Base python** (`PYBASE`): numpy, scipy, opencv, matplotlib, onnxruntime(-gpu), rtmlib, torch. Runs 2D pose, MotionAGFormer, the comparison.
* **`sam3d` env** (`PYSAM`): torch built for your GPU, opencv-python-headless (the GUI build needs libGL), and the
  [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) requirements. Checkpoints are gated on Hugging Face (request access, then `hf auth login`).
* **MotionAGFormer** repo cloned next to this one (`../MotionAGFormer`) with its `motionagformer-b-h36m.pth.tr` checkpoint.
`run_all.sh` checks all of this before it deletes or runs anything.

## Findings so far (see the conversation history for numbers)
* Reps and tempo come from 2D and do not depend on the camera angle. Torque needs a side-on camera.
* MotionAGFormer keeps arm timing well (r about 0.9 vs 2D) but compresses amplitude and invents knee flexion on hanging poses; on inverted
  poses (handstand) it also invents hip flexion. SAM 3D Body is cleaner on bone lengths but guesses the hidden limb badly side-on.
* Both 3D models agree on hip flexion (the kip) on the muscle-up clips.
* No 3D ground truth yet: the plan is multi-camera triangulation (Pose2Sim or OpenCap) for reference data, then exercise classification.
