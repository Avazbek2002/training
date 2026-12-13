# OSNet weights (ReID)

Put the OSNet checkpoint here, e.g. `osnet_x1_0_msmt17.pt` (or an `.onnx` export). Files in this folder are git-ignored (too large to commit);
only this README is tracked.

    python 1_core_pipeline/session_segmenter.py session.mov --reid-weights weights/osnet/osnet_x1_0_msmt17.pt --out out

A `.pt` / `.pth` file needs torchreid (`pip install git+https://github.com/KaiyangZhou/deep-person-reid.git`); an `.onnx` file needs only onnxruntime.
