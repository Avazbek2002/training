#!/usr/bin/env bash
# Every video in test_vids -> 2D pose, sets, reps, tempo -> MotionAGFormer 3D -> SAM 3D Body 3D -> comparison + overlay video.
# Reuses nothing: each video's result folder is deleted and rebuilt. Depends only on the .py files already in 1_core_pipeline/ and 2_lift3d/.
#
#   bash run_all.sh                                  # test_vids/ -> analysis_results/   (both next to this script)
#   bash run_all.sh test_vids analysis_results       # explicit folders
#   bash run_all.sh test_vids/muscle_ups.MOV out     # one video
#   SETS=1 bash run_all.sh                           # only set 1 of each video (default: every detected set, at most MAX_SETS=3)
#   SIDE=right bash run_all.sh                       # force the limb used for angles (default auto: side-on view -> better-seen side)
#   FG=1 bash run_all.sh                             # stay in the foreground (default: background + follow the log)
#   DRYRUN=1 bash run_all.sh                         # print the plan, run and delete nothing
#
# Output per video:   <results>/<name>/            keypoints.npz sets.json angles/tempo charts ...      (2D analysis)
#                     <results>/<name>/cmp3d_setK/ report.md report.json compare_angles.png skeleton_views.png compare_overlay.mp4
#                     <results>/summary.md         one table over every video and set;   <results>/logs/<name>.log
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARG_IN="${1:-test_vids}"; ARG_RES="${2:-analysis_results}"
[[ "$ARG_IN" = /* ]] || ARG_IN="$PWD/$ARG_IN"; [[ -e "$ARG_IN" ]] || ARG_IN="$HERE/${1:-test_vids}"
[[ "$ARG_RES" = /* ]] || { [[ -n "${2:-}" ]] && ARG_RES="$PWD/$2" || ARG_RES="$HERE/$ARG_RES"; }
mkdir -p "$ARG_RES/logs" 2>/dev/null; RES="$(cd "$ARG_RES" && pwd)"

# ---- relaunch in the background (survives a closed terminal) ------------------------------------------------------------
if [[ -z "${_BG:-}" && "${FG:-}" != "1" && "${DRYRUN:-}" != "1" ]]; then
  nohup env _BG=1 bash "$0" "$ARG_IN" "$RES" > "$HERE/run_all.log" 2>&1 &
  echo "started (pid $!), following $HERE/run_all.log  - Ctrl+C stops following only"; sleep 1; exec tail -n +1 -f "$HERE/run_all.log"
fi
set -uo pipefail

# ---- settings (all relative to this script's folder; override with environment variables) ----------------------------------
PYBASE="${PYBASE:-/opt/conda/bin/python}"            # 2D pose, MotionAGFormer, comparison, overlay (needs rtmlib, onnxruntime, torch, cv2, scipy, matplotlib)
PYSAM="${PYSAM:-/opt/conda/envs/sam3d/bin/python}"   # SAM 3D Body (needs `import sam_3d_body` to work)
SEG="$HERE/1_core_pipeline/session_segmenter.py"
L3="$HERE/2_lift3d"
MAG_REPO="${MAG_REPO:-$HERE/../MotionAGFormer}"
MAG_CKPT="${MAG_CKPT:-$MAG_REPO/checkpoint/motionagformer-b-h36m.pth.tr}"
SAM_REPO="${SAM_REPO:-$HERE/../sam-3d-body}"
SAM_DIR="${SAM_DIR:-$SAM_REPO/checkpoints/sam-3d-body-dinov3}"
SETS="${SETS:-all}"; MAX_SETS="${MAX_SETS:-3}"; PAD="${PAD:-3}"; SIDE="${SIDE:-auto}"
PERSON_HEIGHT="${PERSON_HEIGHT:-1.3}"; SAM_FPS="${SAM_FPS:-10}"; DEVICE="${DEVICE:-cuda}"

# ---- videos ------------------------------------------------------------------------------------------------------------
if [[ -d "$ARG_IN" ]]; then
  mapfile -t VIDEOS < <(find "$ARG_IN" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.m4v' -o -iname '*.avi' -o -iname '*.mkv' \) | sort)
elif [[ -f "$ARG_IN" ]]; then VIDEOS=("$ARG_IN"); else echo "not found: $ARG_IN"; exit 1; fi
[[ ${#VIDEOS[@]} -gt 0 ]] || { echo "no videos in $ARG_IN"; exit 1; }
echo "${#VIDEOS[@]} video(s) -> $RES"; printf '  %s\n' "${VIDEOS[@]}"

# ---- preflight: fail now, before deleting anything ------------------------------------------------------------------------
bad=0; need() { echo "MISSING: $*"; bad=1; }
for f in "$SEG" "$HERE/1_core_pipeline/hspu_pipeline.py" "$HERE/1_core_pipeline/tempo.py" "$HERE/1_core_pipeline/physics.py" \
         "$L3/run_motionagformer.py" "$L3/run_sam3d_body.py" "$L3/compare_3d.py" "$L3/overlay_video.py" "$L3/pose3d_common.py"; do
  [[ -f "$f" ]] || need "file $f"; done
[[ -d "$MAG_REPO" ]] || need "MotionAGFormer repo $MAG_REPO (MAG_REPO=...)"
[[ -f "$MAG_CKPT" ]] || need "MotionAGFormer checkpoint $MAG_CKPT (MAG_CKPT=...)"
[[ -f "$SAM_DIR/model.ckpt" && -f "$SAM_DIR/assets/mhr_model.pt" ]] || need "SAM 3D Body checkpoint files in $SAM_DIR (SAM_DIR=...)"
if [[ "${DRYRUN:-}" != "1" ]]; then
  [[ -x "$PYBASE" ]] || need "python $PYBASE (PYBASE=...)"; [[ -x "$PYSAM" ]] || need "python $PYSAM (PYSAM=...)"
  if [[ -x "$PYBASE" ]]; then
    "$PYBASE" -c "import numpy,scipy,cv2,matplotlib,onnxruntime,torch,rtmlib" 2>/tmp/_pf1 || { need "PYBASE packages: $(tail -n1 /tmp/_pf1)"; }
    "$PYBASE" "$L3/compare_3d.py" --help 2>/dev/null | grep -q -- "--video" || need "2_lift3d/compare_3d.py is an old version (no --video): take the newest from the chat"
  fi
  [[ -x "$PYSAM" ]] && { "$PYSAM" -c "import sys; sys.path.insert(0, r'$SAM_REPO'); import torch, cv2, sam_3d_body" 2>/tmp/_pf2 || need "PYSAM import: $(tail -n1 /tmp/_pf2)"; }
fi
[[ $bad -eq 0 ]] || { echo "fix the above, then re-run (nothing was deleted or run)"; exit 1; }
echo "preflight OK"

run() { echo; echo "\$ $*"; [[ "${DRYRUN:-}" == "1" ]] || "$@" < /dev/null; }   # </dev/null: ffmpeg etc. must not eat the set list read by the loop below
# "k t0 t1" per detected set (t0/t1 padded), one line each
sets_of() { "$PYBASE" - "$1" "$PAD" "$SETS" "$MAX_SETS" <<'PY'
import json, sys
S = json.load(open(sys.argv[1]))["sets"]; pad = float(sys.argv[2]); want = sys.argv[3]; cap = int(sys.argv[4])
ids = list(range(1, len(S) + 1))
ids = ids[:cap] if want == "all" else [int(x) for x in want.split(",") if 0 < int(x) <= len(S)]
for k in ids:
    s = S[k - 1]["summary"]; print(k, round(max(0.0, s["start_s"] - pad), 2), round(s["end_s"] + pad, 2))
PY
}

OK=(); FAIL=(); NOSET=()
for V in "${VIDEOS[@]}"; do
  NAME="$(basename "${V%.*}")"; OUT="$RES/$NAME"; LOG="$RES/logs/$NAME.log"
  echo; echo "################ $NAME ($(date +%H:%M:%S))"
  case "$V" in "$OUT"/*) echo "SKIPPED: video is inside $OUT"; FAIL+=("$NAME"); continue ;; esac
  [[ "${DRYRUN:-}" == "1" ]] && echo "would delete: $OUT" || { rm -rf -- "$OUT"; mkdir -p "$OUT"; }
  {
    echo "== 2D pose, sets, reps, tempo"
    run "$PYBASE" "$SEG" "$V" --out "$OUT" --overlay none || exit 1
    if [[ "${DRYRUN:-}" == "1" ]]; then echo "(dry run: sets are read from sets.json after the real run)"; exit 0; fi
    PLAN="$(sets_of "$OUT/sets.json")"
    [[ -n "$PLAN" ]] || { echo "NO SET detected in $NAME: nothing to lift in 3D"; exit 3; }
    rc=0
    while read -r K T0 T1; do
      CMP="$OUT/cmp3d_set$K"; echo; echo "== set $K: 3D on ${T0}-${T1}s"
      run "$PYBASE" "$L3/run_motionagformer.py" --keypoints "$OUT/keypoints.npz" --repo "$MAG_REPO" --ckpt "$MAG_CKPT" --out "$CMP" \
          --t0 "$T0" --t1 "$T1" --device "$DEVICE" --person-height "$PERSON_HEIGHT" || { echo "MotionAGFormer failed on set $K"; rc=1; }
      run "$PYSAM" "$L3/run_sam3d_body.py" --video "$V" --keypoints "$OUT/keypoints.npz" --repo "$SAM_REPO" --checkpoint "$SAM_DIR/model.ckpt" \
          --mhr "$SAM_DIR/assets/mhr_model.pt" --out "$CMP" --t0 "$T0" --t1 "$T1" --fps "$SAM_FPS" --device "$DEVICE" || { echo "SAM 3D Body failed on set $K"; rc=1; }
      run "$PYBASE" "$L3/compare_3d.py" --dir "$CMP" --keypoints "$OUT/keypoints.npz" --sets "$OUT/sets.json" --set "$K" --side "$SIDE" --video "$V" \
          || { echo "comparison failed on set $K"; rc=1; }
    done <<< "$PLAN"
    exit $rc
  } 2>&1 | tee "$LOG"
  case "${PIPESTATUS[0]}" in 0) OK+=("$NAME") ;; 3) NOSET+=("$NAME") ;; *) FAIL+=("$NAME") ;; esac
done

echo; echo "################ summary"
echo "ok:      ${#OK[@]}  ${OK[*]:-}"; echo "no set:  ${#NOSET[@]}  ${NOSET[*]:-}"; echo "failed:  ${#FAIL[@]}  ${FAIL[*]:-}"
[[ "${DRYRUN:-}" == "1" ]] && exit 0
"$PYBASE" - "$RES" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); L = ["| video | set | set (s) | 2D reps | model | bone CV | L/R asym | elbow r | shoulder r | hip 3D range | knee 3D range | cycles 3D | per-side elbow L / R |", "|" + "---|" * 13]
for rp in sorted(root.glob("*/cmp3d_set*/report.json")):
    R = json.load(open(rp)); ref = R["reference"]; vid = rp.parent.parent.name; k = rp.parent.name.replace("cmp3d_set", "")
    for m, r in R["models"].items():
        if "angles" not in r: L.append(f"| {vid} | {k} | {ref['set_s']} | {ref['reps_2d']} | {m} | no result |" + " |" * 7); continue
        ps = r.get("per_side_range_3d", {}).get("elbow", {})
        L.append(f"| {vid} | {k} | {ref['set_s'][0]}-{ref['set_s'][1]} | {ref['reps_2d']} | {m} | {r['bone_cv_median']} | {r['lr_asym_max']} | {r['angles']['elbow']['r_vs_2d']} | "
                 f"{r['angles']['shoulder']['r_vs_2d']} | {r['angles']['hip']['range_3d']} | {r['angles']['knee']['range_3d']} | {r['cycles_3d']['peaks']}/{r['cycles_3d']['valleys']} | {ps.get('left','-')} / {ps.get('right','-')} |")
L += ["", "L/R asym well above ~0.1, or a big per-side elbow gap, means one limb is being guessed (usually the one hidden from the camera)."]
(root / "summary.md").write_text("\n".join(L)); print("\n".join(L)); print(f"\nwrote {root}/summary.md")
PY
[[ ${#FAIL[@]} -eq 0 ]]
