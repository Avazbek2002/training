#!/usr/bin/env python3
"""
eval_dataset.py - score RTMPose, ViTPose, TTA and their ensemble against labelled still images
(built for the TrainingData.pro / UniqueData "pose_estimation" sample, 18-point annotations).

For every image it runs each model, then derives these rows from the same predictions:
  <model>: orig only        plain model on the image as given (no inversion handling)
  <model>: +rot              original and 180-rotated image, best one kept (the pipeline's trick)
  <model>: +rot +TTA        ... plus mirrored (and optional rescaled) views, fused
  ensemble: +rot             RTMPose and ViTPose fused
  ensemble: +rot +TTA       all models, all views fused

Scores are computed on the 13 joints the pipeline uses (nose, shoulders, elbows, wrists, hips,
knees, ankles), separately for ALL / INVERTED / UPRIGHT images (inverted = in the ground truth the
ankles are above the hips):
  NME      mean joint error / body size (bbox diagonal of the ground-truth joints), 95% bootstrap CI
  PCK@.05  share of joints within 5% of body size (missed person = all joints wrong); also @.10
  angles   mean absolute error (degrees) of elbow, shoulder-opening, hip, knee angles - the metric
           that matters for form analysis
  LR-swap  share of images where mirroring left/right labels fits the truth much better
Ground-truth points flagged "Presumed_Location" or occluded are skipped unless --include-presumed.

Setup (same libs as the pipeline) and hspu_pipeline.py in the same folder.
Usage:
  python eval_dataset.py ./pose_dataset --inspect                 # check parsing + joint order first
  python eval_dataset.py ./pose_dataset --out ./eval --device cuda
  python eval_dataset.py ./pose_dataset --out ./eval --tta-scales 1.0,1.25 --viz 8

The dataset folder may hold images/, annotations.xml (CVAT style) or the Hugging Face layout
(images.tar.gz + pose_estimation.csv with a `shapes` column). Never point it at the "collages"
(images with the skeleton drawn on them); those folders are ignored.
"""
import argparse
import csv
import json
import re
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import hspu_pipeline as hp

# --- skeletons ------------------------------------------------------------------------------
OP_NAMES = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
            "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear"]
COCO_FROM_OP = [0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]   # COCO-17 index -> OpenPose-18 index
KEYJ = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
COCO_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
              "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
ANGLES = {"elbow": [(5, 7, 9), (6, 8, 10)], "shoulder": [(11, 5, 7), (12, 6, 8)],
          "hip": [(5, 11, 13), (6, 12, 14)], "knee": [(11, 13, 15), (12, 14, 16)]}
SYM = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
PART_IDX = {("nose", None): 0, ("neck", None): 1, ("shoulder", "r"): 2, ("elbow", "r"): 3, ("wrist", "r"): 4,
            ("shoulder", "l"): 5, ("elbow", "l"): 6, ("wrist", "l"): 7, ("hip", "r"): 8, ("knee", "r"): 9,
            ("ankle", "r"): 10, ("hip", "l"): 11, ("knee", "l"): 12, ("ankle", "l"): 13, ("eye", "r"): 14,
            ("eye", "l"): 15, ("ear", "r"): 16, ("ear", "l"): 17}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_DIRS = ("collage", "mask", "viz", "_eval")


# --- dataset loading ------------------------------------------------------------------------
def op_index(label):
    """Label ("3", "right_elbow", "R-Elbow", ...) -> OpenPose-18 index, or None."""
    label = (label or "").strip()
    if label.isdigit():
        i = int(label)
        return i if 0 <= i < 18 else None
    toks = [t for t in re.split(r"[^a-z]+", label.lower()) if t]
    side = "r" if {"r", "right"} & set(toks) else "l" if {"l", "left"} & set(toks) else None
    for part in ("nose", "neck", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "foot", "eye", "ear"):
        if part in toks:
            part = "ankle" if part == "foot" else part
            return PART_IDX.get((part, side if part not in ("nose", "neck") else None))
    return None


def safe_extract(tgz, dest):
    dest = Path(dest).resolve()
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if not (dest / m.name).resolve().is_relative_to(dest) or m.issym() or m.islnk():
                sys.exit(f"refusing unsafe path in archive: {m.name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                       # older Python without extraction filters
            tf.extractall(dest)


def find_images(root):
    root = Path(root)
    cands = [p for d in (root, root / "data") if d.is_dir() for p in sorted(d.iterdir())
             if p.is_file() and p.suffix.lower() in (".gz", ".tgz", ".tar") and "mask" not in p.name.lower()]
    for tg in cands:
        if not tarfile.is_tarfile(tg):
            continue
        dest = root / "_extracted" / re.sub(r"[^A-Za-z0-9]+", "_", tg.name)
        if not dest.exists():
            print(f"extracting {tg.name} ...")
            dest.mkdir(parents=True)
            safe_extract(tg, dest)
    imgs = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root)).lower()
        if p.suffix.lower() in IMG_EXT and not any(w in rel for w in SKIP_DIRS):
            imgs.setdefault(p.stem, p)
    return imgs


def collect_points(container):
    """All single-point shapes under an XML element -> (dict op_idx -> (x, y, uncertain), info)."""
    pts, unnamed, vals, info = {}, [], [], dict(duplicates=0, occluded=0, presumed=0)
    for el in container.iter():
        if el is container or el.get("points") is None:
            continue
        xy = [tuple(float(v) for v in q.split(",")[:2]) for q in el.get("points").split(";") if q.strip()]
        if len(xy) != 1:
            continue
        presumed = False
        for at in el.findall("attribute"):
            if (at.get("name") or "").lower().startswith("presumed"):
                v = (at.text or "").strip()
                vals.append(v)
                presumed = v.lower() in ("true", "yes", "1", "presumed")
        occluded = (el.get("occluded") or "0") in ("1", "true")
        info["presumed"] += presumed
        info["occluded"] += occluded
        rec = (xy[0][0], xy[0][1], presumed or occluded)
        i = op_index(el.get("label"))
        if i is None:
            unnamed.append(rec)
        elif i in pts:
            info["duplicates"] += 1
        else:
            pts[i] = rec
    if not pts and len(unnamed) == 18:             # unnamed labels: assume the stated order 0..17
        pts = {i: r for i, r in enumerate(unnamed)}
    info["values"] = vals
    return pts, info


PT_RE = re.compile(r"'label':\s*'(\d+)',\s*'points':\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)"
                   r"(?:,\s*'attributes':\s*\{([^}]*)\})?")


def parse_py_literal(text):
    """Rows like [{'type': 'points', 'label': '3', 'points': (x, y), 'attributes': {...: 'true'}}, ...]
    (the real file). A row with one corrupted token falls back to a regex over the point entries."""
    import ast
    pts, info = {}, dict(duplicates=0, occluded=0, presumed=0, values=[], fallback=False)
    try:
        items = ast.literal_eval(text)
        recs = [(str(d["label"]), d["points"], " ".join(str(v) for v in d.get("attributes", {}).values()))
                for d in items if d.get("type") == "points" and len(d["points"]) == 2
                and not isinstance(d["points"][0], (tuple, list))]
    except Exception:
        info["fallback"] = True
        recs = [(m.group(1), (float(m.group(2)), float(m.group(3))), m.group(4) or "") for m in PT_RE.finditer(text)]
    for label, (x, y), attr in recs:
        i = op_index(label)
        flag = "true" in attr.lower()
        info["values"].append("true" if flag else "false")
        info["presumed"] += flag
        if i is None:
            continue
        if i in pts:
            info["duplicates"] += 1
        else:
            pts[i] = (float(x), float(y), flag)
    return pts, info


def parse_shapes_text(text):
    text = (text or "").strip()
    if text.startswith("[{'") or text.startswith('[{"'):
        pts, info = parse_py_literal(text)
        if pts:
            return pts, info
    try:
        return collect_points(ET.fromstring("<r>" + text + "</r>"))
    except ET.ParseError:
        pass
    try:                                              # JSON fallback: dicts with label + points
        obj, pts, un = json.loads(text), {}, []
        def walk(o):
            if isinstance(o, dict):
                if "points" in o and "label" in o:
                    p = o["points"]
                    p = p[0] if isinstance(p[0], (list, tuple)) else p
                    i = op_index(str(o["label"]))
                    if i is not None and i not in pts:
                        pts[i] = (float(p[0]), float(p[1]), bool(o.get("occluded")))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(obj)
        return pts, dict(duplicates=0, occluded=0, presumed=0, values=[])
    except Exception:
        return {}, dict(duplicates=0, occluded=0, presumed=0, values=[])


def load_gt(root):
    """-> {image stem: (points dict, info, (W, H) or None)} and a description of the source."""
    root = Path(root)
    xmls = [p for p in sorted(root.rglob("*.xml")) if not any(w in str(p).lower() for w in SKIP_DIRS)]
    if xmls:
        gt, vals = {}, []
        for im in ET.parse(xmls[0]).getroot().iter("image"):
            stem = Path(im.get("name") or im.get("id") or "").stem
            pts, info = collect_points(im)
            wh = (int(float(im.get("width"))), int(float(im.get("height")))) if im.get("width") else None
            gt[stem] = (pts, info, wh)
            vals += info["values"]
        return gt, f"{xmls[0]} ({len(gt)} images)"
    csvs = sorted(root.rglob("*.csv"))
    for c in csvs:
        with open(c, newline="", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
        if rows and "shapes" in {k.lower() for k in rows[0]}:
            key = {k.lower(): k for k in rows[0]}
            gt = {}
            for r in rows:
                pts, info = parse_shapes_text(r[key["shapes"]])
                name = r[key["image_name"]] if "image_name" in key else r[key.get("image_id", key["shapes"])]
                gt[Path(str(name).strip()).stem] = (pts, info, None)
            return gt, f"{c} ({len(gt)} rows)"
    sys.exit("no annotations.xml / CSV with a 'shapes' column found (run with --inspect and send me the output)")


def to_coco(pts, include_presumed):
    k = np.full((17, 2), np.nan)
    ok = np.zeros(17, bool)
    for c, o in enumerate(COCO_FROM_OP):
        if o in pts:
            k[c] = pts[o][:2]
            ok[c] = include_presumed or not pts[o][2]
    return k, ok


def inverted_gt(k, ok):
    def m(ids):
        v = [k[i, 1] for i in ids if np.isfinite(k[i, 1])]
        return np.mean(v) if v else np.nan
    sho, hip, ank = m((5, 6)), m((11, 12)), m((15, 16))
    return bool(ank < hip < sho) if np.isfinite([sho, hip, ank]).all() else False


def headdown_gt(k, ok):
    """Looser than inverted_gt: head below the hips, or ankles above the hips (any head-down / legs-up pose)."""
    def m(ids):
        v = [k[i, 1] for i in ids if np.isfinite(k[i, 1])]
        return np.mean(v) if v else np.nan
    hip, ank, nose = m((11, 12)), m((15, 16)), k[0, 1]
    return bool((np.isfinite(hip) and np.isfinite(nose) and nose > hip) or (np.isfinite(hip) and np.isfinite(ank) and ank < hip))


def inspect(root, gt, src, images):
    print(f"\nannotations: {src}\nimages found: {len(images)} (collage/mask folders ignored)")
    matched = [s for s in gt if s in images]
    print(f"annotation entries matching an image: {len(matched)} of {len(gt)}")
    labels, vals, mapped = {}, {}, {}
    for stem, (pts, info, wh) in gt.items():
        for v in info["values"]:
            vals[v] = vals.get(v, 0) + 1
        mapped[len(pts)] = mapped.get(len(pts), 0) + 1
    print("points per image (how many joints were understood):", dict(sorted(mapped.items())))
    print("Presumed_Location values seen:", vals or "none (all points will be scored)")
    if matched:
        stem = matched[0]
        pts, info, wh = gt[stem]
        print(f"\nfirst image {stem}: {info}")
        for i in sorted(pts):
            print(f"  op#{i:2d} {OP_NAMES[i]:11s} x={pts[i][0]:7.1f} y={pts[i][1]:7.1f} uncertain={pts[i][2]}")
        img, mode = read_for_gt(images[stem], pts)
        print(f"image {img.shape[1]}x{img.shape[0]}, read mode: {mode}")
        for i, (x, y, u) in pts.items():
            r_ = max(6, img.shape[1] // 160)
            cv2.circle(img, (int(x), int(y)), r_, (0, 0, 255) if u else (0, 255, 0), -1)
            cv2.putText(img, f"{i}", (int(x) + r_, int(y) - r_), cv2.FONT_HERSHEY_SIMPLEX, r_ / 4, (255, 255, 0), max(2, r_ // 3))
        out = Path("inspect_joints.jpg")
        cv2.imwrite(str(out), img)
        print(f"\nwrote {out}: numbers are the dataset's point indices (green = accurate, red = presumed/occluded).\n"
              "CHECK: 0 nose, 1 neck, 2 right shoulder, 5 left shoulder, 8 right hip, 11 left hip, 10/13 ankles.\n"
              "If the numbers sit on the wrong body parts, tell me what you see and I will change the mapping.")
    if not matched:
        print("NOTHING MATCHED: image names and annotation names differ. First few of each:")
        print("  images:", list(images)[:5], "\n  annotations:", list(gt)[:5])


def read_for_gt(path, pts):
    """Read an image so that the ground-truth coordinates fall inside it. Phone photos carry an EXIF
    rotation tag; annotation tools differ on whether they applied it. Try the default (rotated) read,
    then the raw-pixel read, and keep the one the labels fit."""
    img = cv2.imread(str(path))
    xy = np.array([(p[0], p[1]) for p in pts.values()]) if pts else np.zeros((0, 2))
    def fits(im):
        return len(xy) == 0 or (xy[:, 0].max() <= im.shape[1] + 2 and xy[:, 1].max() <= im.shape[0] + 2)
    if fits(img):
        return img, "default"
    raw = cv2.imread(str(path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    if raw is not None and fits(raw):
        return raw, "raw pixels (EXIF rotation ignored)"
    return img, "MISMATCH"


# --- model runs -----------------------------------------------------------------------------
def short(label):
    fam, _, rest = label.partition(":")
    return {"rtmpose": "RTMPose", "vitpose": "ViTPose"}.get(fam, fam) + "-" + rest.split("/")[-1].replace("vitpose-", "")


def nan_pose():
    return np.full((17, 2), np.nan, np.float32), np.zeros(17, np.float32)


def run_model(label, body, paths, views, conf, cache_dir, load):
    V = 1 + len(views)
    key = f"{label}|{len(paths)}|{V}|{conf}|{[p.name for p in paths][:3]}"
    cache = Path(cache_dir) / (re.sub(r"[^A-Za-z0-9]+", "_", label) + ".npz")
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if str(d["key"]) == key:
            print(f"{short(label)}: using cached predictions")
            return {k: d[k] for k in ("vk", "vs", "ok", "os", "orient")}
    N = len(paths)
    vk, vs = np.full((N, V, 17, 2), np.nan, np.float32), np.zeros((N, V, 17), np.float32)
    ok_, os_ = np.full((N, 17, 2), np.nan, np.float32), np.zeros((N, 17), np.float32)
    orient = np.zeros(N, np.int8)                       # 0 none, 1 orig, 2 rot
    t0 = time.time()
    for i, p in enumerate(paths):
        img = load(i)
        r = hp.predict_views(img, body, "both", conf, True, views)
        if r is not None:
            orient[i] = 2 if r["name"] == "rot" else 1
            for v, (k, s) in enumerate(zip(r["Ks"], r["Ss"])):
                if k is not None:
                    vk[i, v], vs[i, v] = k, s
        r0 = hp.predict_views(img, body, "orig", conf, False, [])
        if r0 is not None:
            ok_[i], os_[i] = r0["Ks"][0], r0["Ss"][0]
        print(f"\r{short(label)}: {i + 1}/{N} images", end="", flush=True)
    print(f"  ({(time.time() - t0) / max(N, 1):.2f} s/image, all passes)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vk=vk, vs=vs, ok=ok_, os=os_, orient=orient, key=key)
    return dict(vk=vk, vs=vs, ok=ok_, os=os_, orient=orient)


def fuse_rows(Ks, Ss, conf):
    """Fuse any number of [17,2] views (NaN = missing) into one pose; (nan_pose) if none."""
    got = [(k, s) for k, s in zip(Ks, Ss) if np.isfinite(k).any()]
    if not got:
        return nan_pose()
    if len(got) == 1:
        return got[0]
    st = hp.person_stats(got[0][0], got[0][1], conf)
    size = st["size"] if st else 300.0
    k, s, _ = hp.fuse_keypoints([g[0] for g in got], [g[1] for g in got], size)
    return k, s


def build_rows(res, N, conf):
    rows = {}
    labels = list(res)
    for lab in labels:
        r, n = res[lab], short(lab)
        rows[f"{n}: orig only"] = r["ok"].astype(float)
        rows[f"{n}: +rot"] = r["vk"][:, 0].astype(float)
        if r["vk"].shape[1] > 1:
            rows[f"{n}: +rot +TTA"] = np.stack([fuse_rows(list(r["vk"][i]), list(r["vs"][i]), conf)[0] for i in range(N)])
    if len(labels) > 1:
        rows["ensemble: +rot"] = np.stack([fuse_rows([res[l]["vk"][i, 0] for l in labels],
                                                       [res[l]["vs"][i, 0] for l in labels], conf)[0] for i in range(N)])
        if all(res[l]["vk"].shape[1] > 1 for l in labels):
            rows["ensemble: +rot +TTA"] = np.stack([fuse_rows(
                [res[l]["vk"][i, v] for l in labels for v in range(res[l]["vk"].shape[1])],
                [res[l]["vs"][i, v] for l in labels for v in range(res[l]["vk"].shape[1])], conf)[0] for i in range(N)])
    return rows


# --- scoring --------------------------------------------------------------------------------
def score_rows(rows, G, ok, size, inv, bootstrap, rng):
    N = len(size)
    out, per_image = {}, {}
    for name, P in rows.items():
        det = np.isfinite(P[:, KEYJ]).any(axis=(1, 2))
        E = np.linalg.norm(P - G, axis=-1) / size[:, None]
        E = np.where(ok, E, np.nan)
        nme_i = np.where(det, np.nanmean(E[:, KEYJ], axis=1), np.nan)
        per_image[name] = nme_i
        Gs = np.where(ok[..., None], G, np.nan)
        Pw = P[:, FLIP_IDX]
        Ew = np.where(ok, np.linalg.norm(Pw - G, axis=-1) / size[:, None], np.nan)
        sw = np.array([np.nanmean(Ew[i, KEYJ]) < 0.5 * np.nanmean(E[i, KEYJ]) and np.nanmean(E[i, KEYJ]) > 0.08
                       if det[i] and np.isfinite(E[i, KEYJ]).any() else False for i in range(N)])
        ang = {}
        for an, trips in ANGLES.items():
            errs = np.full((N, len(trips)), np.nan)
            for ti, (a, b, c) in enumerate(trips):
                good = ok[:, a] & ok[:, b] & ok[:, c] & np.isfinite(P[:, [a, b, c]]).all(axis=(1, 2))
                ga, pa = hp.angle3(G[:, a], G[:, b], G[:, c]), hp.angle3(P[:, a], P[:, b], P[:, c])
                errs[:, ti] = np.where(good, np.abs(ga - pa), np.nan)
            ang[an] = errs
        out[name] = dict(det=det, E=E, ang=ang, sw=sw)
    return out, per_image


def summarise(sc, per_image, mask, rng, n_boot=2000):
    rows = []
    bname = next((k for k in sc if k.endswith(": +rot")), next(iter(sc)))
    base = (bname, per_image[bname])
    for name, d in sc.items():
        m = mask
        n = int(m.sum())
        E = d["E"][m][:, KEYJ]
        scored = np.isfinite(E).sum()
        det = d["det"][m]
        nme_i = per_image[name][m]
        def pck(t):
            tot = np.isfinite(d["E"][m][:, KEYJ]).sum()
            return 100 * np.sum(np.nan_to_num(E, nan=np.inf)[det] <= t) / max(tot, 1)
        ci = ""
        v = nme_i[np.isfinite(nme_i)]
        if len(v) > 1:
            bs = [rng.choice(v, len(v)).mean() for _ in range(n_boot)]
            ci = f"[{np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}]"
        delta = ""
        if name != base[0]:
            both = np.isfinite(per_image[name][m]) & np.isfinite(base[1][m])
            if both.sum() > 1:
                diff = per_image[name][m][both] - base[1][m][both]
                bs = [rng.choice(diff, len(diff)).mean() for _ in range(n_boot)]
                delta = f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]"
        angs = {k: (np.nanmean(v[m]) if np.isfinite(v[m]).any() else np.nan) for k, v in d["ang"].items()}
        rows.append(dict(config=name, n=n, detected=f"{100 * det.mean():.0f}%" if n else "-",
                         nme=float(np.nanmean(nme_i)) if np.isfinite(nme_i).any() else float("nan"), ci=ci,
                         d_vs_first=delta, pck05=pck(0.05), pck10=pck(0.10),
                         **{f"{k}_mae": v for k, v in angs.items()},
                         lr_swap=100 * float(d["sw"][m].sum()) / max(int(det.sum()), 1)))
    return rows


def fmt_table(title, rows):
    hdr = ["config", "n", "det", "NME [95% CI]", "ΔNME vs base", "PCK.05", "PCK.10", "elbow°", "shoulder°", "hip°", "knee°", "LRswap%"]
    lines = [f"### {title}", "", "| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    for r in rows:
        f = lambda x: "-" if not np.isfinite(x) else f"{x:.1f}"
        lines.append(f"| {r['config']} | {r['n']} | {r['detected']} | {r['nme']:.3f} {r['ci']} | {r['d_vs_first'] or '-'} | "
                     f"{r['pck05']:.0f} | {r['pck10']:.0f} | {f(r['elbow_mae'])} | {f(r['shoulder_mae'])} | "
                     f"{f(r['hip_mae'])} | {f(r['knee_mae'])} | {r['lr_swap']:.0f} |")
    return "\n".join(lines)


FLIP_IDX = hp.FLIP_IDX


def save_viz(out_dir, stems, paths, G, ok, P, nme_i, n, load):
    d = Path(out_dir) / "viz"
    d.mkdir(parents=True, exist_ok=True)
    order = [i for i in np.argsort(-np.nan_to_num(nme_i, nan=9.0))[:n]]
    for i in order:
        img = load(i).copy()
        for j in KEYJ:
            if ok[i, j] and np.isfinite(G[i, j]).all():
                cv2.circle(img, tuple(int(v) for v in G[i, j]), 7, (0, 255, 0), -1)
                if np.isfinite(P[i, j]).all():
                    cv2.line(img, tuple(int(v) for v in G[i, j]), tuple(int(v) for v in P[i, j]), (0, 255, 255), 2)
                    cv2.circle(img, tuple(int(v) for v in P[i, j]), 6, (0, 0, 255), -1)
        cv2.putText(img, f"{stems[i]}  NME {nme_i[i]:.3f}  green=truth red=prediction", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(d / f"{stems[i]}.jpg"), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="dataset folder (images + annotations.xml, or the Hugging Face files)")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--inspect", action="store_true", help="only check parsing and joint order, then exit")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps (mps = Apple GPU/Neural Engine)")
    ap.add_argument("--backends", default="rtmpose,vitpose")
    ap.add_argument("--mode", default="performance", choices=["performance", "balanced", "lightweight"])
    ap.add_argument("--vitpose-model", default="usyd-community/vitpose-base-simple")
    ap.add_argument("--tta-scales", default="1.0", help="extra scales fused with the mirrored view, e.g. 1.0,1.25")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--include-presumed", action="store_true", help="also score presumed/occluded ground-truth points")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--viz", type=int, default=0, help="save the N worst images of the last row")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.device = hp.resolve_device(a.device)
    hp.setup_threads()
    hp.describe_hardware(a.device)

    images = find_images(a.data)
    gt, src = load_gt(a.data)
    if a.inspect:
        inspect(Path(a.data), gt, src, images)
        return
    stems = [s for s in gt if s in images and len(gt[s][0]) >= 10]
    if a.limit:
        stems = stems[:a.limit]
    if not stems:
        sys.exit("no image has both a file and annotations; run with --inspect")
    paths = [images[s] for s in stems]
    N = len(stems)
    G, ok = np.zeros((N, 17, 2)), np.zeros((N, 17), bool)
    modes = []
    for i, s in enumerate(stems):
        G[i], ok[i] = to_coco(gt[s][0], a.include_presumed)
        im, mode = read_for_gt(paths[i], gt[s][0])
        modes.append(mode)
        if mode == "MISMATCH":
            print(f"WARNING: {paths[i].name}: ground-truth points fall outside the image ({im.shape[1]}x{im.shape[0]}); "
                  "its scores will be unreliable")
    if any(m.startswith("raw") for m in modes):
        print(f"note: {sum(m.startswith('raw') for m in modes)} image(s) are read without their EXIF rotation "
              "because that is what the labels fit")
    def load(i):
        if modes[i].startswith("raw"):
            return cv2.imread(str(paths[i]), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        return cv2.imread(str(paths[i]))
    allgt = np.where(np.isfinite(G).all(-1)[..., None], G, np.nan)
    ext = np.nanmax(allgt, axis=1) - np.nanmin(allgt, axis=1)
    size = np.hypot(ext[:, 0], ext[:, 1])
    inv = np.array([inverted_gt(G[i], ok[i]) for i in range(N)])
    hd = np.array([headdown_gt(G[i], ok[i]) for i in range(N)]) | inv
    print(f"{N} images with ground truth; {int(inv.sum())} fully inverted, {int(hd.sum())} head-down/legs-up (incl. those), "
          f"{N - int(hd.sum())} upright; "
          f"{int(ok[:, KEYJ].sum())} scored joints ({'presumed included' if a.include_presumed else 'presumed/occluded skipped'})")

    out = Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    views = hp.tta_views(True, [float(x) for x in a.tta_scales.split(",") if x.strip()])
    res = {}
    for n in [b.strip() for b in a.backends.split(",") if b.strip()]:
        body, label = hp.make_backend(SimpleNamespace(backend=n, vitpose_model=a.vitpose_model, mode=a.mode, device=a.device))
        res[label] = run_model(label, body, paths, views, a.conf, out / "cache", load)
        del body
    rows = build_rows(res, N, a.conf)
    rng = np.random.default_rng(a.seed)
    sc, per_image = score_rows(rows, G, ok, size, inv, True, rng)

    md = [f"# Pose evaluation: {N} images, {int(inv.sum())} fully inverted, {int(hd.sum())} head-down/legs-up\n",
          f"models: {', '.join(short(l) for l in res)}; TTA views: mirror" + (f" x scales {a.tta_scales}" if a.tta_scales != "1.0" else "") +
          f"; image-level 95% bootstrap CIs; errors as a fraction of body size (bbox diagonal).\n"]
    allsum = {}
    for title, mask in (("ALL images", np.ones(N, bool)), ("FULLY INVERTED images (ankles above hips above shoulders)", inv),
                        ("HEAD-DOWN / LEGS-UP images (head below hips or ankles above hips)", hd),
                        ("UPRIGHT images (the rest)", ~hd)):
        if mask.sum() == 0:
            continue
        s = summarise(sc, per_image, mask, rng)
        allsum[title] = s
        md.append(fmt_table(f"{title} (n={int(mask.sum())})", s) + "\n")
    for lab, r in res.items():
        o = r["orient"]
        md.append(f"{short(lab)}: orientation chosen rot on {int((o == 2).sum())} of {N} images "
                  f"({int(((o == 2) & inv).sum())} of {int(inv.sum())} fully inverted, {int(((o == 2) & hd).sum())} of {int(hd.sum())} head-down).")
    if inv.sum() < 5:
        md.append(f"CAUTION: only {int(inv.sum())} fully inverted image(s) and {int(hd.sum())} head-down ones: treat those tables as "
                  "case studies (look at viz/), not statistics.")
    md.append(f"\nΔNME = paired difference to the first model's '+rot' row (negative = better), with its own 95% CI.")
    md.append("Small sample: with ~30 images, differences smaller than the CI width are noise. Compare the ΔNME column "
              "(paired difference with its own interval) rather than the NME columns.")
    text = "\n".join(md)
    (out / "results.md").write_text(text)
    json.dump({k: v for k, v in allsum.items()}, open(out / "results.json", "w"), indent=1, default=float)
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "inverted", "head_down"] + list(per_image))
        for i, s in enumerate(stems):
            w.writerow([s, int(inv[i]), int(hd[i])] + [f"{per_image[k][i]:.4f}" for k in per_image])
    if a.viz:
        last = list(rows)[-1]
        save_viz(out, stems, paths, G, ok, rows[last], per_image[last], a.viz, load)
    print("\n" + text + f"\n\nwrote {out}/results.md, results.json, per_image.csv" + (", viz/" if a.viz else ""))


if __name__ == "__main__":
    main()
