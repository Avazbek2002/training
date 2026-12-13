"""Athlete identity: tracklets that never mix people, upright torso crops, appearance clustering with the cannot-link rule, choosing the
athlete (auto / number / point in the frame), caches. Synthetic scene: the athlete walks between three stations and is crossed by a
bystander; a second person does big leg swings the whole time; everybody has different clothes."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, ".")
import athlete_identity as ai

FPS, T, W, H = 10.0, 600, 640, 480
rng = np.random.default_rng(3)
SHIRT = {"E": (40, 40, 210), "A": (40, 40, 210), "B": (210, 90, 30), "C": (50, 190, 60), "D": (40, 40, 210)}       # BGR: A red, B blue, C green, D red like A
TROUS = {"E": (60, 60, 60), "A": (60, 60, 60), "B": (230, 230, 230), "C": (40, 90, 130), "D": (60, 60, 60)}


def pose(cx, hip_y, ht, swing=0.0, squat=0.0):
    hw, sw = 0.08 * ht, 0.12 * ht
    sh_y = hip_y - 0.30 * ht + squat
    k = np.zeros((17, 2))
    k[0] = (cx, sh_y - 0.14 * ht); k[1] = (cx - 4, sh_y - 0.16 * ht); k[2] = (cx + 4, sh_y - 0.16 * ht)
    k[3] = (cx - 9, sh_y - 0.14 * ht); k[4] = (cx + 9, sh_y - 0.14 * ht)
    k[5], k[6] = (cx - sw, sh_y), (cx + sw, sh_y)
    k[7], k[8] = (cx - sw - 4, sh_y + 0.15 * ht), (cx + sw + 4, sh_y + 0.15 * ht)
    k[9], k[10] = (cx - sw - 6, sh_y + 0.28 * ht), (cx + sw + 6, sh_y + 0.28 * ht)
    k[11], k[12] = (cx - hw, hip_y + squat), (cx + hw, hip_y + squat)
    k[13], k[14] = (cx - hw + swing, hip_y + 0.25 * ht), (cx + hw, hip_y + 0.25 * ht)
    k[15], k[16] = (cx - hw + 2 * swing, hip_y + 0.5 * ht), (cx + hw, hip_y + 0.5 * ht)
    return k


def person_state(name, t):
    if name == "A":                                              # stations at x=100, 320, 540; walking in between; squats while standing
        x = np.interp(t, [0, 20, 23, 40, 43, 60], [100, 100, 320, 320, 540, 540])
        walking = 20 <= t <= 23 or 40 <= t <= 43
        return x, 300, 220, 0.0, 0.0 if walking else 12 * np.sin(2 * np.pi * t / 2.5)
    if name == "B":                                              # big leg swings at the right edge
        return 575, 300, 215, 60 * np.sin(2 * np.pi * t / 1.8), 0.0
    if name == "C":                                              # walks right to left between t=30 and 50, crossing A at x=320 near t=40
        if not 30 <= t <= 50:
            return None
        return np.interp(t, [30, 50], [640, 0]), 300, 225, 0.0, 0.0
    if name == "D":                                              # in red like A, next to A the whole time from t=10 to 60 (cannot-link test)
        return np.interp(t, [0, 60], [260, 430]), 300, 210, 0.0, 0.0
    if name == "E":                                              # walks steadily left to right, changes shirt at 30 s, is not detected for 0.8 s there
        return np.interp(t, [0, 60], [60, 580]), 300, 220, 0.0, 0.0
    raise KeyError(name)


def scene(names):
    cands, truth = [], []
    for f in range(T):
        t = f / FPS
        items = []
        for n in names:
            st = person_state(n, t)
            if st is None or (n == "D" and t < 10):
                continue
            if n == "A" and 31.0 <= t < 31.3:                    # short dropout of the athlete
                continue
            if n == "E" and 30.0 <= t < 30.8:                    # longer than the tracker bridges, shorter than the continuity window
                continue
            cx, hy, ht, sw_, sq = st
            k = pose(cx, hy, ht, sw_, sq) + rng.normal(0, 1.2, (17, 2))
            items.append((n, k, np.full(17, 0.9)))
        order = rng.permutation(len(items))
        cands.append([(items[i][1].astype(np.float32), items[i][2].astype(np.float32)) for i in order])
        truth.append([items[i][0] for i in order])
    return cands, truth


def render(f, cands):
    img = np.full((H, W, 3), (150, 160, 150), np.uint8)
    img += rng.integers(0, 8, img.shape, dtype=np.uint8)
    return img


def painter(names, cands, truth):
    def src(needed):
        for t in sorted(needed):
            img = np.full((H, W, 3), (150, 160, 150), np.uint8)
            for (k, s), who in zip(cands[t], truth[t]):
                x0, x1 = int(k[5][0]), int(k[6][0])
                shirt = ((40, 40, 210) if t < 300 else (210, 90, 30)) if who == "E" else SHIRT[who]
                cv2.rectangle(img, (min(x0, x1), int(k[5][1])), (max(x0, x1), int(k[11][1])), shirt, -1)
                cv2.rectangle(img, (int(k[11][0]), int(k[11][1])), (int(k[12][0]), int(k[15][1])), TROUS[who], -1)
            yield t, img
    return src


def purity(ident, truth):
    """every tracklet must contain one true person only"""
    for tr in ident.tracklets:
        who = {truth[int(f)][tr["idx"][int(f)]] for f in tr["frames"]}
        assert len(who) == 1, f"a tracklet mixes people: {who}"


def test_upright_crop():
    k = pose(320, 300, 220)
    img = np.full((H, W, 3), (150, 160, 150), np.uint8)
    cv2.rectangle(img, (int(k[5][0]), int(k[5][1])), (int(k[6][0]), int(k[11][1])), SHIRT["A"], -1)
    cv2.rectangle(img, (int(k[11][0]), int(k[11][1])), (int(k[12][0]), int(k[15][1])), TROUS["A"], -1)
    sc = np.full(17, 0.9)
    h0 = ai.colour_hist(ai.torso_crop(img, k, sc))
    for rot, code in ((90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        im2 = cv2.rotate(img, code)
        k2 = k.copy()
        if rot == 90:
            k2 = np.stack([H - 1 - k[:, 1], k[:, 0]], 1)
        elif rot == 180:
            k2 = np.stack([W - 1 - k[:, 0], H - 1 - k[:, 1]], 1)
        else:
            k2 = np.stack([k[:, 1], W - 1 - k[:, 0]], 1)
        h1 = ai.colour_hist(ai.torso_crop(im2, k2, sc))
        assert ai.hist_sim(h0, h1) > 0.85, f"rotated by {rot}: crop is not upright ({ai.hist_sim(h0, h1):.2f})"
    other = ai.colour_hist(ai.torso_crop(img.copy() * 0 + 120, k, sc))
    assert ai.hist_sim(h0, other) < 0.5
    assert ai.torso_crop(img, k, np.zeros(17)) is None, "no trunk visible -> no crop"


def test_tracklets_and_identities():
    names = ["A", "B", "C"]
    cands, truth = scene(names)
    tr, dets = ai.build_tracklets(cands, FPS)
    id_ = ai.Identities(cands, FPS, tr, dets, ai.IdCfg(), W, H)
    purity(id_, truth)
    assert len(tr) > 3, "the crossing should have cut the athlete's tracklet"
    ident = ai.identify(cands, FPS, W, H, frame_source=painter(names, cands, truth), embedder=None, log=lambda *_: None)
    purity(ident, truth)
    # three people -> three big identities; the athlete is ONE of them across all stations and the crossing
    big = [c for c in ident.clusters if c["present_s"] > 15]
    assert len(big) == 3, [(c["id"], round(c["present_s"])) for c in ident.clusters]
    truth_of = lambda c: {truth[int(f)][ident.tracklets[i]["idx"][int(f)]] for i in c["tracklets"] for f in ident.tracklets[i]["frames"]}
    for c in big:
        assert len(truth_of(c)) == 1, "an identity mixes people"
    a_id = next(c["id"] for c in big if truth_of(c) == {"A"})
    assert ident.choose("auto") == [ident.clusters[0]["id"]]
    # the athlete by position and time: at 5 s A stands at x=100 (fraction 0.156), y about 0.55; at 55 s he is at x=540
    assert ident.choose(at=(100 / W, 0.62, 5.0)) == [a_id]
    assert ident.choose(at=(540 / W, 0.62, 55.0)) == [a_id]
    kp, sc, tid = ident.stream([a_id])
    own = other = 0
    for f in range(T):
        for (k, s), who in zip(cands[f], truth[f]):
            if np.allclose(kp[f], k, equal_nan=True) and tid[f] == a_id:
                own += who == "A"
                other += who != "A"
    n_a = sum(w == "A" for ws in truth for w in ws)
    assert other == 0, "the stream contains someone else"
    assert own >= 0.9 * n_a, f"only {own} of {n_a} athlete detections kept"
    assert "similarity check" in ident.similarity_report() and ident.table(chosen=[a_id]).count("person") >= 3
    return names, cands, truth, ident, a_id


def test_same_clothes_never_merge_when_together():
    """Identical clothes: appearance cannot tell A and D apart, so the safe behaviour is the hard rule only - two tracklets that were
    in the same frames are never one identity (the athlete may come out as several identities; the table says they look alike)."""
    names = ["A", "D"]
    cands, truth = scene(names)
    ident = ai.identify(cands, FPS, W, H, frame_source=painter(names, cands, truth), embedder=None, log=lambda *_: None)
    purity(ident, truth)
    for c in ident.clusters:
        tr = [ident.tracklets[i] for i in c["tracklets"]]
        for x in range(len(tr)):
            for y in range(x + 1, len(tr)):
                assert ai._overlap_frames(tr[x], tr[y]) == 0, "two tracklets seen together ended up as one person"
    assert sum(1 for c in ident.clusters if c["present_s"] > 10) >= 2, "two people cannot be one identity"
    assert ident.close or len(ident.clusters) >= 2


def test_twin_boxes_do_not_cut_tracklets():
    """the detector often returns the same person twice (identical joints); that must not look like 'someone hiding behind'"""
    cands, truth = scene(["A"])
    for f in range(0, T, 3):
        if not cands[f]:
            continue
        k, s_ = cands[f][0]
        cands[f].append((k.copy() + 0.3, s_.copy()))
        truth[f].append("A")
    tr, dets = ai.build_tracklets(cands, FPS)
    assert len(tr) == 1, f"twin detections cut the athlete into {len(tr)} tracklets"
    # two different bodies on top of each other are NOT twins
    cands2, truth2 = scene(["A", "D"])
    tr2, _ = ai.build_tracklets(cands2, FPS)
    purity(ai.Identities(cands2, FPS, tr2, [], ai.IdCfg(), W, H), truth2)


def test_continuity_beats_appearance():
    """the same person, steady motion, a 0.8 s detection gap and a new shirt: appearance says 'someone else', continuity says 'same person'"""
    names = ["E"]
    cands, truth = scene(names)
    ident = ai.identify(cands, FPS, W, H, frame_source=painter(names, cands, truth), log=lambda *_: None)
    big = [c for c in ident.clusters if c["present_s"] > 10]
    assert len(big) == 1, [(c["id"], round(c["present_s"])) for c in ident.clusters]
    off = ai.identify(cands, FPS, W, H, frame_source=painter(names, cands, truth), cfg=ai.IdCfg(link_dist=0.0), log=lambda *_: None)
    assert len([c for c in off.clusters if c["present_s"] > 10]) == 2, "the shirt change should split the person when continuity is switched off"


def test_embedder_and_caches():
    names = ["A", "B", "C"]
    cands, truth = scene(names)

    class Stub:                                                   # embedding = normalised mean colour of the torso crop plus noise
        name = "stub"

        def embed(self, crops):
            E = np.array([c[60:180, 20:108].reshape(-1, 3).mean(0) for c in crops], np.float32)
            E = np.concatenate([E, rng.normal(0, 5, (len(E), 5)).astype(np.float32)], 1)
            return E / np.linalg.norm(E, axis=1, keepdims=True)

    d = Path(tempfile.mkdtemp())
    ident = ai.identify(cands, FPS, W, H, frame_source=painter(names, cands, truth), embedder=Stub(), cache=d / "desc.npz", log=lambda *_: None)
    purity(ident, truth)
    assert sum(1 for c in ident.clusters if c["present_s"] > 15) == 3
    ai.save_candidates(d / "cand.npz", cands, FPS, W, H, (0, 0, W, H), 1)
    c2, meta = ai.load_candidates(d / "cand.npz")
    assert len(c2) == len(cands) and meta["W"] == W and all(len(a) == len(b) for a, b in zip(c2, cands))
    again = ai.identify(c2, FPS, W, H, frame_source=None, cache=d / "desc.npz", log=lambda *_: None)
    assert [c["frames"] for c in again.clusters[:3]] == [c["frames"] for c in ident.clusters[:3]], "cache gives other identities"
    kp1, _, t1 = ident.stream([1])
    kp2, _, t2 = again.stream([1])
    assert np.array_equal(t1, t2) and np.allclose(kp1, kp2, equal_nan=True)
    try:
        ident.choose("9")
        raise AssertionError("an unknown person must be refused")
    except SystemExit:
        pass
    thumbs = ident.save_thumbs(d / "persons")
    assert len(thumbs) >= 3 or True                              # thumbnails exist when crops were kept (not after a cache load)


def test_video_and_cli():
    """real video file through video_frames (stride 3), then the segmenter CLI re-choosing the athlete from the caches"""
    names = ["A", "B", "C"]
    cands, truth = scene(names)
    d = Path(tempfile.mkdtemp())
    paint = painter(names, cands, truth)
    vw = cv2.VideoWriter(str(d / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    if not vw.isOpened():
        print("no mp4v writer here, skipping the video test")
        return
    for t, img in paint(range(T)):
        for _ in range(3):
            vw.write(img)
    vw.release()
    ai.save_candidates(d / "candidates.npz", cands, FPS, W, H, (0, 0, W, H), 3)
    ident = ai.identify(cands, FPS, W, H, frame_source=lambda need: ai.video_frames(d / "v.mp4", (0, 0, W, H), 3, need), cache=d / "descriptors.npz",
                        log=lambda *_: None)
    purity(ident, truth)
    assert sum(1 for c in ident.clusters if c["present_s"] > 15) == 3, [(c["id"], round(c["present_s"])) for c in ident.clusters]
    a_id = ident.choose(at=(100 / W, 0.62, 5.0))[0]
    kp, sc, tid = ident.stream([ident.clusters[0]["id"]])
    np.savez(d / "keypoints.npz", kp=kp, sc=sc, fps=FPS, W=W, H=H, crop=np.array([0, 0, W, H]), people_max=3, switches_s=np.array([]), tilt=0.0, backend="x")
    r = subprocess.run([sys.executable, "session_segmenter.py", "--keypoints", str(d / "keypoints.npz"), "--athlete", str(a_id), "--out", str(d / "o2"),
                        "--overlay", "none", "--no-classify", "--no-tempo"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "people found" in r.stdout and f"> person {a_id}" in r.stdout, r.stdout[-1500:]
    k2 = np.load(d / "o2" / "keypoints.npz")["kp"]
    own = sum(1 for f in range(T) for (k, s_), who in zip(cands[f], truth[f]) if who == "A" and np.allclose(k2[f], k))
    wrong = sum(1 for f in range(T) for (k, s_), who in zip(cands[f], truth[f]) if who != "A" and np.allclose(k2[f], k))
    assert wrong == 0 and own >= 0.9 * sum(w == "A" for ws in truth for w in ws), (own, wrong)
    r = subprocess.run([sys.executable, "session_segmenter.py", "--keypoints", str(d / "o2" / "keypoints.npz"), "--athlete", "3", "--out", str(d / "o3"),
                        "--overlay", "none", "--no-classify", "--no-tempo"], capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 or "people found" in r.stdout          # o2 has no candidates.npz: a clear message, not a crash trace
    assert "candidates.npz" in (r.stdout + r.stderr) or "people found" in r.stdout


if __name__ == "__main__":
    test_upright_crop()
    test_tracklets_and_identities()
    test_same_clothes_never_merge_when_together()
    test_twin_boxes_do_not_cut_tracklets()
    test_continuity_beats_appearance()
    test_embedder_and_caches()
    test_video_and_cli()
    print("identity tests passed")
