"""Handstand push-up synthetic joint data. Run inside Blender (5.x).
Z up, metres, athlete faces -Y, athlete's left = +X, bar along X at (y=0, z=2.4).
Interior angles: elbow/hip/knee 180 = straight; shoulder 0 = arm along torso."""
import bpy, bmesh, os, json, math
import numpy as np
from mathutils import Vector, Matrix, Quaternion

OUT = os.path.expanduser("~/Documents/handstand_pushup")
os.makedirs(OUT, exist_ok=True)
FPS, REPS, PAUSE = 30, 3, 60
UA, FA, TR, TH, SH = 0.285, 0.270, 0.505, 0.425, 0.430
HALF_S, HALF_H = 0.190, 0.100
ANKLE_Z = 0.07
BAR_Z, BAR_R, GRIP_R = 2.4, 0.015, 0.06
FACE = {"nose": (0.0, 0.10, 0.17), "left_eye": (0.032, 0.085, 0.205), "right_eye": (-0.032, 0.085, 0.205),
        "left_ear": (0.075, 0.0, 0.185), "right_ear": (-0.075, 0.0, 0.185)}   # (x, forward, up) from mid-shoulder
NAMES = ["nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder",
         "left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip",
         "left_knee","right_knee","left_ankle","right_ankle"]
PARAMS = ["elbow","arm_lean","elbow_flare"]
WRIST_H = 0.05            # wrist joint height above the floor
COM_TARGET_Y = 0.03       # centre of mass 3 cm in front of the wrists (belly side = +Y)
HW = 0.22                 # hand half-width, set per variant below
HEAD_RT = Matrix.Identity(3)

# (time s, elbow interior angle, arm lean from vertical (shoulder in front of wrist), elbow flare)
STRICT = [
 (0.00,175, 3,35), (0.40,175, 3,35),
 (1.80, 65,34,45), (2.10, 65,34,45),
 (3.60,175, 3,35), (4.00,175, 3,35)]
WIDE = [
 (0.00,175, 3,55), (0.40,175, 3,55),
 (1.70, 68,33,60), (2.00, 68,33,60),
 (3.40,175, 3,55), (3.80,175, 3,55)]

# ---------- scene (new scene; existing scenes are left untouched) ----------
old = bpy.data.scenes.get("handstand_pushup")
if old:
    for o in list(old.collection.all_objects): bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.scenes.remove(old)
for coll, prefix in ((bpy.data.armatures, "athlete"), (bpy.data.meshes, "floor"), (bpy.data.meshes, "pullup_bar")):
    for x in list(coll):
        if x.name.startswith(prefix) and x.users == 0: coll.remove(x)
for a in list(bpy.data.actions):
    if a.name.startswith("handstand_pushup_"): bpy.data.actions.remove(a)
sc = bpy.data.scenes.new("handstand_pushup")
bpy.context.window.scene = sc
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 1.0
sc.render.fps = FPS

def mesh_obj(name, build):
    me = bpy.data.meshes.new(name); bm = bmesh.new(); build(bm); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob
mesh_obj("floor", lambda bm: bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3.0))

# ---------- armature ----------
def W(x, f, z): return Vector((x, -f, z))
pelvis0 = W(0, 0, ANKLE_Z+SH+TH); neck0 = pelvis0 + Vector((0, 0, TR))
rest = {"torso": (pelvis0, neck0, None)}
for n in NAMES[:5]:
    x, f, u = FACE[n]; rest[n] = (neck0, neck0 + W(x, f, u), "torso")
for s, side in ((1, "left"), (-1, "right")):
    sh = neck0 + Vector((s*HALF_S, 0, 0)); el = sh - Vector((0, 0, UA)); wr = el - Vector((0, 0, FA))
    hp = pelvis0 + Vector((s*HALF_H, 0, 0)); kn = hp - Vector((0, 0, TH)); an = kn - Vector((0, 0, SH))
    rest[side+"_shoulder"] = (neck0, sh, "torso"); rest[side+"_elbow"] = (sh, el, side+"_shoulder")
    rest[side+"_wrist"] = (el, wr, side+"_elbow"); rest[side+"_hip"] = (pelvis0, hp, "torso")
    rest[side+"_knee"] = (hp, kn, side+"_hip"); rest[side+"_ankle"] = (kn, an, side+"_knee")

arm = bpy.data.objects.new("athlete", bpy.data.armatures.new("athlete"))
sc.collection.objects.link(arm); arm.show_in_front = True
bpy.context.view_layer.objects.active = arm; arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
for n in ["torso"] + NAMES:
    b = arm.data.edit_bones.new(n); b.head, b.tail = rest[n][0], rest[n][1]
for n in NAMES:
    arm.data.edit_bones[n].parent = arm.data.edit_bones[rest[n][2]]
bpy.ops.object.mode_set(mode="OBJECT")
B = {n: arm.data.bones[n].matrix_local.copy() for n in ["torso"] + NAMES}
for pb in arm.pose.bones: pb.rotation_mode = "QUATERNION"

# ---------- Bezier control curves ----------
def fcurves_of(ob):
    ad = ob.animation_data
    for layer in ad.action.layers:
        for strip in layer.strips:
            return strip.channelbag(ad.action_slot).fcurves

def sample_controls(variant, keys):
    ctl = bpy.data.objects.new("controls_"+variant, None); sc.collection.objects.link(ctl)
    for i, p in enumerate(PARAMS):
        for k in keys:
            ctl[p] = float(k[i+1]); ctl.keyframe_insert('["%s"]' % p, frame=k[0]*FPS)
    ctl.animation_data.action.name = "handstand_pushup_%s_controls" % variant
    ctl.animation_data.action.use_fake_user = True
    curves = {}
    for fc in fcurves_of(ctl):
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"; kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
        fc.update(); curves[fc.data_path[2:-2]] = fc
    n = int(round(keys[-1][0]*FPS)) + 1
    A = np.array([[curves[p].evaluate(f) for p in PARAMS] for f in range(n)])
    # Light periodic Gaussian smoothing (sigma 1.5 frames) keeps downward acceleration of the centre of
    # mass below g. wrist_roll is left unsmoothed so the wrists stay exactly fixed until the transition.
    sig = 1.5; r = int(3*sig)+1
    k = np.exp(-0.5*(np.arange(-r, r+1)/sig)**2); k /= k.sum()
    loop = np.pad(A[:-1], ((r, r), (0, 0)), mode="wrap")     # last frame == first frame
    for i, p in enumerate(PARAMS):
        if p == "wrist_roll": continue
        s_ = np.convolve(loop[:, i], k, "valid"); A[:, i] = np.append(s_, s_[0])
    return A.tolist()

# ---------- kinematics ----------
def D(deg):  # sagittal unit vector, angle from up, positive = forward (-Y)
    a = math.radians(deg); return W(0, math.sin(a), math.cos(a))

HIP_A, KNEE_A = 178, 178
def pose(p):
    """Handstand: wrists fixed on the floor; elbow angle + arm lean place the shoulders; the body is a straight
    line whose tilt is solved so the centre of mass stays over the hands. Belly/face side = +Y."""
    global HEAD_RT
    E, gam, flare = p
    dd = math.sqrt(UA*UA + FA*FA - 2*UA*FA*math.cos(math.radians(E)))
    dx = HW - HALF_S
    ds = math.sqrt(max(dd*dd - dx*dx, 1e-9)); g = math.radians(gam); fl = math.radians(flare)
    S = Vector((0.0, ds*math.sin(g), WRIST_H + ds*math.cos(g)))         # mid-shoulder (sagittal plane)
    def elbow(sgn, sh, wr):
        v = wr - sh; vh = v.normalized()
        a_ = (UA*UA + dd*dd - FA*FA)/(2*UA*dd)
        pole = Vector((0, v.z, -v.y)).normalized()*math.cos(fl) + Vector((sgn, 0, 0))*math.sin(fl)
        pole = (pole - vh*pole.dot(vh)).normalized()
        return sh + (vh*a_ + pole*math.sqrt(max(0.0, 1 - a_*a_)))*UA
    def legs(pel, tau):
        td = tau + HIP_A; kn = pel + D(td)*TH; an = kn + D(td + 180 - KNEE_A)*SH
        return kn, an
    sh1 = S + Vector((HALF_S, 0, 0)); wr1 = Vector((HW, 0, WRIST_H)); el1 = elbow(1, sh1, wr1)
    def com_y(psi):
        tau = 180 + psi; pel = S - D(tau)*TR; head = S + D(tau)*0.19; kn, an = legs(pel, tau)
        mid = lambda a_, b_, t: a_ + (b_-a_)*t
        parts = [(0.069, head), (0.435, mid(pel, S, 0.45))]
        for m, pt in ((0.027, mid(sh1, el1, .58)), (0.016, mid(el1, wr1, .46)), (0.006, wr1),
                      (0.142, mid(pel, kn, .41)), (0.043, mid(kn, an, .45)), (0.014, an)): parts += [(m, pt), (m, pt)]
        return sum(m*pt.y for m, pt in parts)/sum(m for m, _ in parts)
    lo, hi = -30.0, 45.0                                  # com_y decreases as the body tilts (shoulders forward)
    for _ in range(50):
        m = (lo+hi)/2
        if com_y(m) > COM_TARGET_Y: lo = m
        else: hi = m
    psi = (lo+hi)/2; tau = 180 + psi
    pel = S - D(tau)*TR; kn, an = legs(pel, tau)
    j = {}
    for sgn, side in ((1, "left"), (-1, "right")):
        sh = S + Vector((sgn*HALF_S, 0, 0)); wr = Vector((sgn*HW, 0, WRIST_H)); hx = Vector((sgn*HALF_H, 0, 0))
        j[side+"_shoulder"], j[side+"_elbow"], j[side+"_wrist"] = sh, elbow(sgn, sh, wr), wr
        j[side+"_hip"], j[side+"_knee"], j[side+"_ankle"] = pel + hx, kn + hx, an + hx
    Rt = Matrix.Rotation(math.radians(tau), 3, "X")
    HEAD_RT = Rt
    for n in NAMES[:5]:
        x, ff, up = FACE[n]; j[n] = S + HEAD_RT @ W(x, ff, up)
    return j, pel, Rt

def frame_of(y, n):
    y = y.normalized(); x = (n - y*n.dot(y)).normalized(); z = x.cross(y)
    return Matrix((x, y, z)).transposed()

def bone_matrices(p):
    j, pel, Rt = pose(p)
    M = {"torso": Matrix.Translation(pel) @ (Rt @ B["torso"].to_3x3()).to_4x4()}
    def child(n, R3):
        par = rest[n][2]
        head = M[par] @ B[par].inverted() @ B[n].translation
        M[n] = Matrix.Translation(head) @ R3.to_4x4()
    for n in NAMES[:5]: child(n, HEAD_RT @ B[n].to_3x3())
    for side in ("left", "right"):
        for n in (side+"_shoulder", side+"_hip"): child(n, Rt @ B[n].to_3x3())
        sh, el, wr = j[side+"_shoulder"], j[side+"_elbow"], j[side+"_wrist"]
        hp, kn, an = j[side+"_hip"], j[side+"_knee"], j[side+"_ankle"]
        arm_n = (el-sh).cross(wr-el)
        for n, vec, nrm, nrest in ((side+"_elbow", el-sh, arm_n, Vector((-1,0,0))),
                                   (side+"_wrist", wr-el, arm_n, Vector((-1,0,0))),
                                   (side+"_knee", kn-hp, Vector((1,0,0)), Vector((1,0,0))),
                                   (side+"_ankle", an-kn, Vector((1,0,0)), Vector((1,0,0)))):
            Q = frame_of(vec, nrm) @ frame_of(rest[n][1]-rest[n][0], nrest).transposed()
            child(n, Q @ B[n].to_3x3())
    return M, j

MOVING = ["torso"] + NAMES[:5] + [s+n for s in ("left_","right_") for n in ("elbow","wrist","knee","ankle")]

def bake(name, params):
    act = bpy.data.actions.new(name); act.use_fake_user = True
    arm.animation_data_create(); arm.animation_data.action = act
    prev, targets = {}, []
    for f, p in enumerate(params):
        M, j = bone_matrices(p); targets.append([list(j[n]) for n in NAMES])
        for n in MOVING:
            par = rest[n][2]
            base = B[n] if par is None else M[par] @ B[par].inverted() @ B[n]
            loc, q, _ = (base.inverted() @ M[n]).decompose()
            if n in prev: q.make_compatible(prev[n])
            prev[n] = q.copy(); pb = arm.pose.bones[n]
            pb.rotation_quaternion = q; pb.keyframe_insert("rotation_quaternion", frame=f)
            if n == "torso":
                pb.location = loc; pb.keyframe_insert("location", frame=f)
    P = np.zeros((len(params), 17, 3))
    for f in range(len(params)):
        sc.frame_set(f); bpy.context.view_layer.update()
        mw = arm.matrix_world
        P[f] = [list(mw @ arm.pose.bones[n].tail) for n in NAMES]
    global LAST_ERR
    LAST_ERR = np.abs(P - np.array(targets)).max(axis=(0, 2))
    return act, P, float(np.abs(P - np.array(targets)).max())

# ---------- export ----------
I = {n: i for i, n in enumerate(NAMES)}
def ang(a, b, c):
    u, v = a-b, c-b
    cs = (u*v).sum(-1)/np.linalg.norm(u, axis=-1)/np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))
TRIPLES = {"elbow": ("shoulder","elbow","wrist"), "shoulder": ("elbow","shoulder","hip"),
           "hip": ("shoulder","hip","knee"), "knee": ("hip","knee","ankle")}
BONES = [(a, b) for a, b in [("left_shoulder","right_shoulder"), ("left_hip","right_hip"),
    ("nose","left_eye"), ("nose","right_eye"), ("left_eye","right_eye"), ("nose","left_ear"), ("nose","right_ear"),
    ("left_eye","left_ear"), ("right_eye","right_ear"), ("left_ear","right_ear")]]
for s in ("left_","right_"):
    BONES += [(s+a, s+b) for a, b in (("shoulder","elbow"),("elbow","wrist"),("shoulder","hip"),("hip","knee"),("knee","ankle"))]

def angles(P):
    return {s+"_"+k: ang(*(P[:, I[s+"_"+n]] for n in t)) for k, t in TRIPLES.items() for s in ("left","right")}

def export(tag, variant, P, extra):
    np.save(os.path.join(OUT, "joints_%s.npy" % tag), P)
    lengths, dev = {}, 0.0
    for a, b in BONES:
        L = np.linalg.norm(P[:, I[a]] - P[:, I[b]], axis=1)
        lengths[a+"-"+b] = round(float(L.mean()), 4); dev = max(dev, float(L.max()-L.min()))
    meta = dict(exercise="handstand push-up", variant=variant, fps=FPS, frame_count=len(P), shape=list(P.shape), joint_names=NAMES,
        bone_lengths=lengths, bone_length_max_variation_m=dev,
        units="metres", up_axis="Z", coordinates="world",
        athlete_faces="+Y (inverted: belly and face point toward +Y, so the head lowers toward +Y of the hands)", athlete_left="+X", contacts="hands fixed on the floor: wrist joints at x=+-hand_half_width_m, y=0, z=0.05; body inverted above them; floor is the plane z=0",
        angle_convention="interior angles in degrees; elbow/hip/knee 180 = straight; shoulder = elbow-shoulder-hip, 0 = arm along torso",
        **extra)
    with open(os.path.join(OUT, "joints_%s.json" % tag), "w") as fh: json.dump(meta, fh, indent=2)
    A = angles(P)
    cols = [s+"_"+k for k in TRIPLES for s in ("left","right")]
    with open(os.path.join(OUT, "angles_%s.csv" % tag), "w") as fh:
        fh.write("# Interior angles in degrees, computed from the 3D joints in joints_%s.npy\n" % tag)
        fh.write("# elbow=shoulder-elbow-wrist, hip=shoulder-hip-knee, knee=hip-knee-ankle: 180 = straight\n")
        fh.write("# shoulder=elbow-shoulder-hip: 0 = arm along torso, 180 = overhead (unsigned)\n")
        fh.write("# frame is 0-based; time_s = frame/30\n")
        fh.write("frame,time_s," + ",".join(c+"_deg" for c in cols) + "\n")
        for f in range(len(P)):
            fh.write("%d,%.4f," % (f, f/FPS) + ",".join("%.2f" % A[c][f] for c in cols) + "\n")
    return dev

# ---------- checks ----------
def seg_pts(a, b, n=41): return a[:, None, :] + (b-a)[:, None, :]*np.linspace(0, 1, n)[None, :, None]
def checks(P):
    J = lambda n: P[:, I[n]]
    neck = (J("left_shoulder")+J("right_shoulder"))/2; pel = (J("left_hip")+J("right_hip"))/2
    head = neck + (neck-pel)/TR*0.19
    floor = {"head": (round(float((head[:, 2]-0.09).min()), 3), int((head[:, 2]-0.09).argmin()))}
    arm_head = 9.0
    for s_ in ("left_", "right_"):
        for a_, b_, rad in (("elbow", "wrist", 0.028), ("shoulder", "elbow", 0.045)):
            q = seg_pts(J(s_+a_), J(s_+b_)); dz = (q[..., 2].min(1) - rad)
            key = "forearm" if a_ == "elbow" else "upper_arm"
            floor[key] = min(floor.get(key, (9, 0)), (round(float(dz.min()), 3), int(dz.argmin())))
            arm_head = min(arm_head, float(np.linalg.norm(q - head[:, None, :], axis=-1).min()) - rad - 0.09)
    A = angles(P)
    rng = {k: [round(float(min(A["left_"+k].min(), A["right_"+k].min())), 1), round(float(max(A["left_"+k].max(), A["right_"+k].max())), 1)] for k in TRIPLES}
    mid = lambda a, b, t: J(a) + (J(b)-J(a))*t
    com = 0.069*head + 0.435*(pel + (neck-pel)*0.45)
    for s_ in ("left_", "right_"):
        com = com + 0.027*mid(s_+"shoulder", s_+"elbow", .58) + 0.016*mid(s_+"elbow", s_+"wrist", .46) + 0.006*J(s_+"wrist") \
                  + 0.142*mid(s_+"hip", s_+"knee", .41) + 0.043*mid(s_+"knee", s_+"ankle", .45) + 0.014*J(s_+"ankle")
    com /= 0.069+0.435+2*(0.027+0.016+0.006+0.142+0.043+0.014)
    acc = np.diff(com[:, 2], 2)*FPS*FPS
    speed = np.linalg.norm(np.diff(P, axis=0), axis=2)*FPS
    tilt = np.degrees(np.arctan2((neck-pel)[:, 1], -(neck-pel)[:, 2]))
    return dict(floor_clearance_m_frame=floor, upper_or_fore_arm_to_head_clearance_m=round(arm_head, 3), angle_range=rng,
        body_tilt_deg=[round(float(tilt.min()), 1), round(float(tilt.max()), 1)],
        shoulder_height_m=[round(float(neck[:, 2].min()), 3), round(float(neck[:, 2].max()), 3)],
        min_elbow_height_m=round(float(J("left_elbow")[:, 2].min()), 3),
        com_y_rel_wrist_m=[round(float((com[:, 1]-J("left_wrist")[:, 1]).min()), 3), round(float((com[:, 1]-J("left_wrist")[:, 1]).max()), 3)],
        com_vert_acc_range=[round(float(acc.min()), 1), round(float(acc.max()), 1)],
        max_frame_step=round(float(speed.max())/FPS, 3), feet_min_height_m=round(float(P[:, [15, 16], 2].min()), 3),
        wrist_drift_m=round(float(np.linalg.norm(P[:, 9:11]-P[0, 9:11], axis=-1).max()), 5))

report = {}
for variant, keys, hw in (("strict", STRICT, 0.22), ("wide", WIDE, 0.32)):
    HW = hw
    params = sample_controls(variant, keys)
    N = len(params)
    idx = [0]*PAUSE + list(range(N-1))*REPS + [N-1] + [N-1]*PAUSE
    act1, P1, err1 = bake("handstand_pushup_"+variant, params)
    act3, P3, err3 = bake("handstand_pushup_%s_%dreps" % (variant, REPS), [params[i] for i in idx])
    extra = dict(hand_half_width_m=hw)
    export(variant, variant, P1, dict(reps=1, action=act1.name, **extra))
    export("%s_%dreps" % (variant, REPS), variant, P3, dict(reps=REPS, action=act3.name, pause_frames_each_end=PAUSE,
        rep_start_frames=[PAUSE + r*(N-1) for r in range(REPS)], rep_end_frames=[PAUSE + (r+1)*(N-1) for r in range(REPS)],
        layout="frames 0-59 static handstand, then reps (adjacent reps share their boundary frame), then 60 static frames", **extra))
    c = checks(P1)
    c['err_by_joint'] = {NAMES[i]: round(float(LAST_ERR[i]), 4) for i in range(17) if LAST_ERR[i] > 1e-4}
    c.update(frames=N, frames_3reps=len(P3), bake_error_m=max(err1, err3),
             max_step_3reps=round(float(np.linalg.norm(np.diff(P3, axis=0), axis=2).max()), 3),
             reps_identical_m=float(max(np.abs(P3[PAUSE+r*(N-1):PAUSE+r*(N-1)+N] - P1).max() for r in range(REPS))))
    report[variant] = c

arm.animation_data.action = bpy.data.actions["handstand_pushup_strict"]
arm.animation_data.action_slot = arm.animation_data.action.slots[0]
sc.frame_start, sc.frame_end = 0, report["strict"]["frames"]-1
sc.frame_set(0)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "handstand_pushup.blend"))
result = dict(report=report, files=sorted(os.listdir(OUT)))
