"""Muscle-up synthetic joint data. Run inside Blender (5.x).
Z up, metres, athlete faces -Y, athlete's left = +X, bar along X at (y=0, z=2.4).
Interior angles: elbow/hip/knee 180 = straight; shoulder 0 = arm along torso."""
import bpy, bmesh, os, json, math
import numpy as np
from mathutils import Vector, Matrix, Quaternion

OUT = os.path.expanduser("~/Documents/muscleup")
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
PARAMS = ["elbow","arm_dir","trunk_lean","hip","knee","wrist_roll","elbow_swivel"]

# (time s, elbow, arm_dir, trunk_lean, hip, knee, wrist_roll, elbow_swivel)
STRICT = [
 (0.00,175,180,  0,175,165,165,20), (0.30,175,180,  0,175,165,165,20),
 (0.80,105,202,-11,165,160,165,35), (1.25, 50,239, -9,150,155,165,40),
 (1.55, 35,345, 30,150,150, 65,30), (1.85, 45,365, 31,150,155, 15,15),
 (2.55,175,382, 30,168,170, 10,10), (2.80,175,382, 30,168,170, 10,10),
 (3.35, 45,365, 31,150,155, 15,15), (3.65, 35,345, 30,150,150, 65,30),
 (3.95, 50,239, -9,150,155,165,40), (4.80,175,180,  0,175,165,165,20)]
KIP = [
 (0.00,175,180,  0,175,165,165,20), (0.40,172,172,  8,170,160,165,20),
 (0.85,170,200,-20,105,160,165,20), (1.15,135,215,-22,175,170,165,30),
 (1.55, 50,242,-11,162,160,165,40),
 (1.85, 35,345, 30,120,150, 65,30), (2.15, 45,365, 31,125,155, 15,15),
 (2.85,175,382, 30,168,170, 10,10), (3.10,175,382, 30,168,170, 10,10),
 (3.65, 45,365, 31,125,155, 15,15), (3.95, 35,345, 30,120,150, 65,30),
 (4.25, 50,239, -9,150,155,165,40), (5.10,175,180,  0,175,165,165,20)]

# ---------- scene (new scene; existing scenes are left untouched) ----------
old = bpy.data.scenes.get("muscleup")
if old:
    for o in list(old.collection.all_objects): bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.scenes.remove(old)
for coll, prefix in ((bpy.data.armatures, "athlete"), (bpy.data.meshes, "floor"), (bpy.data.meshes, "pullup_bar")):
    for x in list(coll):
        if x.name.startswith(prefix) and x.users == 0: coll.remove(x)
for a in list(bpy.data.actions):
    if a.name.startswith("muscleup_"): bpy.data.actions.remove(a)
sc = bpy.data.scenes.new("muscleup")
bpy.context.window.scene = sc
sc.unit_settings.system = "METRIC"; sc.unit_settings.scale_length = 1.0
sc.render.fps = FPS

def mesh_obj(name, build):
    me = bpy.data.meshes.new(name); bm = bmesh.new(); build(bm); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob
mesh_obj("floor", lambda bm: bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3.0))
bar = mesh_obj("pullup_bar", lambda bm: bmesh.ops.create_cone(bm, cap_ends=True, segments=32,
        radius1=BAR_R, radius2=BAR_R, depth=1.8, matrix=Matrix.Rotation(math.pi/2, 4, "Y")))
bar.location = (0, 0, BAR_Z)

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
    ctl.animation_data.action.name = "muscleup_%s_controls" % variant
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
def D(deg):  # sagittal unit vector, angle from up, positive = forward
    a = math.radians(deg); return W(0, math.sin(a), math.cos(a))

def pose(p):
    E, phi, lean, hip, knee, roll, swiv = p
    j = {}
    d = math.sqrt(UA*UA + FA*FA - 2*UA*FA*math.cos(math.radians(E)))
    u = D(phi)
    out = -W(0, math.cos(math.radians(phi)), -math.sin(math.radians(phi)))
    r = math.radians(roll); s = math.radians(swiv)
    for sgn, side in ((1, "left"), (-1, "right")):
        wr = W(sgn*HALF_S, -GRIP_R*math.sin(r), BAR_Z + GRIP_R*math.cos(r))
        sh = wr + u*d
        pole = out*math.cos(s) + Vector((sgn, 0, 0))*math.sin(s)
        a = (UA*UA + d*d - FA*FA)/(2*UA*d)
        el = sh + (-u*a + pole*math.sqrt(max(0.0, 1-a*a)))*UA
        j[side+"_wrist"], j[side+"_shoulder"], j[side+"_elbow"] = wr, sh, el
    neck = (j["left_shoulder"] + j["right_shoulder"])/2
    pel = neck - D(lean)*TR
    td = 180 + lean - (180 - hip)
    for sgn, side in ((1, "left"), (-1, "right")):
        hp = pel + Vector((sgn*HALF_H, 0, 0)); kn = hp + D(td)*TH; an = kn + D(td + 180 - knee)*SH
        j[side+"_hip"], j[side+"_knee"], j[side+"_ankle"] = hp, kn, an
    Rt = Matrix.Rotation(math.radians(lean), 3, "X")
    for n in NAMES[:5]:
        x, f, up = FACE[n]; j[n] = neck + Rt @ W(x, f, up)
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
    for n in NAMES[:5]: child(n, Rt @ B[n].to_3x3())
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

MOVING = ["torso"] + [s+n for s in ("left_","right_") for n in ("elbow","wrist","knee","ankle")]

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
    meta = dict(variant=variant, fps=FPS, frame_count=len(P), shape=list(P.shape), joint_names=NAMES,
        bone_lengths=lengths, bone_length_max_variation_m=dev,
        units="metres", up_axis="Z", coordinates="world",
        athlete_faces="-Y", athlete_left="+X", bar="axis along X through y=0, z=2.4; diameter 0.03",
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
    up = (neck-pel)/TR; head = neck + up*0.19
    clear = {}
    def bar_clear(label, a, b, rad):
        q = seg_pts(a, b); d = np.hypot(q[..., 1], q[..., 2]-BAR_Z).min(1) - rad - BAR_R
        f = int(d.argmin())
        if label not in clear or d[f] < clear[label][0]: clear[label] = (round(float(d[f]), 3), f)
    bar_clear("torso", pel, neck, 0.115); bar_clear("head", head, head, 0.09)
    for s in ("left_","right_"):
        bar_clear("thigh", J(s+"hip"), J(s+"knee"), 0.075); bar_clear("shank", J(s+"knee"), J(s+"ankle"), 0.05)
        bar_clear("upper_arm", J(s+"shoulder"), J(s+"elbow"), 0.045); bar_clear("forearm", J(s+"elbow"), J(s+"wrist"), 0.028)
    body = {}
    for s in ("left_","right_"):
        fore = seg_pts(J(s+"elbow"), J(s+"wrist"))
        for label, a, b, rad in (("forearm_torso", pel, neck, 0.115), ("forearm_head", head, head, 0.09),
                                 ("forearm_thigh", J(s+"hip"), J(s+"knee"), 0.075)):
            q = seg_pts(a, b)
            d = float(np.linalg.norm(fore[:, :, None]-q[:, None, :], axis=-1).min()) - rad - 0.028
            body[label] = round(min(body.get(label, 9), d), 3)
    A = angles(P)
    rng = {k: [round(float(min(A["left_"+k].min(), A["right_"+k].min())), 1), round(float(max(A["left_"+k].max(), A["right_"+k].max())), 1)] for k in TRIPLES}
    fwd = np.stack([np.zeros(len(P)), -up[:, 2], up[:, 1]], 1)
    u = J("left_elbow")-J("left_shoulder")
    flex = (np.degrees(np.arctan2((u*fwd).sum(1), -(u*up).sum(1))) + 90) % 360 - 90   # negative = behind torso
    mid = lambda a, b, t: J(a) + (J(b)-J(a))*t
    com = 0.069*head + 0.435*(pel + (neck-pel)*0.45)
    for s in ("left_","right_"):
        com = com + 0.027*mid(s+"shoulder", s+"elbow", .58) + 0.016*mid(s+"elbow", s+"wrist", .46) + 0.006*J(s+"wrist") \
                  + 0.142*mid(s+"hip", s+"knee", .41) + 0.043*mid(s+"knee", s+"ankle", .45) + 0.014*J(s+"ankle")
    com /= 0.069+0.435+2*(0.027+0.016+0.006+0.142+0.043+0.014)
    acc = np.diff(com[:, 2], 2)*FPS*FPS
    speed = np.linalg.norm(np.diff(P, axis=0), axis=2)*FPS
    return dict(bar_clearance_m_frame=clear, body_clearance_m=body, angle_range=rng,
        shoulder_signed_range=[round(float(flex.min()),1), round(float(flex.max()),1)],
        com_vert_acc_range=[round(float(acc.min()),1), round(float(acc.max()),1)],
        max_joint_speed=round(float(speed.max()),2), max_frame_step=round(float(speed.max())/FPS,3),
        min_ankle_z=round(float(P[:, [15,16], 2].min()),3), max_hip_z=round(float(P[:, [11,12], 2].max()),3),
        wrist_move_before_transition_m=None)

report, side_view = {}, {}
for variant, keys in (("strict", STRICT), ("kip", KIP)):
    params = sample_controls(variant, keys)
    N = len(params)
    idx = [0]*PAUSE + list(range(N-1))*REPS + [N-1] + [N-1]*PAUSE
    act1, P1, err1 = bake("muscleup_"+variant, params)
    act3, P3, err3 = bake("muscleup_%s_%dreps" % (variant, REPS), [params[i] for i in idx])
    export(variant, variant, P1, dict(reps=1, action=act1.name))
    export("%s_%dreps" % (variant, REPS), variant, P3, dict(reps=REPS, action=act3.name,
        pause_frames_each_end=PAUSE, rep_start_frames=[PAUSE + r*(N-1) for r in range(REPS)],
        rep_end_frames=[PAUSE + (r+1)*(N-1) for r in range(REPS)],
        layout="frames 0-59 static hang, then reps (adjacent reps share their boundary frame), then 60 static frames"))
    c = checks(P1)
    top_pull = int(round((1.25 if variant == "strict" else 1.55)*FPS))
    c["wrist_move_before_transition_m"] = round(float(np.linalg.norm(P1[:top_pull, 9:11]-P1[0, 9:11], axis=-1).max()), 4)
    c.update(frames=N, frames_3reps=len(P3), bake_error_m=max(err1, err3),
             max_step_3reps=round(float(np.linalg.norm(np.diff(P3, axis=0), axis=2).max()),3),
             reps_identical_m=float(max(np.abs(P3[PAUSE+r*(N-1):PAUSE+r*(N-1)+N] - P1).max() for r in range(REPS))))
    report[variant] = c
    side_view[variant] = {str(int(round(k[0]*FPS))): np.round(P1[int(round(k[0]*FPS))][:, 1:], 3).tolist() for k in keys}

arm.animation_data.action = bpy.data.actions["muscleup_strict"]
arm.animation_data.action_slot = arm.animation_data.action.slots[0]
sc.frame_start, sc.frame_end = 0, report["strict"]["frames"]-1
sc.frame_set(0)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "muscleup.blend"))
result = dict(report=report, side_view=side_view, files=sorted(os.listdir(OUT)))
