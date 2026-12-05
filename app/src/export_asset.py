"""4) 외부 모델링 연결: AniMer 출력 → 애니메이션 에셋 (animer env, GPU 불필요).

모델을 다시 실행하지 않고 저장된 <tag>.npz만 읽는다 (vault 실행 규칙).
- 시간축 스무딩: 관절 회전(쿼터니언)에 가우시안 필터, 무효 프레임은 가까운 프레임으로 채움
- 체형(betas)은 유효 프레임 중앙값 하나로 고정 (프레임마다 체형이 떨리는 것 방지)
- GLB: SMAL 메시 + 스켈레톤(스킨) + 관절 회전 애니메이션. Blender/Unity/three.js에서 바로 열림
- BVH: 스켈레톤 애니메이션만 (리타겟팅 도구용)
- 기본은 제자리(in-place) 애니메이션. 촬영 카메라가 동물을 따라가므로 카메라 기준 이동은 의미가 약하다.
- --locomotion: 발 접지로 이동 궤적을 복원하고 접지한 발을 IK로 고정 (locomotion.py). 파일 이름에 _loco

사용: python export_asset.py --out app/output/baseline/dog_run_01 --tag baseline [--sigma 1.5]
"""
import argparse
import json
import pickle
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

SMAL_PKL = str(Path.home() / "third_party/AniMer/data/smal/my_smpl_00781_4_all.pkl")


def load_smal(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    jr = d["J_regressor"]
    jr = jr.toarray() if hasattr(jr, "toarray") else np.asarray(jr)
    return {
        "v_template": np.asarray(d["v_template"], np.float64),
        "shapedirs": np.asarray(d["shapedirs"], np.float64),
        "J_regressor": jr.astype(np.float64),
        "weights": np.asarray(d["weights"], np.float64),
        "parents": np.asarray(d["kintree_table"][0]).astype(np.int64),
        "faces": np.asarray(d["f"]).astype(np.int64),
    }


def fill_invalid(x, valid):
    """무효 프레임을 가장 가까운 유효 프레임 값으로 채운다."""
    idx = np.where(valid)[0]
    near = idx[np.abs(np.arange(len(valid))[:, None] - idx[None]).argmin(1)]
    return x[near]


def smooth_rotmats(rotmats, sigma):
    """rotmats [T, J, 3, 3] → 스무딩된 쿼터니언 [T, J, 4] (x, y, z, w)."""
    T, J = rotmats.shape[:2]
    q = R.from_matrix(rotmats.reshape(-1, 3, 3)).as_quat().reshape(T, J, 4)
    for t in range(1, T):  # 부호 정렬 (q와 -q는 같은 회전)
        flip = (q[t] * q[t - 1]).sum(-1) < 0
        q[t, flip] *= -1
    if sigma > 0:
        q = gaussian_filter1d(q, sigma=sigma, axis=0, mode="nearest")
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q


def pad4(b):
    return b + b"\x00" * (-len(b) % 4)


class GLB:
    def __init__(self):
        self.bin = b""
        self.g = {"asset": {"version": "2.0", "generator": "Asset-Extraction export_asset.py"},
                  "buffers": [], "bufferViews": [], "accessors": []}

    def add(self, arr, comp, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        off = len(self.bin)
        self.bin += pad4(arr.tobytes())
        bv = {"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes}
        if target:
            bv["target"] = target
        self.g["bufferViews"].append(bv)
        count = arr.shape[0]
        acc = {"bufferView": len(self.g["bufferViews"]) - 1, "componentType": comp, "count": count, "type": typ}
        if minmax:
            flat = arr.reshape(count, -1)
            acc["min"] = flat.min(0).tolist()
            acc["max"] = flat.max(0).tolist()
        self.g["accessors"].append(acc)
        return len(self.g["accessors"]) - 1

    def save(self, path):
        self.g["buffers"] = [{"byteLength": len(self.bin)}]
        js = pad4(json.dumps(self.g).encode()).replace(b"\x00", b" ")
        if len(js) % 4:
            js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942) + self.bin)


FLOAT, UINT, USHORT = 5126, 5125, 5123


def write_glb(path, verts, faces, weights, J, parents, quats, root_t, fps, names):
    T, NJ = quats.shape[:2]
    # 정점별 상위 4개 관절 가중치
    top = np.argsort(-weights, axis=1)[:, :4]
    w4 = np.take_along_axis(weights, top, 1)
    w4 /= w4.sum(1, keepdims=True)

    glb = GLB()
    g = glb.g
    pos = glb.add(verts.astype(np.float32), FLOAT, "VEC3", 34962, minmax=True)
    # 정점 법선 (없으면 three.js 등에서 조명이 안 먹어 검게 보임)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-12)
    nrm = glb.add(vn.astype(np.float32), FLOAT, "VEC3", 34962)
    jts = glb.add(top.astype(np.uint16), USHORT, "VEC4", 34962)
    wts = glb.add(w4.astype(np.float32), FLOAT, "VEC4", 34962)
    idx = glb.add(faces.astype(np.uint32).reshape(-1), UINT, "SCALAR", 34963)
    g["meshes"] = [{"name": "SMAL", "primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "JOINTS_0": jts, "WEIGHTS_0": wts},
                                                    "indices": idx, "material": 0}]}]
    g["materials"] = [{"name": "animal", "pbrMetallicRoughness": {"baseColorFactor": [0.65, 0.74, 0.86, 1.0],
                                                                  "metallicFactor": 0.0, "roughnessFactor": 0.8},
                       "doubleSided": True}]

    # 노드: 0 = 좌표 변환 루트(OpenCV 카메라 → Y-up), 1 = 메시, 2.. = 관절
    nodes = [{"name": "Armature", "rotation": [1.0, 0.0, 0.0, 0.0], "children": []},  # X축 180도
             {"name": "SMAL_mesh", "mesh": 0, "skin": 0}]
    jbase = 2
    for j in range(NJ):
        p = parents[j]
        local = J[j] - (J[p] if p >= 0 else 0)
        nodes.append({"name": names[j], "translation": local.tolist(), "children": []})
    for j in range(NJ):
        p = parents[j]
        if p >= 0:
            nodes[jbase + p]["children"].append(jbase + j)
        else:
            nodes[0]["children"].append(jbase + j)
    nodes[0]["children"].append(1)
    g["nodes"] = nodes
    g["scenes"] = [{"nodes": [0]}]
    g["scene"] = 0

    ibm = np.tile(np.eye(4, dtype=np.float32), (NJ, 1, 1))
    ibm[:, :3, 3] = -J
    ibm_acc = glb.add(ibm.transpose(0, 2, 1).reshape(NJ, 16), FLOAT, "MAT4")  # column-major
    g["skins"] = [{"joints": list(range(jbase, jbase + NJ)), "inverseBindMatrices": ibm_acc, "skeleton": jbase}]

    times = (np.arange(T) / fps).astype(np.float32)
    t_acc = glb.add(times, FLOAT, "SCALAR", minmax=True)
    samplers, channels = [], []
    for j in range(NJ):
        q_acc = glb.add(quats[:, j].astype(np.float32), FLOAT, "VEC4")
        samplers.append({"input": t_acc, "output": q_acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": jbase + j, "path": "rotation"}})
    if root_t is not None:
        tr = (root_t + J[0][None]).astype(np.float32)
        tr_acc = glb.add(tr, FLOAT, "VEC3")
        samplers.append({"input": t_acc, "output": tr_acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": jbase, "path": "translation"}})
    g["animations"] = [{"name": "extracted", "samplers": samplers, "channels": channels}]
    glb.save(path)


def write_bvh(path, J, parents, quats, root_t, fps, names, scale=100.0):
    """BVH (Y-up, 단위 cm, ZXY 오일러). OpenCV 카메라 좌표를 X축 180도 돌려 Y-up으로 바꾼다."""
    NJ = len(parents)
    children = {j: [c for c in range(NJ) if parents[c] == j] for j in range(NJ)}
    fix = R.from_euler("x", 180, degrees=True)
    lines, order = ["HIERARCHY"], []

    def rec(j, depth):
        ind = "  " * depth
        root = parents[j] < 0
        off = fix.apply(J[j] - (0 if root else J[parents[j]])) * scale
        lines.append(f"{ind}{'ROOT' if root else 'JOINT'} {names[j]}")
        lines.append(f"{ind}{{")
        lines.append(f"{ind}  OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}")
        if root:
            lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{ind}  CHANNELS 3 Zrotation Xrotation Yrotation")
        order.append(j)
        for c in children[j]:
            rec(c, depth + 1)
        if not children[j]:
            lines.extend([f"{ind}  End Site", f"{ind}  {{", f"{ind}    OFFSET 0.0 0.0 0.0", f"{ind}  }}"])
        lines.append(f"{ind}}}")

    for r in [j for j in range(NJ) if parents[j] < 0]:
        rec(r, 0)
    T = quats.shape[0]
    lines += ["MOTION", f"Frames: {T}", f"Frame Time: {1.0 / fps:.6f}"]
    for t in range(T):
        vals = []
        for j in order:
            rot = fix * R.from_quat(quats[t, j]) * fix.inv()
            ez, ex, ey = rot.as_euler("ZXY", degrees=True)
            if parents[j] < 0:
                p = fix.apply(J[j] + (root_t[t] if root_t is not None else 0)) * scale
                vals += list(p)
            vals += [ez, ex, ey]
        lines.append(" ".join(f"{v:.4f}" for v in vals))
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--sigma", type=float, default=1.5, help="시간축 가우시안 스무딩 (프레임 단위, 0이면 끔)")
    ap.add_argument("--with_translation", action="store_true", help="카메라 기준 루트 이동 포함 (기본: 제자리)")
    ap.add_argument("--locomotion", action="store_true", help="발 접지 기반 이동 궤적 + 발 고정 (locomotion.py)")
    ap.add_argument("--no_lock", action="store_true", help="--locomotion에서 발 고정(IK)은 끄고 궤적만")
    ap.add_argument("--smal", default=SMAL_PKL)
    args = ap.parse_args()

    out = Path(args.out)
    d = np.load(out / f"{args.tag}.npz")
    valid = d["valid"].astype(bool)
    fps = float(d["fps"])
    smal = load_smal(args.smal)

    betas = np.median(d["betas"][valid], axis=0)
    nb = betas.shape[0]
    v_shaped = smal["v_template"] + np.einsum("vck,k->vc", smal["shapedirs"][:, :, :nb], betas)
    J = smal["J_regressor"] @ v_shaped
    parents = smal["parents"].copy()
    parents[parents > len(parents)] = -1
    parents[0] = -1
    NJ = len(parents)
    names = [f"j{j:02d}" for j in range(NJ)]

    rot = np.concatenate([d["global_orient"], d["pose"]], axis=1)  # [T, 35, 3, 3]
    assert rot.shape[1] == NJ, (rot.shape, NJ)
    rot = fill_invalid(rot, valid)
    quats = smooth_rotmats(rot, args.sigma)

    root_t, loco = None, None
    if args.locomotion:
        from locomotion import apply_locomotion
        rmats = R.from_quat(quats.reshape(-1, 4)).as_matrix().reshape(quats.shape[:2] + (3, 3))
        rmats, root_t, loco = apply_locomotion(rmats, J, parents, fps, lock=not args.no_lock)
        quats = smooth_rotmats(rmats, 0)
    elif args.with_translation:
        root_t = fill_invalid(d["cam_t_full"], valid)
        root_t = gaussian_filter1d(root_t, sigma=max(args.sigma, 1e-6), axis=0, mode="nearest") if args.sigma > 0 else root_t
        root_t = root_t - root_t[0]

    suffix = f"_s{args.sigma:g}" + ("_loco" + ("_nolock" if args.no_lock else "") if args.locomotion
                                     else "_trans" if args.with_translation else "")
    adir = out / "asset"
    adir.mkdir(exist_ok=True)
    glb_path = adir / f"{args.tag}{suffix}.glb"
    bvh_path = adir / f"{args.tag}{suffix}.bvh"
    write_glb(glb_path, v_shaped, smal["faces"], smal["weights"], J, parents, quats, root_t, fps, names)
    write_bvh(bvh_path, J, parents, quats, root_t, fps, names)

    # 떨림 지표: 프레임 간 관절 회전 변화량(도) 평균. 스무딩 전후 비교용
    q_raw = smooth_rotmats(rot, 0)
    def jitter(q):
        dots = np.abs((q[1:] * q[:-1]).sum(-1)).clip(0, 1)
        return float(np.degrees(2 * np.arccos(dots)).mean())
    stats = {"frames": int(len(valid)), "valid_frames": int(valid.sum()), "fps": fps,
             "sigma": args.sigma, "joint_angle_change_deg_raw": jitter(q_raw),
             "joint_angle_change_deg_smoothed": jitter(quats)}
    if loco:
        stats["locomotion"] = {k: v for k, v in loco.items() if k != "contacts"}
        np.save(adir / f"{args.tag}{suffix}_contacts.npy", np.array(loco["contacts"], np.uint8))
    (adir / f"{args.tag}{suffix}_stats.json").write_text(json.dumps(stats, indent=2))
    print("exported", glb_path.name, bvh_path.name, stats)


if __name__ == "__main__":
    main()
