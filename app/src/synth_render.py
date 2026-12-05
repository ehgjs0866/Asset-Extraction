"""5단계-1: 합성 데이터용 SMAL 렌더링 (animer env, AniMer 레포 폴더에서 실행).

AniMer와 같은 SMAL 파일로 고양이/개 자세·체형·시점을 샘플링해 렌더링하고,
ControlNet 조건(깊이 맵)과 정답 라벨(Animal3D/CtrlAni3D 형식)을 만든다.
라벨 규약은 CtrlAni3D train.json으로 검증함: 카메라 좌표계, f=1000, 주점=이미지 중심, 512x512,
keypoint_3d = SMAL 26 키포인트(+trans), keypoint_2d = 투영 (오차 0.49px).

자세 출처
- CtrlAni3D train의 cat/dog (+ 형태가 가까운 wolf, lion, tiger, cheetah) 항목의 pose
- 우리 대표 영상 3개의 AniMer 출력(baseline.npz)  → 실제 영상 동작 분포를 반영
자세에 작은 잡음, 카메라 수직축 기준 무작위 회전(뒤·옆·앞모습), 무작위 크기·위치.

사용:
  python synth_render.py --n_cat 700 --n_dog 500 --out ~/datasets/synth_catdog
"""
import argparse
import json
import os
import pickle
import random
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import torch
import trimesh
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from amr.models.smal_warapper import SMAL

F = 1000.0
S = 512
CTRL = Path.home() / "datasets/control_animal3dlatest"
VIDEOS = Path.home() / "proj/app/output/baseline"
DONORS = {"cat": ["cat", "lion", "tiger", "cheetah"], "dog": ["dog", "wolf"]}
VIDEO_SPECIES = {"cat_walk_01": "cat", "dog_run_01": "dog", "horse_trot_01": None}


def load_pools():
    d = json.load(open(CTRL / "train.json"))
    pools = {"cat": {"pose": [], "shape": []}, "dog": {"pose": [], "shape": []}}
    meta = {}
    for e in d["data"]:
        sp = e["img_path"].split("/")[2]
        for tgt, donors in DONORS.items():
            if sp in donors:
                pools[tgt]["pose"].append(np.array(e["pose"], np.float32))
                if sp == tgt:  # 체형은 해당 종에서만
                    pools[tgt]["shape"].append(np.array(e["shape"] + e["shape_extra"], np.float32))
                    meta.setdefault(tgt, {"supercategory": e["supercategory"], "category": e["category"]})
    # 영상 자세 (회전행렬 → axis-angle), 3프레임마다
    for name, sp in VIDEO_SPECIES.items():
        f = VIDEOS / name / "baseline.npz"
        if sp is None or not f.exists():
            continue
        z = np.load(f)
        rot = np.concatenate([z["global_orient"], z["pose"]], 1)[z["valid"]][::3]
        aa = R.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(len(rot), -1).astype(np.float32)
        pools[sp]["pose"] += list(aa)
        pools[sp]["shape"].append(np.median(z["betas"][z["valid"]], 0).astype(np.float32))
    for k in pools:
        print(k, "poses", len(pools[k]["pose"]), "shapes", len(pools[k]["shape"]))
    return pools, meta, d["flength"]


def sample_params(pool, rng):
    pose = pool["pose"][rng.integers(len(pool["pose"]))].copy().reshape(35, 3)
    pose[1:] += rng.normal(0, 0.05, size=(34, 3)).astype(np.float32)  # 관절 잡음
    # 카메라 수직축(y) 기준 회전으로 보는 방향을 바꾸고, 카메라 높이(내려다보는 각)와 약간의 roll을 준다.
    yaw = rng.uniform(-np.pi, np.pi)
    elev = R.from_euler("xz", [rng.uniform(-0.05, 0.45), rng.normal(0, 0.04)])
    g = elev * R.from_euler("y", yaw) * R.from_rotvec(pose[0])
    pose[0] = g.as_rotvec()
    betas = pool["shape"][rng.integers(len(pool["shape"]))].copy()
    betas[:20] += rng.normal(0, 0.15, 20).astype(np.float32)
    up = elev.apply([0.0, -1.0, 0.0])  # 지면 법선 (OpenCV에서 위쪽은 -y)
    return pose.reshape(-1), betas, up


def smal_forward(smal, pose_aa, betas, transl):
    rm = torch.tensor(R.from_rotvec(pose_aa.reshape(-1, 3)).as_matrix(), dtype=torch.float32)[None]
    o = smal(betas=torch.tensor(betas)[None], global_orient=rm[:, :1], pose=rm[:, 1:],
             transl=torch.tensor(transl, dtype=torch.float32)[None], pose2rot=False)
    return o.vertices[0].numpy(), o.joints[0].numpy()


def project(P):
    return P[:, :2] / P[:, 2:3] * F + S / 2


def place(smal, pose, betas, rng):
    """동물이 이미지의 50~85%를 차지하고 화면 안에 들어오도록 trans를 정한다."""
    v, _ = smal_forward(smal, pose, betas, np.array([0, 0, 0], np.float32))
    c = v.mean(0)
    t = np.array([-c[0], -c[1], 10.0 - c[2]], np.float32)
    for _ in range(3):
        p = project(v + t)
        size = (p.max(0) - p.min(0)).max()
        t[2] = (t[2] + c[2]) * size / (rng.uniform(0.5, 0.85) * S) - c[2]
    p = project(v + t)
    lo, hi = p.min(0), p.max(0)
    margin = 8
    shift = np.array([rng.uniform(margin - lo[0], S - margin - hi[0]) if hi[0] - lo[0] < S - 2 * margin else (S / 2 - (lo[0] + hi[0]) / 2),
                      rng.uniform(margin - lo[1], S - margin - hi[1]) if hi[1] - lo[1] < S - 2 * margin else (S / 2 - (lo[1] + hi[1]) / 2)])
    zc = (v + t)[:, 2].mean()
    t[:2] += shift * zc / F
    return t


def ground_mesh(verts, up, size=60.0):
    """동물 발 아래(법선 방향으로 가장 낮은 점)를 지나는 큰 사각 지면."""
    up = np.asarray(up) / np.linalg.norm(up)
    low = verts[np.argmin(verts @ up)]
    a = np.cross(up, [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    c = low - up * 0.005
    q = [c + size * (sa * a + sb * b) for sa, sb in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    return trimesh.Trimesh(np.array(q), np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]]), process=False)


def render(renderer, verts, faces, extra=None):
    scene = pyrender.Scene(ambient_light=(0.5, 0.5, 0.5), bg_color=(0, 0, 0, 0))
    # OpenCV 카메라(y 아래, z 앞) → OpenGL 카메라: x축 180도
    flip = np.eye(4)
    flip[1, 1] = flip[2, 2] = -1
    scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(verts, faces, process=False), smooth=True), pose=flip)
    if extra is not None:
        scene.add(pyrender.Mesh.from_trimesh(extra, smooth=False), pose=flip)
    cam = pyrender.IntrinsicsCamera(fx=F, fy=F, cx=S / 2, cy=S / 2, znear=0.05, zfar=1000)
    scene.add(cam, pose=np.eye(4))
    scene.add(pyrender.DirectionalLight(intensity=3.0), pose=np.eye(4))
    color, depth = renderer.render(scene)
    return depth


def depth_to_cond(depth):
    """ControlNet depth 조건: 역깊이 정규화(MiDaS 형식, 가까울수록 밝게), 하늘(무한대)은 0."""
    m = depth > 0
    cond = np.zeros_like(depth)
    if m.any():
        inv = 1.0 / depth[m]
        lo, hi = 0.0, np.percentile(inv, 99.5)
        cond[m] = np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)
    return (cond * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cat", type=int, default=700)
    ap.add_argument("--n_dog", type=int, default=500)
    ap.add_argument("--out", default=str(Path.home() / "datasets/synth_catdog"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    smal = SMAL(**pickle.load(open("data/smal/my_smpl_00781_4_all.pkl", "rb"), encoding="latin1"))
    faces = smal.faces.numpy() if torch.is_tensor(smal.faces) else np.asarray(smal.faces)
    pools, meta, flength = load_pools()
    renderer = pyrender.OffscreenRenderer(S, S)

    entries = []
    for sp, n in [("cat", args.n_cat), ("dog", args.n_dog)]:
        for k in ("cond", "masks", "images"):
            (out / k / sp).mkdir(parents=True, exist_ok=True)
        for i in tqdm(range(n), desc=sp):
            pose, betas, up = sample_params(pools[sp], rng)
            t = place(smal, pose, betas, rng)
            v, J = smal_forward(smal, pose, betas, t)
            m = render(renderer, v, faces) > 0  # 동물만 → 마스크
            cond = depth_to_cond(render(renderer, v, faces, ground_mesh(v, up)))  # 동물 + 지면 → 조건
            if m.sum() < 2000:
                continue
            name = f"{sp}/{i:05d}.png"
            cv2.imwrite(str(out / "cond" / name), cond)
            cv2.imwrite(str(out / "masks" / name), (m * 255).astype(np.uint8))
            kp2 = project(J)
            vis = ((kp2[:, 0] >= 0) & (kp2[:, 0] < S) & (kp2[:, 1] >= 0) & (kp2[:, 1] < S)).astype(np.float32)
            ys, xs = np.where(m)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]
            entries.append({
                "img_path": f"images/{name}", "mask_path": f"masks/{name}", "cond_path": f"cond/{name}",
                "bbox": bbox,
                "keypoint_2d": np.concatenate([kp2, vis[:, None]], 1).tolist(),
                "keypoint_3d": J.tolist(),
                "pose": pose.tolist(), "shape": betas[:20].tolist(), "shape_extra": betas[20:].tolist(),
                "trans": t.tolist(),
                "supercategory": meta[sp]["supercategory"], "category": meta[sp]["category"],
                "with_tail": 1, "height": S, "width": S, "species": sp,
            })
    renderer.delete()
    (out / "render.json").write_text(json.dumps({"data": entries, "flength": flength,
                                                   "supercategories": [0, 1, 2, 3, 4]}))
    print("rendered", len(entries), "→", out / "render.json")


if __name__ == "__main__":
    main()
