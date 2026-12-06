"""발표 데모 클립: 왼쪽 = 원본 영상 + 메시 오버레이, 오른쪽 = 내보낸 에셋(스무딩된 제자리 애니메이션)을 다른 시점에서 렌더 (animer env).

에셋 쪽은 export_asset.py와 같은 체형(betas 중앙값)·스무딩(σ)·LBS로 만든 정점을 쓰므로 GLB를 재생한 모습과 같다.
AniMer 폴더에서 실행 (SMAL 파일 상대경로).

사용: python demo_clip.py --out ~/proj/app/output/baseline/dog_run_01 --tag run2_lr2e-5 [--yaw 60] [--sigma 1.5]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import trimesh
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).parent))
from export_asset import SMAL_PKL, fill_invalid, load_smal, smooth_rotmats  # noqa: E402


def lbs(v_shaped, J, parents, weights, rots):
    """rots [NJ,3,3] 로컬 회전 → 정점 [V,3] (posedirs 없이, export한 GLB와 같은 방식)."""
    NJ = len(parents)
    G = np.zeros((NJ, 4, 4))
    for j in range(NJ):
        L = np.eye(4)
        L[:3, :3] = rots[j]
        L[:3, 3] = J[j] - (J[parents[j]] if parents[j] >= 0 else 0)
        G[j] = L if parents[j] < 0 else G[parents[j]] @ L
    A = G.copy()
    A[:, :3, 3] -= np.einsum("jab,jb->ja", G[:, :3, :3], J)
    T = np.einsum("vj,jab->vab", weights, A)
    return np.einsum("vab,vb->va", T[:, :3, :3], v_shaped) + T[:, :3, 3]


def look_at(eye, target):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, eye
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run2_lr2e-5")
    ap.add_argument("--sigma", type=float, default=1.5)
    ap.add_argument("--yaw", type=float, default=60.0, help="원래 카메라 대비 에셋 렌더 시점 회전(도)")
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    out = Path(args.out)
    d = np.load(out / f"{args.tag}.npz")
    valid = d["valid"].astype(bool)
    fps = float(d["fps"])
    smal = load_smal(SMAL_PKL)
    betas = np.median(d["betas"][valid], axis=0)
    v_shaped = smal["v_template"] + np.einsum("vck,k->vc", smal["shapedirs"][:, :, :len(betas)], betas)
    J = smal["J_regressor"] @ v_shaped
    parents = smal["parents"].copy()
    parents[parents > len(parents)] = -1
    parents[0] = -1
    rot = fill_invalid(np.concatenate([d["global_orient"], d["pose"]], 1), valid)
    quats = smooth_rotmats(rot, args.sigma)  # [T,NJ,4] xyzw
    T_, NJ = quats.shape[:2]

    flip = np.diag([1.0, -1.0, -1.0])  # OpenCV → Y-up
    verts = np.stack([lbs(v_shaped, J, parents, smal["weights"], R.from_quat(quats[t]).as_matrix()) @ flip.T
                      for t in range(T_)])
    ground = verts[..., 1].min()
    c = verts.reshape(-1, 3).mean(0)
    rad = np.linalg.norm(verts.reshape(-1, 3) - c, axis=1).max()
    yaw = np.radians(args.yaw)
    # 원래 카메라는 +Z 쪽(Y-up 변환 후)에 있음 → yaw만큼 돌리고 약간 위에서
    eye = c + rad * 3.4 * np.array([np.sin(yaw), 0.35, np.cos(yaw)])
    cam_pose = look_at(eye, c)

    H = args.height
    W = H
    r = pyrender.OffscreenRenderer(W, H)
    floor = trimesh.creation.box(extents=[rad * 8, 0.002, rad * 8])
    floor.apply_translation([c[0], ground - 0.001, c[2]])
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=(0.79, 0.64, 0.48, 1.0), roughnessFactor=0.7)
    fmat = pyrender.MetallicRoughnessMaterial(baseColorFactor=(0.35, 0.37, 0.4, 1.0), roughnessFactor=1.0)

    ov = cv2.VideoCapture(str(out / f"{args.tag}_overlay.mp4"))
    dst = out / f"demo_{args.tag}.mp4"
    frames = []
    for t in range(T_):
        ok, left = ov.read()
        if not ok:
            break
        left = cv2.resize(left, (int(left.shape[1] * H / left.shape[0]) // 2 * 2, H))
        scene = pyrender.Scene(bg_color=(0.11, 0.12, 0.14, 1.0), ambient_light=(0.35, 0.35, 0.35))
        scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(verts[t], smal["faces"], process=False), material=mat))
        scene.add(pyrender.Mesh.from_trimesh(floor, material=fmat))
        scene.add(pyrender.PerspectiveCamera(yfov=np.radians(35)), pose=cam_pose)
        scene.add(pyrender.DirectionalLight(intensity=3.0), pose=look_at(c + np.array([2.0, 4.0, 1.0]), c))
        color, _ = r.render(scene)
        right = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        frame = np.concatenate([left, right], 1)
        cv2.putText(frame, "input + mesh", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"exported asset (in place, smoothed s={args.sigma:g})", (left.shape[1] + 12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(frame)
    r.delete()
    h, w = frames[0].shape[:2]
    ff = subprocess.Popen(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                           "-crf", "20", str(dst)], stdin=subprocess.PIPE)
    for f in frames:
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    (out / "sheets").mkdir(exist_ok=True)
    cv2.imwrite(str(out / "sheets" / f"demo_{args.tag}.jpg"), frames[len(frames) // 2])
    print("saved", dst, len(frames), "frames")


if __name__ == "__main__":
    main()
