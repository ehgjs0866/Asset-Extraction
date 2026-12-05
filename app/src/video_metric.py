"""실제 영상용 라벨 없는 평가 지표 (animer env).

정답 3D가 없는 실제 영상에서, 예측 메시를 원본 카메라로 투영한 실루엣과 SAM 2 마스크의 IoU를 프레임마다 잰다.
(메시가 동물 윤곽에 얼마나 맞는지 = 자세·크기·위치 정합도) + 프레임 간 관절 회전 변화량(떨림).

사용: python video_metric.py --out app/output/baseline/cat_walk_01 --tags baseline run2_lr2e-5 run1
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from scipy.spatial.transform import Rotation as R


def silhouette(renderer, verts, faces, cam_t, focal, W, H, scale):
    v = (verts + cam_t[None]).copy()
    v[:, 1:] *= -1  # OpenCV → OpenGL
    scene = pyrender.Scene(bg_color=(0, 0, 0, 0))
    scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(v, faces, process=False)))
    f = focal * scale
    scene.add(pyrender.IntrinsicsCamera(fx=f, fy=f, cx=W * scale / 2, cy=H * scale / 2, zfar=1e4), pose=np.eye(4))
    _, depth = renderer.render(scene)
    return depth > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", nargs="+", default=["baseline"])
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    tr = np.load(out / "track.npz")
    n, H, W = tr["shape"]
    masks = np.unpackbits(tr["masks"], axis=-1)[..., :W].astype(bool)
    h, w = int(H * args.scale), int(W * args.scale)
    renderer = pyrender.OffscreenRenderer(w, h)
    res = {}
    for tag in args.tags:
        d = np.load(out / f"{tag}.npz")
        ious = []
        for i in range(n):
            if not d["valid"][i]:
                continue
            sil = silhouette(renderer, d["vertices"][i], d["faces"], d["cam_t_full"][i], float(d["focal_full"][i]),
                             W, H, args.scale)
            gt = masks[i][::int(round(1 / args.scale)), ::int(round(1 / args.scale))][:h, :w]
            ious.append((sil & gt).sum() / max((sil | gt).sum(), 1))
        rot = np.concatenate([d["global_orient"], d["pose"]], 1)[d["valid"]]
        q = R.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(len(rot), -1, 4)
        dots = np.abs((q[1:] * q[:-1]).sum(-1)).clip(0, 1)
        res[tag] = {"mask_iou_mean": float(np.mean(ious)), "mask_iou_median": float(np.median(ious)),
                    "mask_iou_p10": float(np.percentile(ious, 10)),
                    "jitter_deg": float(np.degrees(2 * np.arccos(dots)).mean()), "frames": len(ious)}
        print(out.name, tag, res[tag])
    renderer.delete()
    (out / "video_metric.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
