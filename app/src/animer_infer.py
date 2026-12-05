"""3) 프레임별 AniMer 추론 (animer env).

track.npz의 프레임별 bbox로 AniMer를 돌려 SMAL 파라미터, 정점, 카메라를 저장하고
원본 프레임 위에 메시를 겹친 오버레이 영상을 만든다. 모델 실행과 외부 모델링(Blender 등)은
분리한다(vault 규칙): 이 스크립트는 animer.npz만 저장하고, 에셋 변환은 별도 스크립트가 이 파일을 읽는다.

사용: python animer_infer.py --out app/output/baseline/dog_run_01 [--checkpoint ...] [--tag baseline]
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import torch
from tqdm import tqdm

from amr.datasets.vitdet_dataset import ViTDetDataset
from amr.models import load_amr
from amr.utils import recursive_to
from amr.utils.renderer import Renderer, cam_crop_to_full

import sys
sys.path.insert(0, str(Path(__file__).parent))
from lora import load_lora  # noqa: E402

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
DEFAULT_CKPT = str(Path.home() / "third_party/AniMer/data/AniMer/checkpoints/checkpoint.ckpt")


def to_np(x):
    return x.detach().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--lora", default=None, help="LoRA 가중치 (.pt). 지정하면 fine-tuned 모델로 추론")
    ap.add_argument("--tag", default="animer", help="출력 파일 접두어 (baseline / lora 등 비교용)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rescale", type=float, default=1.0, help="bbox 확대 배율 (AniMer demo 기본 1.0)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no_render", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    prompt = json.loads((out / "prompt.json").read_text())
    track = np.load(out / "track.npz")
    bboxes = track["bboxes"]
    frames = sorted(Path(prompt["frames"]).glob("*.jpg"))
    n = len(frames)
    valid = ~np.isnan(bboxes).any(1)

    device = torch.device("cuda")
    model, cfg = load_amr(args.checkpoint)
    if args.lora:
        print("LoRA", load_lora(model, args.lora))
    model = model.to(device).eval()
    renderer = Renderer(cfg, faces=model.smal.faces)

    res = {}  # key -> list per frame (None for invalid)
    idxs = np.where(valid)[0]
    for s in tqdm(range(0, len(idxs), args.batch), desc="AniMer"):
        chunk = idxs[s:s + args.batch]
        dsets = []
        for i in chunk:
            img = cv2.cvtColor(cv2.imread(str(frames[i])), cv2.COLOR_BGR2RGB)
            dsets.append(ViTDetDataset(cfg, img, bboxes[i:i + 1], rescale_factor=args.rescale))
        items = []
        with contextlib.redirect_stdout(io.StringIO()):  # 데이터셋이 매 항목 print
            for d in dsets:
                items.append(d[0])
        batch = torch.utils.data.default_collate(items)
        batch = recursive_to(batch, device)
        with torch.no_grad():
            o = model(batch)
        img_size = batch["img_size"].float()
        focal = cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * img_size.max(dim=1).values
        cam_full = cam_crop_to_full(o["pred_cam"], batch["box_center"].float(), batch["box_size"].float(),
                                    img_size, focal)
        rec = {
            "global_orient": to_np(o["pred_smal_params"]["global_orient"]),
            "pose": to_np(o["pred_smal_params"]["pose"]),
            "betas": to_np(o["pred_smal_params"]["betas"]),
            "vertices": to_np(o["pred_vertices"]),
            "keypoints_3d": to_np(o["pred_keypoints_3d"]),
            "keypoints_2d_crop": to_np(o["pred_keypoints_2d"]),
            "cam_t_full": to_np(cam_full),
            "focal_full": to_np(focal).reshape(-1),
            "box_center": to_np(batch["box_center"]),
            "box_size": to_np(batch["box_size"]).reshape(-1),
        }
        for k, v in rec.items():
            res.setdefault(k, [None] * n)
            for j, i in enumerate(chunk):
                res[k][i] = v[j]

    # 무효 프레임은 NaN으로 채워 배열화
    arrays = {}
    for k, lst in res.items():
        tmpl = next(x for x in lst if x is not None)
        arrays[k] = np.stack([x if x is not None else np.full_like(tmpl, np.nan) for x in lst])
    arrays["valid"] = valid
    arrays["faces"] = model.smal.faces.astype(np.int32) if hasattr(model.smal.faces, "astype") else to_np(model.smal.faces).astype(np.int32)
    arrays["fps"] = np.array(args.fps)
    np.savez_compressed(out / f"{args.tag}.npz", **arrays)
    print("saved", out / f"{args.tag}.npz", {k: v.shape for k, v in arrays.items() if hasattr(v, "shape")})

    if args.no_render:
        return
    H, W = cv2.imread(str(frames[0])).shape[:2]
    vw = cv2.VideoWriter(str(out / f"{args.tag}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for i in tqdm(range(n), desc="render"):
        img = cv2.imread(str(frames[i])).astype(np.float32) / 255.0
        if valid[i]:
            rgba = renderer.render_rgba_multiple([arrays["vertices"][i]], cam_t=[arrays["cam_t_full"][i]],
                                                 render_res=[W, H], mesh_base_color=LIGHT_BLUE,
                                                 scene_bg_color=(1, 1, 1),
                                                 focal_length=float(arrays["focal_full"][i]))
            a = rgba[:, :, 3:4]
            img = img * (1 - a) + rgba[:, :, 2::-1] * a  # RGB → BGR
        frame = (img * 255).clip(0, 255).astype(np.uint8)
        cv2.putText(frame, f"{args.tag} {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()


if __name__ == "__main__":
    main()
