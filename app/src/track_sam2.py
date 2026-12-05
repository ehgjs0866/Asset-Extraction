"""2) SAM 2 영상 추적 (sam2 env).

prompt.json의 박스로 SAM 2.1 video predictor를 초기화하고 앞뒤로 전파한다.
프레임별 마스크에서 bbox를 뽑아 track.npz에 저장하고, 마스크 오버레이 영상을 만든다.

사용: python track_sam2.py --out app/output/baseline/dog_run_01 [--model large|small]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

MODELS = {
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="large", choices=MODELS)
    ap.add_argument("--ckpt_dir", default=str(Path.home() / "third_party/sam2/checkpoints"))
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    out = Path(args.out)
    prompt = json.loads((out / "prompt.json").read_text())
    frames_dir = prompt["frames"]
    cfg, ck = MODELS[args.model]

    predictor = build_sam2_video_predictor(cfg, str(Path(args.ckpt_dir) / ck), device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=frames_dir, offload_video_to_cpu=True,
                                     offload_state_to_cpu=False)
        n = state["num_frames"]
        H, W = state["video_height"], state["video_width"]
        predictor.add_new_points_or_box(state, frame_idx=prompt["frame_idx"], obj_id=1,
                                        box=np.array(prompt["box_xyxy"], dtype=np.float32))
        masks = np.zeros((n, H, W), dtype=bool)
        for reverse in (False, True):
            for fidx, obj_ids, logits in predictor.propagate_in_video(state, reverse=reverse):
                masks[fidx] = (logits[0, 0] > 0).cpu().numpy()

    # 마스크 → bbox (마스크가 비면 NaN)
    bboxes = np.full((n, 4), np.nan, dtype=np.float32)
    area = masks.reshape(n, -1).sum(1)
    for i in range(n):
        if area[i] > 0:
            ys, xs = np.where(masks[i])
            bboxes[i] = [xs.min(), ys.min(), xs.max(), ys.max()]
    np.savez_compressed(out / "track.npz", bboxes=bboxes, mask_area=area,
                        masks=np.packbits(masks, axis=-1), shape=np.array([n, H, W]))

    # 오버레이 영상
    frames = sorted(Path(frames_dir).glob("*.jpg"))
    vw = cv2.VideoWriter(str(out / "track_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    for i, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        if area[i] > 0:
            color = np.zeros_like(img)
            color[masks[i]] = (0, 200, 255)
            img = cv2.addWeighted(img, 1.0, color, 0.5, 0)
            x0, y0, x1, y1 = bboxes[i].astype(int)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(img, f"{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
    empty = int((area == 0).sum())
    stats = {"num_frames": int(n), "empty_mask_frames": empty, "model": args.model}
    (out / "track_stats.json").write_text(json.dumps(stats, indent=2))
    print("track", stats)


if __name__ == "__main__":
    main()
