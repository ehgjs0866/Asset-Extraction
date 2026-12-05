"""1) 첫 프롬프트 박스 찾기 (animer env).

영상 프레임 폴더에서 detectron2(AniMer 데모와 같은 COCO Faster R-CNN)로 동물을 찾고,
가장 큰 동물 박스가 처음 잡히는 프레임을 SAM 2 프롬프트로 저장한다.

사용: python detect_prompt.py --frames app/data/frames/dog_run_01 --out app/output/baseline/dog_run_01
"""
import argparse
import json
from pathlib import Path

import cv2
import detectron2.config
import detectron2.engine
from detectron2 import model_zoo

# COCO 동물 클래스 (AniMer demo.py와 동일): bird 제외
# 15 cat, 16 dog, 17 horse, 18 sheep, 19 cow, 21 bear, 22 zebra
ANIMAL_CLASSES = {15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 21: "bear", 22: "zebra"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5, help="몇 프레임마다 검출을 시도할지")
    ap.add_argument("--max_tries", type=int, default=40)
    ap.add_argument("--score", type=float, default=0.7)
    args = ap.parse_args()

    cfg = detectron2.config.get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.MODEL.WEIGHTS = ("https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/"
                         "faster_rcnn_X_101_32x8d_FPN_3x/139173657/model_final_68b088.pkl")
    detector = detectron2.engine.DefaultPredictor(cfg)

    frames = sorted(Path(args.frames).glob("*.jpg"))
    best = None
    for idx in range(0, min(len(frames), args.stride * args.max_tries), args.stride):
        img = cv2.imread(str(frames[idx]))  # DefaultPredictor는 BGR 입력
        inst = detector(img)["instances"].to("cpu")
        for box, c, s in zip(inst.pred_boxes.tensor.numpy(), inst.pred_classes.numpy(), inst.scores.numpy()):
            if int(c) in ANIMAL_CLASSES and s > args.score:
                area = float((box[2] - box[0]) * (box[3] - box[1]))
                if best is None or area > best["area"]:
                    best = {"frame_idx": idx, "box_xyxy": [float(v) for v in box], "score": float(s),
                            "class": ANIMAL_CLASSES[int(c)], "area": area}
        if best is not None:
            break  # 처음 잡힌 프레임에서 가장 큰 동물

    if best is None:
        raise SystemExit(f"동물을 찾지 못했다: {args.frames}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best["frames"] = str(Path(args.frames).resolve())
    best["num_frames"] = len(frames)
    (out / "prompt.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))
    print("prompt", best)


if __name__ == "__main__":
    main()
