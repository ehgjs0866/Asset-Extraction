"""5단계-3: 생성 이미지 품질 필터 + 학습/평가 분할 (sam2 env, sam2 레포 폴더에서 실행).

ControlNet이 깊이 조건을 무시하고 다른 모양을 그리면 3D 라벨과 이미지가 어긋난다.
생성 이미지에서 SAM 2(박스 프롬프트 = 렌더 bbox)로 동물 마스크를 뽑고,
렌더 마스크와의 IoU가 기준 이상인 것만 남긴다. 결과: train.json / test.json (+ 통계, 예시 시트)

사용: python synth_filter.py --root ~/datasets/synth_catdog --iou 0.75 --test_ratio 0.1
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "datasets/synth_catdog"))
    ap.add_argument("--iou", type=float, default=0.75)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    data = json.load(open(root / "render.json"))
    pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "checkpoints/sam2.1_hiera_large.pt"))

    kept, ious = [], []
    for e in tqdm(data["data"]):
        ip = root / e["img_path"]
        if not ip.exists():
            continue
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        rm = cv2.imread(str(root / e["mask_path"]), 0) > 127
        x, y, w, h = e["bbox"]
        box = np.array([x - 4, y - 4, x + w + 4, y + h + 4], np.float32)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred.set_image(img)
            m, sc, _ = pred.predict(box=box, multimask_output=False)
        gm = m[0] > 0
        iou = float((gm & rm).sum() / max((gm | rm).sum(), 1))
        e["sam_iou"] = iou
        ious.append((e["species"], iou))
        if iou >= args.iou:
            kept.append(e)

    rnd = random.Random(args.seed)
    rnd.shuffle(kept)
    n_test = int(len(kept) * args.test_ratio)
    splits = {"test": kept[:n_test], "train": kept[n_test:]}
    for k, v in splits.items():
        (root / f"{k}.json").write_text(json.dumps({"data": v, "flength": data["flength"],
                                                    "supercategories": data["supercategories"]}))
    stats = {"generated": len(ious), "kept": len(kept), "iou_threshold": args.iou,
             "train": len(splits["train"]), "test": len(splits["test"])}
    for sp in ("cat", "dog"):
        a = np.array([i for s, i in ious if s == sp])
        if len(a):
            stats[sp] = {"generated": int(len(a)), "kept": int((a >= args.iou).sum()),
                         "iou_mean": float(a.mean()), "iou_median": float(np.median(a))}
    (root / "filter_stats.json").write_text(json.dumps(stats, indent=2))
    (root / "all_with_iou.json").write_text(json.dumps(data))
    print(json.dumps(stats, indent=2))

    # 예시 시트: 통과 8장 / 탈락 8장 (이미지 | 깊이 조건)
    rej = [e for e in data["data"] if "sam_iou" in e and e["sam_iou"] < args.iou]
    rows = []
    for group in (kept[:8], rej[:8]):
        tiles = []
        for e in group:
            im = cv2.resize(cv2.imread(str(root / e["img_path"])), (192, 192))
            cd = cv2.resize(cv2.imread(str(root / e["cond_path"])), (192, 192))
            t = np.vstack([im, cd])
            cv2.putText(t, f"{e['sam_iou']:.2f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(t)
        while len(tiles) < 8:
            tiles.append(np.zeros((384, 192, 3), np.uint8))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(root / "filter_examples.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main()
