"""4단계: AniMer 정량 평가 (animer env). AniMer eval.py를 감싼 것.

eval.py와 같은 지표(PA-MPJPE, PA-MPVPE, PCK@0.10/0.15, AUC)를 계산하되,
- 모델을 GPU로 올리고(원본은 누락), worker 수를 줄이고(원본 64)
- 종(폴더)별로 나눠 집계해 약점 종을 찾고
- 결과를 JSON으로 저장한다 (발표 표 재료).

사용 (AniMer 레포 폴더에서):
  python eval_animer.py --checkpoint data/AniMer/checkpoints/checkpoint.ckpt --tag baseline \
      --out ~/proj/app/output/eval
"""
import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from amr.configs import get_config
from amr.datasets.datasets import EvaluationDataset
from amr.models import load_amr
from amr.utils import recursive_to
from amr.utils.evaluate_metric import Evaluator

import sys
sys.path.insert(0, str(Path(__file__).parent))
from lora import load_lora  # noqa: E402

DS = Path.home() / "datasets"
DATASETS = {
    # name: (root, json, has_3d, group_fn)
    "CTRLANI3D_TEST": (DS / "control_animal3dlatest", DS / "control_animal3dlatest/test.json", True,
                       lambda d: d["img_path"].split("/")[2]),
    "ANIMAL_KINGDOM_TEST": (DS / "Animal_Kingdom_test", DS / "Animal_Kingdom_test/test.json", False,
                            lambda d: "all"),
    # 직접 만든 고양이·개 합성셋의 test 분할 (synth_filter.py)
    "SYNTH_CATDOG_TEST": (DS / "synth_catdog", DS / "synth_catdog/test.json", True,
                          lambda d: d["species"]),
}
PCK_TH = [0.10, 0.15]


def run(model, cfg, evaluator, root, json_path, has_3d, bs, workers):
    ds = EvaluationDataset(root_image=str(root), json_file=str(json_path), augm_config=None,
                           focal_length=cfg.SMAL.get("FOCAL_LENGTH", 1000), image_size=cfg.MODEL.IMAGE_SIZE)
    dl = DataLoader(ds, batch_size=bs, num_workers=workers)
    m = defaultdict(list)
    n = []
    for batch in tqdm(dl, leave=False):
        batch = recursive_to(batch, "cuda")
        with torch.no_grad():
            out = model(batch)
        if has_3d:
            a, b = evaluator.eval_3d(out, batch)
            m["PA-MPJPE"].append(float(a))
            m["PA-MPVPE"].append(float(b))
        pck, auc = evaluator.eval_2d(out, batch, pck_threshold=PCK_TH)
        for i, th in enumerate(PCK_TH):
            m[f"PCK@{th}"].append(float(np.asarray(pck)[i]))
        m["AUC"].append(float(auc))
        n.append(batch["img"].shape[0])
    w = np.array(n, dtype=float)
    return {k: float((np.array(v) * w).sum() / w.sum()) for k, v in m.items()} | {"n": int(w.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="data/AniMer/checkpoints/checkpoint.ckpt")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--lora", default=None, help="train_lora.py가 저장한 .pt (없으면 기본 모델)")
    ap.add_argument("--out", default=str(Path.home() / "proj/app/output/eval"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--groups", nargs="*", default=["dog", "cat", "horse"],
                    help="종별 집계할 그룹 (CtrlAni3D 폴더 이름). 'all'은 항상 포함")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    model, cfg = load_amr(args.checkpoint)
    if args.lora:
        print("LoRA", load_lora(model, args.lora))
    model = model.cuda().eval()
    evaluator = Evaluator(smal_model=model.smal, image_size=cfg.MODEL.IMAGE_SIZE)

    results = {}
    for name in args.datasets:
        root, jp, has_3d, group_fn = DATASETS[name]
        if not Path(jp).exists():
            print("skip (없음)", jp)
            continue
        data = json.load(open(jp))
        results[name] = {"all": run(model, cfg, evaluator, root, jp, has_3d, args.bs, args.workers)}
        print(name, "all", results[name]["all"])
        groups = defaultdict(list)
        for d in data["data"]:
            groups[group_fn(d)].append(d)
        for g in args.groups:
            if g not in groups:
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({**{k: v for k, v in data.items() if k != "data"}, "data": groups[g]}, f)
            results[name][g] = run(model, cfg, evaluator, root, f.name, has_3d, args.bs, args.workers)
            os.unlink(f.name)
            print(name, g, results[name][g])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(results, indent=2))
    print("saved", out / f"{args.tag}.json")


if __name__ == "__main__":
    main()
