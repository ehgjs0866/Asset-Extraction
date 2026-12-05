"""5단계-4: 학습용 혼합 json 만들기.

직접 만든 고양이·개 합성셋(train) + CtrlAni3D 일부(replay, 기존 성능 망각 방지).
경로는 절대경로로 바꿔 TrainDataset의 root와 무관하게 읽히게 한다 (os.path.join이 절대경로를 우선).

사용: python make_mix.py --replay 1000 --out ~/datasets/mix/train.json
"""
import argparse
import json
import random
from pathlib import Path

DS = Path.home() / "datasets"


def absolutize(entries, root):
    out = []
    for e in entries:
        e = dict(e)
        for k in ("img_path", "mask_path"):
            e[k] = str(root / e[k])
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=1000)
    ap.add_argument("--replay_species", nargs="+", default=["cat", "dog", "wolf", "lion", "tiger", "cheetah", "horse"])
    ap.add_argument("--synth_repeat", type=int, default=1, help="합성셋을 몇 번 반복해 넣을지 (비중 조절)")
    ap.add_argument("--out", default=str(DS / "mix/train.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    synth = json.load(open(DS / "synth_catdog/train.json"))
    ctrl = json.load(open(DS / "control_animal3dlatest/train.json"))
    pool = [e for e in ctrl["data"] if e["img_path"].split("/")[2] in args.replay_species]
    rnd.shuffle(pool)
    data = absolutize(synth["data"], DS / "synth_catdog") * args.synth_repeat + \
        absolutize(pool[: args.replay], DS / "control_animal3dlatest")
    rnd.shuffle(data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"data": data, "flength": ctrl["flength"], "supercategories": ctrl["supercategories"]}))
    print(f"synth {len(synth['data'])}x{args.synth_repeat} + replay {min(args.replay, len(pool))} = {len(data)} → {out}")


if __name__ == "__main__":
    main()
