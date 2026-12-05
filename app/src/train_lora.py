"""5~6단계: AniMer LoRA fine-tuning (animer env, AniMer 레포 폴더에서 실행).

AniMer의 TrainDataset/compute_loss를 그대로 쓰고, backbone에는 LoRA만 학습한다.
12GB VRAM 기준: bf16 autocast + (선택) gradient checkpointing + 작은 배치 + 누적.

사용:
  python train_lora.py --train_json ~/datasets/mix/train.json --root ~/datasets/control_animal3dlatest \
      --steps 2000 --bs 8 --accum 2 --out ~/proj/app/Model/lora/run1
  python train_lora.py ... --steps 20 --mem_check   # 메모리만 확인
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from yacs.config import CfgNode as CN

sys.path.insert(0, str(Path(__file__).parent))
from lora import inject_lora, lora_state_dict  # noqa: E402

from amr.datasets.datasets import TrainDataset  # noqa: E402
from amr.models import load_amr  # noqa: E402
from amr.utils import recursive_to  # noqa: E402

AUG = dict(SCALE_FACTOR=0.3, ROT_FACTOR=30, TRANS_FACTOR=0.02, COLOR_SCALE=0.2, ROT_AUG_RATE=0.6,
           TRANS_AUG_RATE=0.5, DO_FLIP=False, FLIP_AUG_RATE=0.0, EXTREME_CROP_AUG_RATE=0.0,
           EXTREME_CROP_AUG_LEVEL=1)  # AniMer default.yaml (extreme crop은 26점 키포인트와 호환 안 됨, errors.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="data/AniMer/checkpoints/checkpoint.ckpt")
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--root", required=True, help="json의 img_path 기준 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-5)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--targets", nargs="+", default=["attn.qkv", "attn.proj"])
    ap.add_argument("--last_n", type=int, default=0, help="마지막 n개 블록에만 LoRA (0=전체)")
    ap.add_argument("--train_head", action="store_true", help="SMAL head도 작은 lr로 학습")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--mem_check", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model, cfg = load_amr(args.checkpoint)
    cfg.defrost()
    cfg.DATASETS = CN({"CONFIG": CN(AUG)})
    cfg.freeze()
    model = model.cuda()
    for p in model.parameters():
        p.requires_grad = False
    names = inject_lora(model, r=args.r, alpha=args.alpha, targets=tuple(args.targets), last_n=args.last_n)
    model.backbone.use_checkpoint = args.grad_ckpt
    params = [{"params": [p for n, p in model.named_parameters() if "lora_" in n], "lr": args.lr}]
    if args.train_head:
        hp = [p for p in model.smal_head.parameters()]
        for p in hp:
            p.requires_grad = True
        params.append({"params": hp, "lr": args.head_lr})
    n_train = sum(p.numel() for g in params for p in g["params"])
    print(f"LoRA layers {len(names)}, trainable params {n_train/1e6:.2f}M")
    model.train()
    # BatchNorm/Dropout 등은 원 모델 통계 유지
    model.backbone.eval()

    ds = TrainDataset(cfg, is_train=True, root_image=args.root, json_file=args.train_json)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=True)
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in params], total_steps=args.steps,
                                                pct_start=0.05)
    meta = {"r": args.r, "alpha": args.alpha, "targets": args.targets, "last_n": args.last_n, "train_head": args.train_head,
            "train_json": args.train_json, "steps": args.steps, "bs": args.bs, "accum": args.accum, "lr": args.lr}
    (out / "args.json").write_text(json.dumps(meta, indent=2))

    log = open(out / "log.jsonl", "a")
    step, it = 0, iter(dl)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    bar = tqdm(total=args.steps)
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        agg = {}
        for _ in range(args.accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)
            batch = recursive_to(batch, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model.forward_step(batch, train=True)
            # 손실은 fp32로 (SMAL/투영 계산 안정성)
            output = {k: (v.float() if torch.is_tensor(v) else
                          ({kk: vv.float() for kk, vv in v.items()} if isinstance(v, dict) else v))
                      for k, v in output.items()}
            loss = model.compute_loss(batch, output, train=True)
            (loss / args.accum).backward()
            for k, v in output["losses"].items():
                agg[k] = agg.get(k, 0.0) + float(v) / args.accum
        torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        step += 1
        bar.update(1)
        if step % 10 == 0 or step == 1:
            rec = {"step": step, **agg, "lr": sched.get_last_lr()[0],
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9, "sec": time.time() - t0}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            bar.set_postfix(loss=f"{agg['loss']:.4f}", mem=f"{rec['mem_gb']:.1f}G")
        if args.mem_check and step >= 20:
            break
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"meta": meta, "state_dict": lora_state_dict(model, args.train_head)}, out / f"lora_{step:06d}.pt")
    torch.save({"meta": meta, "state_dict": lora_state_dict(model, args.train_head)}, out / "lora_last.pt")
    print(f"peak mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB, {(time.time()-t0)/step:.2f} s/step")


if __name__ == "__main__":
    main()
