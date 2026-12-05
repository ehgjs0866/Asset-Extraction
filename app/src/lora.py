"""AniMer ViT-H backbone용 LoRA (외부 의존성 없음).

각 Transformer 블록의 attn.qkv, attn.proj (선택: mlp.fc1, fc2)에 저랭크 어댑터를 붙인다.
기본 가중치는 얼리고 어댑터(+ 선택적으로 SMAL head)만 학습한다.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # B=0 → 시작 시 원래 모델과 동일
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def inject_lora(model, r=8, alpha=16.0, targets=("attn.qkv", "attn.proj"), dropout=0.0, last_n=0):
    """model.backbone.blocks[*]의 대상 Linear를 LoRALinear로 교체. last_n>0이면 마지막 n개 블록만."""
    names = []
    blocks = list(model.backbone.blocks)
    start = len(blocks) - last_n if last_n else 0
    for i, blk in enumerate(blocks):
        if i < start:
            continue
        for t in targets:
            parent_name, attr = t.rsplit(".", 1)
            parent = blk.get_submodule(parent_name)
            lin = getattr(parent, attr)
            if isinstance(lin, nn.Linear):
                setattr(parent, attr, LoRALinear(lin, r, alpha, dropout).to(lin.weight.device))
                names.append(f"backbone.blocks.{i}.{t}")
    return names


def lora_state_dict(model, include_head=False):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    if include_head:
        sd.update({k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith("smal_head.")})
    return sd


def load_lora(model, path):
    """저장된 LoRA 파일(메타 포함)을 읽어 어댑터를 붙이고 가중치를 넣는다."""
    blob = torch.load(path, map_location="cpu")
    meta = blob["meta"]
    inject_lora(model, r=meta["r"], alpha=meta["alpha"], targets=tuple(meta["targets"]), last_n=meta.get("last_n", 0))
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    assert not unexpected, unexpected
    return meta
