#!/usr/bin/env bash
# 5단계: 고양이·개 합성 데이터셋 만들기 (WSL). 렌더 → ControlNet 생성 → SAM 2 품질 필터
#   bash ~/proj/app/scripts/make_synth.sh [n_cat] [n_dog]
set -euo pipefail
NC=${1:-700}; ND=${2:-500}
OUT="$HOME/datasets/synth_catdog"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
echo "=== render $(date +%T)"
conda activate animer; cd "$HOME/third_party/AniMer"
python "$HOME/proj/app/src/synth_render.py" --n_cat "$NC" --n_dog "$ND" --out "$OUT"
echo "=== generate $(date +%T)"
conda activate gen
python "$HOME/proj/app/src/synth_generate.py" --root "$OUT"
echo "=== filter $(date +%T)"
conda activate sam2; cd "$HOME/third_party/sam2"
python "$HOME/proj/app/src/synth_filter.py" --root "$OUT"
echo "=== done $(date +%T)"
