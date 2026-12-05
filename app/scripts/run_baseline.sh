#!/usr/bin/env bash
# 3단계: 대표 영상 → SAM 2 추적 → AniMer 기본 모델 출력 저장 (WSL 안에서 실행)
#   bash ~/proj/app/scripts/run_baseline.sh dog_run_01 [horse_trot_01 ...]
set -euo pipefail
P="$HOME/proj"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
NAMES=("$@"); [ ${#NAMES[@]} -eq 0 ] && NAMES=(dog_run_01 horse_trot_01 cat_walk_01)
for n in "${NAMES[@]}"; do
  OUT="$P/app/output/baseline/$n"; FR="$P/app/data/frames/$n"; mkdir -p "$OUT"
  FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$P/app/data/videos/$n.mp4" | python3 -c "import sys;a,b=sys.stdin.read().strip().split('/');print(round(int(a)/int(b),3))")
  echo "=== $n (fps $FPS)"
  conda activate animer
  [ -f "$OUT/prompt.json" ] || (cd "$HOME/third_party/AniMer" && python "$P/app/src/detect_prompt.py" --frames "$FR" --out "$OUT")
  conda activate sam2
  [ -f "$OUT/track.npz" ] || (cd "$HOME/third_party/sam2" && python "$P/app/src/track_sam2.py" --out "$OUT" --fps "$FPS")
  conda activate animer
  (cd "$HOME/third_party/AniMer" && python "$P/app/src/animer_infer.py" --out "$OUT" --tag baseline --fps "$FPS")
  echo "=== $n 완료"
done
