#!/usr/bin/env bash
# 새 영상 한 개를 처음부터 끝까지: 프레임 추출 → 검출 → SAM 2 추적 → AniMer(기본 + LoRA) → 영상 지표 → 에셋(제자리 + 이동·발 고정) → 데모 클립
# 8단계(다른 영상 일반화)와 사용자 영상(실사용 예시)용. WSL 안에서 실행.
#   bash ~/proj/app/scripts/run_video.sh <영상 경로> <이름> [LoRA .pt]
#   예) bash ~/proj/app/scripts/run_video.sh ~/proj/app/data/videos/my_dog.mp4 my_dog_01
# 출력: ~/proj/app/output/baseline/<이름>/  (30fps 초과 영상은 30fps로 줄임, 긴 변 1280)
set -euo pipefail
VID="$1"; NAME="$2"
P="$HOME/proj"
LORA="${3:-$P/app/Model/lora/run2_lr2e-5/lora_last.pt}"
LTAG="run2_lr2e-5"; [ -n "${3:-}" ] && LTAG="lora"
OUT="$P/app/output/baseline/$NAME"; FR="$P/app/data/frames/$NAME"
mkdir -p "$OUT" "$FR"
source "$HOME/miniforge3/etc/profile.d/conda.sh"

SRC_FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$VID" \
  | python3 -c "import sys;a,b=sys.stdin.read().strip().split('/');print(round(int(a)/int(b),3))")
FPS=$(python3 -c "print(min($SRC_FPS, 30.0))")
echo "=== $NAME: 원본 ${SRC_FPS}fps → ${FPS}fps"
if [ -z "$(ls -A "$FR")" ]; then
  ffmpeg -nostdin -loglevel error -i "$VID" \
    -vf "fps=$FPS,scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'" \
    -q:v 2 -start_number 0 "$FR/%05d.jpg"
fi
echo "    프레임 $(ls "$FR" | wc -l)장"

conda activate animer
[ -f "$OUT/prompt.json" ] || (cd "$HOME/third_party/AniMer" && python "$P/app/src/detect_prompt.py" --frames "$FR" --out "$OUT")
conda activate sam2
[ -f "$OUT/track.npz" ] || (cd "$HOME/third_party/sam2" && python "$P/app/src/track_sam2.py" --out "$OUT" --fps "$FPS")
conda activate animer
cd "$HOME/third_party/AniMer"
[ -f "$OUT/baseline.npz" ] || python "$P/app/src/animer_infer.py" --out "$OUT" --tag baseline --fps "$FPS"
[ -f "$OUT/$LTAG.npz" ] || python "$P/app/src/animer_infer.py" --out "$OUT" --tag "$LTAG" --fps "$FPS" --lora "$LORA"
python "$P/app/src/video_metric.py" --out "$OUT" --tags baseline "$LTAG"
python "$P/app/src/export_asset.py" --out "$OUT" --tag "$LTAG" --sigma 1.5 | tail -1
python "$P/app/src/export_asset.py" --out "$OUT" --tag "$LTAG" --sigma 1.5 --locomotion | tail -1
python "$P/app/src/demo_clip.py" --out "$OUT" --tag "$LTAG"
echo "=== $NAME 완료 → $OUT"
