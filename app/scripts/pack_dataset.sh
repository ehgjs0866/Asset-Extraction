#!/usr/bin/env bash
# 제출용: 직접 만든 고양이·개 합성 데이터셋을 zip 하나로 묶는다 (WSL).
#   bash ~/proj/app/scripts/pack_dataset.sh  →  ~/proj/app/data/release/synth_catdog_v1.zip
set -euo pipefail
SRC="$HOME/datasets/synth_catdog"
DST="$HOME/proj/app/data/release"
mkdir -p "$DST"
cat > "$SRC/README.txt" <<'TXT'
synth_catdog v1 — Asset-Extraction 프로젝트에서 직접 만든 고양이·개 합성 데이터셋 (2026-12-05)

만든 방법 (코드: app/scripts/make_synth.sh)
  1. SMAL 렌더 (synth_render.py): CtrlAni3D 같은 계열 동물 포즈 + 영상에서 뽑은 포즈에 관절 노이즈, 무작위 카메라.
     지면 평면을 포함한 깊이 맵(cond/)과 동물 마스크(masks/), 정답 3D 라벨이 자동 생성됨.
  2. ControlNet 생성 (synth_generate.py): Stable Diffusion 1.5 + ControlNet depth, 털색×배경×조명 무작위 프롬프트.
  3. SAM 2 품질 필터 (synth_filter.py): 생성 이미지의 SAM 2 마스크와 렌더 마스크 IoU >= 0.75만 통과.
  결과: 1,200장 렌더 → 1,177장 통과 (고양이 684 / 개 493) → train 1,060 / test 117

파일
  images/<종>/NNNNN.png   생성 이미지 512x512
  masks/<종>/NNNNN.png    렌더 마스크
  cond/<종>/NNNNN.png     ControlNet 깊이 조건
  train.json, test.json   라벨 (Animal3D/CtrlAni3D 형식: 카메라 좌표, 초점거리 1000, 주점 = 이미지 중앙,
                          SMAL pose 105(axis-angle) / shape 20 + shape_extra 21 / keypoint_2d·3d 26점 / trans,
                          species, prompt, sam_iou)
  render.json             필터 전 전체 1,200장 라벨
  filter_stats.json, filter_examples.jpg   필터 통계와 통과·탈락 예시

라이선스: SMAL 모델·Stable Diffusion·ControlNet 각 원 라이선스를 따름. 연구·교육용.
TXT
cd "$(dirname "$SRC")"
rm -f "$DST/synth_catdog_v1.zip"
python3 - "$DST/synth_catdog_v1.zip" <<'PY'
import sys, zipfile
from pathlib import Path
items = ["images", "masks", "cond", "train.json", "test.json", "render.json",
         "filter_stats.json", "filter_examples.jpg", "README.txt"]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_STORED) as z:  # PNG라 압축 안 함
    for it in items:
        p = Path("synth_catdog") / it
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            if f.is_file():
                z.write(f, f.as_posix())
PY
ls -la "$DST/synth_catdog_v1.zip"
