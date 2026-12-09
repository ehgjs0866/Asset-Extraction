# Asset-Extraction

영상 속 사족보행 동물(개, 고양이, 말 등)의 움직임을 추출해 게임/애니메이션에 재사용할 수 있는 3D 애니메이션 에셋(GLB, BVH)으로 만드는 파이프라인.

```
영상 → 프레임 → detectron2 첫 박스 → SAM 2 추적 → AniMer(SMAL) 프레임별 3D 복원 → 시간축 스무딩 → GLB / BVH
```

사용 모델
- [SAM 2](https://github.com/facebookresearch/sam2) (sam2.1_hiera_large): 클래스 무관 영상 추적
- [AniMer](https://github.com/luoxue-star/AniMer) ([논문](https://arxiv.org/abs/2412.00837)): 동물 포즈·체형 추정 (SMAL)
- detectron2 Faster R-CNN (COCO): 첫 프레임 동물 박스

## 환경 (WSL2 Ubuntu 22.04, NVIDIA GPU)

1. 체크포인트 준비 (용량 문제로 저장소에 없음)
   - AniMer 체크포인트 폴더 → `app/Model/AniMer/AniMer/` (`checkpoints/checkpoint.ckpt`, `.hydra/config.yaml`)
   - (학습 시) AniMer backbone → `app/Model/AniMer/train/backbone.pth`
   - SAM 2.1 → `app/Model/sam2.1_hiera_large.pt`, `sam2.1_hiera_small.pt`
   - 받는 곳은 각 레포 README 참고
2. 설치 스크립트 (CUDA 12.4 toolkit, Miniforge, `animer`/`sam2` conda env, 레포 클론, 체크포인트 링크, AniMer 예제 데모)
   ```bash
   ln -sfn "/mnt/c/<이 저장소 경로>" ~/proj
   bash ~/proj/app/scripts/wsl_setup.sh            # 전체
   bash ~/proj/app/scripts/wsl_setup.sh animer test # 일부 단계만
   ```
   `~/proj` 링크가 저장소를 가리키면 그대로 동작한다 (다른 위치면 `PROJ=<경로> bash ...`).

## 실행

### 한 줄로 전체 실행 (추천)
```bash
bash ~/proj/app/scripts/run_video.sh <영상.mp4> <이름>
```
프레임 추출 → 검출 → SAM 2 추적 → AniMer(기본 + fine-tuned LoRA) → 실루엣 IoU 지표 → 에셋(제자리 + 이동 궤적·발 고정) → 데모 클립.
fine-tuned LoRA 가중치는 저장소에 포함돼 있다: `app/Model/lora/run2_lr2e-5/lora_last.pt` (7.9MB, 설정은 같은 폴더 `args.json`).
결과: `app/output/baseline/<이름>/` (`asset/*_loco.glb` = 이동·발 고정 에셋, `demo_run2_lr2e-5.mp4`)

### 단계별 실행

1. 영상을 `app/data/videos/<이름>.mp4`에 두고 프레임 추출
   ```bash
   mkdir -p ~/proj/app/data/frames/<이름>
   ffmpeg -i ~/proj/app/data/videos/<이름>.mp4 -vf "scale='if(gt(iw,ih),1280,-2)':'if(gt(iw,ih),-2,1280)'" \
     -q:v 2 -start_number 0 ~/proj/app/data/frames/<이름>/%05d.jpg
   ```
2. 추적 + 3D 복원
   ```bash
   bash ~/proj/app/scripts/run_baseline.sh <이름>
   ```
   → `app/output/baseline/<이름>/` : `track_overlay.mp4`(마스크), `baseline_overlay.mp4`(메시), `baseline.npz`(SMAL 파라미터)
3. 에셋 내보내기
   ```bash
   conda activate animer && cd ~/third_party/AniMer
   python ~/proj/app/src/export_asset.py --out ~/proj/app/output/baseline/<이름> --tag baseline --sigma 1.5
   ```
   → `asset/baseline_s1.5.glb` (메시 + 스켈레톤 + 애니메이션, Blender·three.js(브라우저)에서 재생 가능), `.bvh`
4. 브라우저에서 바로 확인 (Blender 없이): 프로젝트 루트에서 `python -m http.server 8000` 후
   `http://localhost:8000/app/tools/glb_viewer.html?src=../output/baseline/<이름>/asset/baseline_s1.5.glb` 를 열거나, 뷰어에 GLB를 끌어다 놓는다.
5. Blender 데모 (Windows, Blender 5.x): GLB·BVH 가져오기 + BVH 모션을 다른 체형에 리타겟팅해 렌더
   ```powershell
   & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python app/tools/blender_retarget_demo.py -- --src app/output/baseline/<이름>/asset/baseline_s1.5 --body <다른 체형>.glb --out app/output/baseline/<이름>/blender --check
   ```
   → `retarget_demo.blend`(Blender에서 열기), `frames/*.png`
6. 실제 영상 정량 비교 (정답 라벨 없음): 메시 실루엣과 SAM 2 마스크의 IoU, 떨림
   ```bash
   python ~/proj/app/src/video_metric.py --out ~/proj/app/output/baseline/<이름> --tags baseline run2_lr2e-5
   ```

## 데이터셋

직접 만든 고양이·개 합성 데이터셋 (1,177장, 정답 SMAL 3D 라벨 포함): [synth_catdog_v1.zip (Google Drive)](https://drive.google.com/file/d/1ZlbnNTgiH0PU6TvgkYGscS0NrnGp5_HM/view?usp=drive_link)
`~/datasets/`에 압축을 풀면 `synth_catdog/`가 된다. 만드는 방법은 `app/scripts/make_synth.sh`, 압축 안의 `README.txt` 참고.

## 평가

```bash
conda activate animer && cd ~/third_party/AniMer
python ~/proj/app/src/eval_animer.py --tag baseline
```
CtrlAni3D test(3D: PA-MPJPE, PA-MPVPE / 2D: PCK, AUC), Animal Kingdom test(2D)를 종별로 집계한다. 데이터셋은 `~/datasets/`에 압축 해제.

## 폴더

| 경로 | 내용 |
|---|---|
| `app/src/` | 파이프라인 코드 |
| `app/scripts/` | 설치·실행 스크립트 |
| `app/data/` | 영상, 프레임, 데이터셋 (git 제외) |
| `app/Model/` | 체크포인트 (git 제외, 단 최종 LoRA `lora/run2_lr2e-5/lora_last.pt`는 포함) |
| `app/tools/` | GLB 브라우저 뷰어, Blender 데모 스크립트 |
| `app/output/` | 실행 결과 (git 제외, 직접 실행해 생성) |
