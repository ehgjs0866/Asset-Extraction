#!/usr/bin/env bash
# WSL2(Ubuntu 22.04) 환경 구성 스크립트. 재부팅 후 WSL 안에서 실행한다.
#   bash "/mnt/c/Users/user/OneDrive/바탕 화면/Asset-Extraction/app/scripts/wsl_setup.sh" [단계...]
# 단계: base cuda conda clone animer sam2 gvhmr test  (인자 없으면 gvhmr 제외 전부)
# 계획: .wiki/WSL_setup.md. 큰 파일은 C 드라이브에 두고 링크만 건다.
set -euo pipefail

PROJ="/mnt/c/Users/user/OneDrive/바탕 화면/Asset-Extraction"
TP="$HOME/third_party"
CONDA="$HOME/miniforge3"
LOG="$HOME/wsl_setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "로그: $LOG"

step_base() {
  sudo apt-get update
  sudo apt-get install -y build-essential git wget curl unzip ffmpeg \
    libgl1 libglib2.0-0 libegl1 libgles2 libosmesa6-dev freeglut3-dev ninja-build
  nvidia-smi   # Windows 드라이버가 GPU를 제공하는지 확인. WSL 안에 드라이버는 설치하지 않는다.
}

step_cuda() {
  # pytorch3d, detectron2 빌드에 nvcc가 필요하다. 드라이버가 아닌 toolkit만 설치 (WSL 전용 저장소).
  if [ ! -x /usr/local/cuda-12.4/bin/nvcc ]; then
    cd /tmp
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    sudo apt-get update
    sudo apt-get install -y cuda-toolkit-12-4
  fi
  grep -q cuda-12.4 ~/.bashrc || cat >> ~/.bashrc <<'EOF'
export CUDA_HOME=/usr/local/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
EOF
}

step_conda() {
  # Miniforge (conda-forge 채널). Anaconda 기본 채널의 이용약관 동의 절차가 필요 없다.
  if [ ! -d "$CONDA" ]; then
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
    bash /tmp/mf.sh -b -p "$CONDA"
    "$CONDA/bin/conda" init bash
  fi
}

step_clone() {
  mkdir -p "$TP"
  cd "$TP"
  [ -d sam2 ]   || git clone https://github.com/facebookresearch/sam2.git
  [ -d GVHMR ]  || git clone https://github.com/zju3dv/GVHMR.git
  [ -d AniMer ] || git clone https://github.com/luoxue-star/AniMer.git
}

activate() {
  # shellcheck disable=SC1091
  source "$CONDA/etc/profile.d/conda.sh"
  conda env list | grep -q "^$1 " || conda create -y -n "$1" python=3.10
  conda activate "$1"
}

cuda_env() {
  export CUDA_HOME=/usr/local/cuda-12.4
  export PATH=$CUDA_HOME/bin:$PATH
  export TORCH_CUDA_ARCH_LIST="8.9"   # RTX 4070 SUPER (Ada). 빌드 시간 단축
  export MAX_JOBS=${MAX_JOBS:-8}
}

step_animer() {
  cuda_env
  activate animer
  cd "$TP/AniMer"
  # setup.py가 gitclone.com 미러를 쓴다. 미러가 불안정하므로 github.com으로 바꾼다.
  sed -i 's#git+https://gitclone.com/github.com/#git+https://github.com/#g' setup.py
  # train.sh 오타 (AniMertage2 → AniMerStage2)
  sed -i 's/experiment2=AniMertage2/experiment2=AniMerStage2/' train.sh
  pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
  # 최신 setuptools에는 pkg_resources가 없어 mmcv 1.3.9 빌드가 실패한다 (errors.md 2026-12-05).
  # chumpy는 numpy>=1.24에서 import 오류가 나므로 numpy를 1.23.x로 묶는다.
  printf 'numpy<1.24\nsetuptools<70\n' > /tmp/animer_constraints.txt
  pip install "setuptools<70" wheel "numpy<1.24"
  pip install --no-build-isolation -c /tmp/animer_constraints.txt -e ".[all]"
  pip install --no-build-isolation -c /tmp/animer_constraints.txt "git+https://github.com/facebookresearch/pytorch3d.git"
  # 체크포인트 연결 (복사하지 않음)
  ln -sfn "$PROJ/app/Model/AniMer/AniMer" data/AniMer
  ln -sfn "$PROJ/app/Model/AniMer/train/backbone.pth" data/backbone.pth
  python -c "import torch, pytorch3d, detectron2; print('animer OK', torch.__version__, torch.cuda.is_available())"
}

step_sam2() {
  activate sam2
  cd "$TP/sam2"
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  SAM2_BUILD_CUDA=0 pip install -e ".[notebooks]"
  ln -sfn "$PROJ/app/Model/sam2.1_hiera_large.pt" checkpoints/sam2.1_hiera_large.pt
  ln -sfn "$PROJ/app/Model/sam2.1_hiera_small.pt" checkpoints/sam2.1_hiera_small.pt
  python -c "import torch, sam2; print('sam2 OK', torch.__version__, torch.cuda.is_available())"
}

step_gvhmr() {
  # 축소 범위에서는 선택 사항 (사람 데모).
  activate gvhmr
  cd "$TP/GVHMR"
  pip install -r requirements.txt
  pip install -e .
  C="inputs/checkpoints"; S="$PROJ/app/Model/SMPL_python_v.1.1.0/smpl/models"; I="$PROJ/inputs/checkpoints"
  mkdir -p $C/body_models/smpl $C/body_models/smplx $C/gvhmr $C/hmr2 $C/vitpose $C/yolo $C/dpvo outputs
  ln -sfn "$S/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl" $C/body_models/smpl/SMPL_NEUTRAL.pkl
  ln -sfn "$S/basicmodel_m_lbs_10_207_0_v1.1.0.pkl"       $C/body_models/smpl/SMPL_MALE.pkl
  ln -sfn "$S/basicmodel_f_lbs_10_207_0_v1.1.0.pkl"       $C/body_models/smpl/SMPL_FEMALE.pkl
  for g in NEUTRAL MALE FEMALE; do ln -sfn "$PROJ/app/Model/models/smplx/SMPLX_$g.npz" $C/body_models/smplx/SMPLX_$g.npz; done
  ln -sfn "$I/gvhmr_siga24_release.ckpt"   $C/gvhmr/gvhmr_siga24_release.ckpt
  ln -sfn "$I/epoch=10-step=25000.ckpt"    "$C/hmr2/epoch=10-step=25000.ckpt"
  ln -sfn "$I/vitpose-h-multi-coco.pth"    $C/vitpose/vitpose-h-multi-coco.pth
  ln -sfn "$I/yolov8x.pt"                  $C/yolo/yolov8x.pt
  ln -sfn "$I/dpvo.pth"                    $C/dpvo/dpvo.pth
  python -c "import torch, hmr4d; print('gvhmr OK', torch.__version__, torch.cuda.is_available())"
}

step_test() {
  activate animer
  cd "$TP/AniMer"
  mkdir -p "$PROJ/app/output/smoke_test"
  python demo.py --checkpoint data/AniMer/checkpoints/checkpoint.ckpt \
    --img_folder example_data --out_folder "$PROJ/app/output/smoke_test/animer" --save_mesh
  ls "$PROJ/app/output/smoke_test/animer"
}

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(base cuda conda clone animer sam2 test)
for s in "${STEPS[@]}"; do
  echo "=== [$s] 시작 $(date +%T)"
  "step_$s"
  echo "=== [$s] 완료 $(date +%T)"
done
