#!/bin/bash
# B8_ref: B8_ref 몸통
# VideoREPA 공개 reference 영상 (VideoPhy 344) 을 우리 평가기로 채점 → 논문 수치 재현 확인. 이어 하기는 videophy_eval 이 담당.
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="${ROOT:-$(cd "$(dirname "$0")/../../../.." && pwd -P)}"; cd "$ROOT" || exit 1
PY=$HOME/anaconda3/envs/vd/bin/python; BATCH=${BATCH:-8}; A=examples/assets/videorepa_reference; W=workdir/_analysis/physical_aware/B8_ref
VP1=ckpt/original_ckpt/evaluator/phyeval/videocon_physics; L=$HOME/tmp/gpu4090.lock
RUN() { echo "+ $*"; [ "${DRY_RUN:-0}" = 1 ] || "$@"; }
for f in VideoREPA_5B CogVideoX_5B VideoREPA_2B CogVideoX_2B; do
  RUN flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physbench.videophy_eval --bench videophy --videos $A/$f/videophy --captions $A/captions_videophy.csv \
    --ckpt $VP1 --eval_dir $W/eval/$f --record_dir $W/record/$f/videophy --batch_size $BATCH || { echo "FAIL $f"; exit 1; }
  echo "DONE $f"
done; echo ALLDONE
