#!/bin/bash
# B9: B9 평가 순서 바꾸기
# B9 eval 순서 바꾸기 (사용자 승인 2026-11-17): 판정 지표 (VideoPhy·VideoPhy-2·PGML) 를 7 arm 먼저, 정확 VJS 는 뒤에 (vjs_loss_beats_videorepa.sh 재실행이 이어서).
# lora_loss_arms_body.sh 와 같은 모듈·인자. 끝난 단위는 각 모듈의 이어 하기로 건너뜀.
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)}"; cd "$ROOT" || exit 1
[ "${DRY_RUN:-0}" = 1 ] && { echo "[adhoc] $(basename "${BASH_SOURCE[0]}"): DRY_RUN=1 — 한 번 쓴 평가 shell 이라 명령 목록을 따로 내지 않고 아무것도 실행하지 않음"; exit 0; }
PY=$HOME/anaconda3/envs/vd/bin/python
C=$(ls -d workdir/online/physical_aware/B9/gen256x448x17_nfe20_eval8x2_train256x448x17_clips8_steps40_seed0_h2fa6ab7c)
R=$C/results; E=$C/eval; Rec=$C/record
VP1=ckpt/original_ckpt/evaluator/phyeval/videocon_physics; VP2=ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto
CLIP=ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32; MET=pgml_clip-vit-base-patch32_hed3b67cc
L=$HOME/tmp/gpu4090.lock
for arm in baseline base videorepa aprx_vjs_loss vjs_rw vjs_rw_contrastive vjs_draft; do
  for b in videophy videophy2; do ck=$VP1; [ $b = videophy2 ] && ck=$VP2
    flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physbench.videophy_eval --bench $b --videos $R/$arm --captions $Rec/$arm/captions.csv \
      --ckpt $ck --eval_dir $E/$arm --record_dir $Rec/$arm/videophy --batch_size 4 || { echo "FAIL $b $arm"; exit 1; }
  done
  flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physical_aware.b5_metrics --gen_dir $Rec/$arm/gen --out $E/$arm/$MET/metrics.jsonl \
      --max_frames 17 --clip_model $CLIP --batch_size 4 || { echo "FAIL metrics $arm"; exit 1; }
  echo "DONE $arm"
done
echo ALLDONE
