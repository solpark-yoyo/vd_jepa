#!/bin/bash
# B3: B3·B3b·B4 영상 VideoPhy 채점
# B2a·B2b·B2d (B3·B3b·B4) 영상에 VideoPhy SA·PC · VideoPhy-2 직접 계산 (사용자 2026-11-17: VJS 상승은 보조, metric 직접 비교). 끝난 단위는 videophy_eval 이어 하기로 건너뜀.
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)}"; cd "$ROOT" || exit 1
[ "${DRY_RUN:-0}" = 1 ] && { echo "[adhoc] $(basename "${BASH_SOURCE[0]}"): DRY_RUN=1 — 한 번 쓴 평가 shell 이라 명령 목록을 따로 내지 않고 아무것도 실행하지 않음"; exit 0; }
PY=$HOME/anaconda3/envs/vd/bin/python; BATCH=${BATCH:-4}
W=workdir/online/physical_aware
VP1=ckpt/original_ckpt/evaluator/phyeval/videocon_physics; VP2=ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto
L=$HOME/tmp/gpu4090.lock
run() { # $1=id $2=arm $3=video dir
  D=$W/$1; mkdir -p $D/record/$2 || { echo "FAIL mkdir $1 $2"; exit 1; }
  $PY -c "import csv,sys;r=list(csv.DictReader(open('$W/B3/gen_after/list.csv')));w=csv.writer(open('$D/record/$2/captions.csv.tmp','w'));w.writerow(['video','caption']);[w.writerow([x['video'].split('/')[-1],x['prompt']]) for x in r]" && mv $D/record/$2/captions.csv.tmp $D/record/$2/captions.csv || { echo "FAIL captions $1 $2"; exit 1; }
  for b in videophy videophy2; do ck=$VP1; [ $b = videophy2 ] && ck=$VP2
    flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physbench.videophy_eval --bench $b --videos $3 --captions $D/record/$2/captions.csv \
      --ckpt $ck --eval_dir $D/eval/$2 --record_dir $D/record/$2/videophy --batch_size $BATCH || { echo "FAIL $1 $2 $b"; exit 1; }
  done; echo "DONE $1 $2"
}
run B3 base $W/B3/videos_before_lora
for id in B3 B3b B4; do run $id after $W/$id/videos_after_lora; done
echo ALLDONE
