#!/bin/bash
# B3: B3·B3b·B4 영상 PGML 지표
# B3·B3b·B4 영상에 PGML 지표 (LPMC·translation·CLIP temporal/text, EvalCrafter ViT-B/32). B2c 와 같은 b5_metrics 인자. 이어 하기는 b5_metrics 가 담당.
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)}"; cd "$ROOT" || exit 1
[ "${DRY_RUN:-0}" = 1 ] && { echo "[adhoc] $(basename "${BASH_SOURCE[0]}"): DRY_RUN=1 — 한 번 쓴 평가 shell 이라 명령 목록을 따로 내지 않고 아무것도 실행하지 않음"; exit 0; }
PY=$HOME/anaconda3/envs/vd/bin/python; BATCH=${BATCH:-4}; W=workdir/online/physical_aware
CLIP=ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32; MET=pgml_clip-vit-base-patch32; L=$HOME/tmp/gpu4090.lock
run() { flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physical_aware.b5_metrics --gen_dir $W/$3 --out $W/$1/eval/$2/$MET/metrics.jsonl \
   --max_frames 17 --clip_model $CLIP --batch_size $BATCH || { echo "FAIL $1 $2"; exit 1; }; echo "DONE $1 $2"; }
run B3 base B3/gen_before
for id in B3 B3b B4; do run $id after $id/gen_after; done
echo ALLDONE
