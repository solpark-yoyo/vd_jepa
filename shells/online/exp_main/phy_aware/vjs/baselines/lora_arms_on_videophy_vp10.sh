#!/bin/bash
# B2c: B2c (B9 arm) VideoPhy vp10 평가
# B2c 작게 + VideoREPA 평가 방법 그대로 (사용자 2026-11-17): VideoPhy 공식 344 중 고르게 10 prompt (34 개마다 1), prompt 당 1 영상 seed 42,
# 기존 B2c LoRA 재사용 (재학습 없음), 공식 videophy·VIDEOPHY2 평가 → SA·PC = 점수 ≥ 0.5 비율. 이어 하기: gen·videophy_eval 각자.
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)}"; cd "$ROOT" || exit 1
[ "${DRY_RUN:-0}" = 1 ] && { echo "[adhoc] $(basename "${BASH_SOURCE[0]}"): DRY_RUN=1 — 한 번 쓴 평가 shell 이라 명령 목록을 따로 내지 않고 아무것도 실행하지 않음"; exit 0; }
PY=$HOME/anaconda3/envs/vd/bin/python; GB=${GEN_BATCH:-2}; VB=${VP_BATCH:-4}; L=$HOME/tmp/gpu4090.lock
D=workdir/online/physical_aware/B2c_vp10; P=$D/record/prompts_vp10.txt; WAN=ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers
O=ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers; VP1=ckpt/original_ckpt/evaluator/phyeval/videocon_physics; VP2=ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto
declare -A LO=([baseline]="" [base]=$O/base/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_tb4265a5c
 [videorepa]=ckpt/lora_ckpt/baselines/videorepa/Wan2.2-TI2V-5B-Diffusers/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_VideoMAEv2_L13_ds1_c0.5_m0.1_tb241f4e9
 [aprx_vjs_loss]=$O/aprx_vjs_loss/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_lamgradnorm0.1_k3_jT8s2_t55719562
 [vjs_rw]=$O/vjs_rw/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_t2700dce1
 [vjs_rw_contrastive]=$O/vjs_rw_contrastive/B9/r16_lr1e-4_bs1_steps40_clips8_256x448x17_b1.0_s1_gall_jT8s2_taf6874bb)
ARMS=(baseline base videorepa aprx_vjs_loss vjs_rw vjs_rw_contrastive)
for a in "${ARMS[@]}"; do G=$D/record/$a/gen; lf=$(ls ${LO[$a]}/seed=0/lora.safetensors 2>/dev/null)
  [ -n "${LO[$a]}" ] && [ -z "$lf" ] && { echo "FAIL no lora $a"; exit 1; }
  flock $L env PYTHONPATH=$ROOT $PY -m utils_local.jepa_reward.gen --ckpt $WAN --prompts $P --limit_prompts 0 --n_seeds 1 --seed0 42 --out $G \
    --H 256 --W 448 --T 17 --nfe 20 --batch_size $GB --rank 16 --cpu_offload 1 ${lf:+--lora $lf} || { echo "FAIL gen $a"; exit 1; }
  $PY -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));w=csv.writer(open(sys.argv[2]+'.tmp','w',newline=''));w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r]" $G/list.csv $D/record/$a/captions.csv && mv $D/record/$a/captions.csv.tmp $D/record/$a/captions.csv || { echo "FAIL captions $a"; exit 1; }
  mkdir -p $D/results/$a && cp -pu $G/videos/*.mp4 $D/results/$a/ || { echo "FAIL copy videos $a"; exit 1; }
  for b in videophy videophy2; do ck=$VP1; [ $b = videophy2 ] && ck=$VP2
    flock $L env PYTHONPATH=$ROOT $PY -m utils_local.physbench.videophy_eval --bench $b --videos $D/results/$a --captions $D/record/$a/captions.csv \
      --ckpt $ck --eval_dir $D/eval/$a --record_dir $D/record/$a/videophy --batch_size $VB || { echo "FAIL $b $a"; exit 1; }
  done; echo "DONE $a"
done; echo ALLDONE
