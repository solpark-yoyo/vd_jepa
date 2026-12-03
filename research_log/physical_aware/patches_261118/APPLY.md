# B18 새 workdir 규칙 적용 (2026-11-18, B18 끝난 뒤에만)

돌고 있는 `vjs_infonce_lora_improves_phys.sh`·그 python 은 고치지 않는다. 아래 순서로, B18 이 끝난 뒤 적용.

1. B18 이 끝났는지: 아래 명령의 출력이 비어야 함 (상대·절대 경로의 `vjs_infonce_lora_improves_phys.sh` 와 자식 python 을 모두 봄).
   `ps -eo args | grep -E 'run_B18\.sh|utils_local\.physical_aware\.(b18_train|b17_probe)|utils_local\.jepa_reward\.gen|utils_local\.physbench\.videophy_eval' | grep -v grep`
2. b18_report patch (표 행 = `"이름=<method 폴더>@<평가 설정>"` 도 받음; 옛 `"이름=<eval 폴더>"` 도 그대로 됨):
   `cd ROOT && patch -p1 --dry-run < research_log/physical_aware/patches_261118/b18_report.patch && patch -p1 < research_log/physical_aware/patches_261118/b18_report.patch`
3. workdir 옮기기 (`migrate_workdir_261118.sh`, owner 확인 뒤). B18 옛 결과가 새 자리로 가야 resume 됨:
   - `record/vjs_infonce*/<hp>/{gen,captions.csv,videophy}` → `<arm 폴더>/record/vp10_seed42_256x448x17/`, `train/*` → `<arm 폴더>/record/train/`, `train_settings.txt` → `<arm 폴더>/record/train/`
   - `record/B18_cond.txt` → arm 마다 `<arm 폴더>/record/vp10_seed42_256x448x17/gen_cond.txt` (같은 내용)
   - arm 의 옛 split (`record/split/…/split_{vjs,temporal}.csv`) → 옮기기 script 가 `<arm 폴더>/record/split/` 에 복사. 그래서 옮긴 직후의 DRY_RUN 에서도 split hash 가 옛 값과 같아 5 번 확인이 맞음
   - `record/probe/<TAG>/` → `workdir/<ckpt>/_tables/physical_aware/b17_probe/vp10_seed42_256x448x17/B18/<TAG>/record/`
   - B2c `record/prompts_vp10.txt` → `workdir/<ckpt>/_tables/physical_aware/videophy/vp10_seed42_256x448x17/B2c/record/`, B9 clips8 `record/rw/` → `workdir/<ckpt>/_data/physical_aware/rw/res=256x448x17_clips=8_jT=8_js=2/`
4. shell 바꾸기 (git 이 없으므로 옛 판을 먼저 보관, 보관에 성공했을 때만 바꿈; ROOT 에서):
   `cp -p shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh research_log/physical_aware/patches_261118/run_B18.sh.old_layout && mv shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh`
5. 읽기만 하는 확인 (GPU·쓰기 없음): `DRY_RUN=1 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh` → arm LoRA 줄이 옛 `…_t44234404`·`…_t6ecd30ce` (wd_lora_reuse) 인지, probe TAG 가 옛 `…_he7e98e5f` 인지.
   이어서 끝난 단위가 새 자리에 다 있는지 본다. 아래가 `OK` 2 줄이 아니면 실제 실행을 하지 않는다 (그대로 돌리면 학습·생성·평가가 GPU 에서 다시 시작됨):
   ```bash
   W=workdir/Wan2.2-TI2V-5B-Diffusers; S=vp10_seed42_256x448x17; K=res=256x448x17/clips=8/steps=40/lr=1e-4/rank=16/lam=0.1/neg=0.1/batch=4/nneg=1/K=1/tau=0.1/seed=0
   for m in vjs_infonce vjs_infonce_temporal; do M=$W/$m/$K; n=$(ls $M/results/$S/*.mp4 2>/dev/null | wc -l)
     [[ $n == 10 && -f $M/record/train/train_settings.txt && -f $M/record/split/split_$([[ $m == *temporal ]] && echo temporal || echo vjs).csv && -f $M/record/$S/gen_cond.txt \
        && -f $M/eval/physical_aware/videophy/$S/videophy.json && -f $M/eval/physical_aware/videophy2/$S/videophy2.json ]] && echo "OK $m" || echo "모자람 $m (mp4 $n)"; done
   ```
6. Codex 리뷰 2 round (새 shell + patch 적용된 b18_report.py). GPU 를 쓰는 실행보다 먼저 끝낸다.
7. 5·6 번이 통과한 뒤에만 같은 명령을 DRY_RUN 없이 실행 → 학습·생성·VideoPhy·probe 모두 건너뛰고 표만 다시 써야 함 (resume 확인).

참고 (Codex r1 지적 중 반영하지 않은 것): 학습 `--out` 을 workdir 로 옮기라는 지적. LoRA·`resume.pt` 는 owner 의 ckpt 경로 규칙대로 `ckpt/lora_ckpt/` 에 둔다.
