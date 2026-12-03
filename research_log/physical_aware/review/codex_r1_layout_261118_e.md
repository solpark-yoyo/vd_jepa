- **MAJOR** — [shells/online/physical_aware/run_B18.sh.new_layout:101](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B18.sh.new_layout:101): `CJT`·`CJS`가 결과 경로에서 빠져 다른 학습이 기존 `train_settings.txt`·loss 기록을 덮어쓰고, 생성 단계에서야 조건 불일치로 중단됩니다. **수정:** `jT`·`js`를 경로에 포함하고 기존 학습 설정과의 불일치는 쓰기 전에 차단하세요.

- **MAJOR** — [research_log/physical_aware/patches_261118/APPLY.md:13](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/patches_261118/APPLY.md:13): ROOT에서 `cp -p run_B18.sh …`는 원본을 찾지 못하므로, 이어서 `mv`하면 백업 없이 기존 shell을 덮어씁니다. **수정:** 백업 원본을 `shells/online/physical_aware/run_B18.sh`로 지정하고 백업 성공 시에만 `mv`하세요.

- **MAJOR** — [research_log/physical_aware/patches_261118/APPLY.md:8](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/patches_261118/APPLY.md:8): 안내된 이전 스크립트의 `plan_b18`은 `B18_cond.txt`를 먼저 이동한 뒤 원래 경로에서 복사하여 `FileNotFoundError`로 이전을 중단합니다. **수정:** arm별 `gen_cond.txt` 복사를 원본 이동보다 먼저 수행하도록 이전 스크립트를 고치세요.

- **MAJOR** — [shells/online/physical_aware/run_B18.sh.new_layout:174](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B18.sh.new_layout:174): 학습 `--out`이 `ckpt/lora_ckpt/`여서 `resume.pt`, `clean_feats.pt`, `conf.json`, LoRA를 요청한 결과 저장 경계인 `workdir/` 밖에 기록합니다. **수정:** 새 학습 산출물은 `workdir/`에 저장하고 기존 checkpoint는 읽기 전용으로 재사용하세요.

- **MINOR** — [research_log/physical_aware/patches_261118/APPLY.md:5](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/patches_261118/APPLY.md:5): 종료 확인 정규식은 상대 경로만 검사하므로 `DETACH=1`이 실행한 `bash "${SELF}"` 절대 경로 프로세스를 놓칩니다. **수정:** 절대·상대 경로 실행과 자식 Python 프로세스를 모두 검사하세요.

- **MINOR** — [research_log/physical_aware/patches_261118/APPLY.md:14](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/patches_261118/APPLY.md:14): 이전 직후에는 split이 `split_legacy`에만 있고 `DRY_RUN`은 새 split을 생성하지 않아 `split=none`으로 계산되므로, 안내한 기존 LoRA hash·probe TAG 확인이 실패합니다. **수정:** 이전 단계에서 기존 split을 각 arm의 `record/split/`에도 복사한 뒤 확인하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 2 MINOR)