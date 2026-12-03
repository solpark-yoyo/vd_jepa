- **MAJOR** — [shells/others/physical_aware/B9.sh:50](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B9.sh:50): 서로 다른 `CLIPS` 실행이 같은 `manifest.json`을 덮어써, 단계 사이에 다른 실행이 끼면 잘못된 clip 집합으로 학습합니다. **수정:** 입력 지문·clip 수별 캐시를 `workdir/` 아래 분리하세요.

- **MAJOR** — [shells/others/physical_aware/_b9_dirs.sh:45](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_b9_dirs.sh:45): 같은 경로의 학습 영상을 교체해도 RW 캐시가 유지되고, `measure`가 영상 ID만으로 완료 처리하여 이전 VJS를 재사용합니다. **수정:** RW 캐시와 완료 검사에 원본 영상 지문을 포함하세요.

- **MAJOR** — [shells/others/physical_aware/B9.sh:200](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B9.sh:200): `B9_SKIP_TABLE=1`에서 `B9_VJS_SIGN/P/Q`를 바꾸면 같은 method 폴더의 학습 기록을 덮어쓴 뒤 생성 조건 검사에서 중단되어, 기존 영상과 새 학습 기록이 섞입니다. **수정:** 학습·기록 쓰기 전에 기존 method 설정을 검사하거나 해당 설정별 폴더를 분리하세요.

- **MAJOR** — [utils_local/physical_aware/b9_table.py:104](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b9_table.py:104): arm 간 VideoPhy 평가기 지문을 비교하지 않아 서로 다른 평가기로 산출한 SA·PC도 같은 기준의 점수로 판정합니다. **수정:** 각 arm의 `videophy*_fingerprint.json`에 있는 평가기 지문 일치를 검증하세요.

- **MAJOR** — [shells/others/physical_aware/_front_wan.sh:33](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_front_wan.sh:33): `DETACH=1` 재실행이 `_cfg.sh`에서 export한 일반 변수를 사용자 입력으로 다시 해석하여 기본 `T/STEPS/BATCH`가 `17/40/1 → 8/2/2`로 바뀝니다. **수정:** 설정 로드 전에 detach하거나 최초 입력만 보존하여 재실행에 전달하세요.

- **MAJOR** — [shells/others/physical_aware/_front_wan.sh:99](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_front_wan.sh:99): InfoNCE 분기는 `GEN_H/GEN_W/GEN_T`를 무시하고 학습 해상도로 생성하여 요청한 평가 조건과 달라집니다. **수정:** 생성 크기를 B18 생성 명령과 `SETTING`에 전달하거나 미지원 입력을 명시적으로 거부하세요.

- **MAJOR** — [shells/others/physical_aware/_front_wan.sh:97](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_front_wan.sh:97): offline InfoNCE는 `jT=8_js=2` 캐시를 찾지만 기본 offline B9는 `jT=16_js=6`을 생성하므로 선행 B9를 완료해도 실행되지 않습니다. **수정:** RW 캐시 생성·참조·split 검증의 창 설정을 통일하세요.

- **MAJOR** — [shells/others/physical_aware/B9.sh:156](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B9.sh:156): `baseline`만 실행해도 학습 latent를 준비하므로 학습 데이터가 없으면 생성·평가까지 실패합니다. **수정:** 학습 arm이 있을 때만 `aux_data`를 실행하세요.

- **MAJOR** — [shells/others/physical_aware/B13.sh:125](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B13.sh:125): 기본 online B9는 CLIP L/14 지표를 쓰지만 B13은 B/32 지표 파일을 찾아, B9가 완료되어도 표가 계속 보류됩니다. **수정:** B9·B13의 CLIP 설정과 지표 파일명을 통일하세요.

- **MINOR** — [shells/others/physical_aware/B9.sh:191](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B9.sh:191): `--log_dir`가 없어 `train_log.csv`와 `loss_curve.*`가 결과용 `workdir/` 밖의 `ckpt/lora_ckpt/`에도 기록됩니다. **수정:** `--log_dir "${TR}"`를 전달하고 이후 로그·곡선 참조도 변경하세요.

- **MINOR** — [shells/others/physical_aware/_front_wan.sh:57](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_front_wan.sh:57): online `_cfg.sh`의 무조건적인 `mkdir -p` 때문에 `DRY_RUN=1`에서도 임시 디렉터리를 생성합니다. **수정:** 해당 디렉터리 생성에도 `DRY_RUN != 1` 조건을 적용하세요.

- **MINOR** — [shells/others/physical_aware/_todo.sh:46](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_todo.sh:46): `cd "${ROOT}"` 이후 상대 경로인 `$0`로 detach하여, 다른 디렉터리에서 상대 경로로 호출하면 재실행 파일을 찾지 못합니다. **수정:** 디렉터리를 바꾸기 전에 실행 파일의 절대 경로를 저장하세요.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 3 MINOR)