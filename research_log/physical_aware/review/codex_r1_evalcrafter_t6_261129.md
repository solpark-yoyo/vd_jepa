- `utils_local/physbench/evalcrafter_t6.py:117` — **MAJOR**: 공식 `pytorch_gan_metrics`가 있는 `EvalCrafter/metrics`를 import 경로에 추가하지 않아 기본 실행에서 실패하거나 다른 설치본을 읽을 수 있습니다. 수정: 공식 `metrics` 경로를 명시해 해당 패키지를 가져오세요.
- `utils_local/physbench/evalcrafter_t6.py:214` — **MAJOR**: 영상 SHA만으로 재개하므로 caption, `--sd_seed`, CLIP 모델이나 평가 설정이 바뀌어도 이전 `sd_score`를 재사용합니다. 수정: 지표별 입력·모델·설정 지문을 저장하고 변경 시 해당 캐시를 무효화하세요.
- `utils_local/physbench/evalcrafter_t6.py:100` — **MAJOR**: DOVER의 NumPy 프레임 샘플링과 PyTorch 공간 crop에 seed를 고정하지 않아 실행과 재개 순서에 따라 VQA 및 arm 비교가 달라집니다. 수정: 평가 seed와 영상 식별자로 영상마다 RNG를 고정하세요.
- `utils_local/physbench/evalcrafter_t6.py:215` — **MAJOR**: `NaN`과 `inf`도 숫자로 인정해 재계산을 건너뛰고 비유한 값을 요약 JSON에 쓸 수 있습니다. 수정: 저장·재개·집계 시 모든 점수와 확률에 `isfinite`를 검사하세요.
- `utils_local/physical_aware/pgml_repro.py:236` — **MAJOR**: Table 6 결과를 영상 수만으로 검증하므로 영상이나 prompt가 바뀌어도 개수가 같으면 이전 점수를 현재 표와 판정에 포함합니다. 수정: EC 요약의 영상·caption 식별자와 해시를 현재 평가 입력과 대조하세요.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:96` — **MAJOR**: 새 실험에서 `EVALS=ec`를 선택해도 기본 `table` 단계가 PhyGenBench 결과를 요구해 EC 평가 후 실패합니다. 수정: 선택한 `EVALS`를 표 생성에 전달하고 EC 단독 집계를 지원하세요.
- `utils_local/physbench/evalcrafter_t6.py:245` — **MAJOR**: captions CSV의 `video`가 절대 경로나 `../`를 포함하면 IS 확률 파일이 `record_dir/is_probs` 밖에 기록될 수 있습니다. 수정: `video`를 단일 파일명으로 검증하고 저장 경로가 `is_probs` 내부인지 확인하세요.
- `utils_local/physbench/evalcrafter_t6.py:264` — **MINOR**: 공식 구현은 `torch.std`를 쓰지만 여기서는 `np.std`를 써서 기본 10개 split의 `IS_std`가 약 5.1% 작습니다. 수정: 공식 PyTorch 계산 경로를 사용하세요.
- `utils_local/physbench/evalcrafter_t6.py:173` — **MINOR**: 새 SDXL 이미지를 PNG로 저장 후 다시 읽어 양자화하지만 공식 코드는 최초 계산에 저장 전 float 텐서를 사용합니다. 수정: 새 이미지는 저장 전 텐서로 계산하고 캐시 재사용 시 차이를 명시하세요.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:40` — **MINOR**: `TAG=..`을 허용해 결과와 기록이 해당 실험 디렉터리의 부모에 쓰일 수 있습니다. 수정: `.`과 `..` 등 경로 이동 이름을 거부하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 3 MINOR)