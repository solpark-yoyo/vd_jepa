# B9 머리말·TODO_CRITERION 수정 (대기 중; 2026-11-17)

- 이유: 사용자 규칙 (2026-11-17) — B 가설 (LoRA loss) 은 SOTA baseline VideoREPA 를 eval 에서 정량으로 이겨야 함. base·baseline 대비는 2 차 줄.
  `utils_local/physical_aware/b9_table.py` 는 이미 `--verdict_ref` (기본 videorepa)·`--verdict_arms`·`--refs videorepa,base,baseline` 기본으로 바뀜.
- 대기 이유: vjs_loss_beats_videorepa.sh (online) 가 돌고 있어 그 실행이 끝난 뒤에만 고침 (bash 가 파일을 이어 읽음).
- 적용 대상: `shells/online/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh`, `shells/offline/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh`, `shells/others/physical_aware/lora_loss_arms_body.sh`.
- 적용 뒤: `bash -n` 세 파일, `DRY_RUN=1 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh`, `DRY_RUN=1 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh`.

## 1. vjs_loss_beats_videorepa.sh (online·offline 둘 다; 두 파일에서 아래 줄은 같음)

### 1a. 목적 줄 끝 (6 행)
old:
```
VideoPhy SA·PC, VideoPhy-2, 정확 VJS, 움직임 (u_mag) 을 arm 표로 + base·baseline 대비 짝 검정.
```
new:
```
VideoPhy SA·PC, VideoPhy-2, 정확 VJS, 움직임 (u_mag) 을 arm 표로 + videorepa (판정 기준)·base·baseline 대비 짝 검정.
```

### 1b. 판정 기준 (7–8 행)
old:
```
# 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 검정 p<0.05) 이고 SA 원점수 짝 차이 평균 ≥ 0,
#           u_mag 회귀 보정 PC 효과 > 0 (u_mag 양쪽 유효한 짝만). 통계는 PC·SA 둘 다 유효한 공통 짝 (교집합) 에서; 그 짝 < 6 이거나 회귀 보정 불가 (u_mag 유효 짝 < 6 등) 면 판단 불가 (결측은 0 이 아님).
```
new:
```
# 판정 기준 (사용자 규칙 2026-11-17: SOTA baseline VideoREPA 를 이겨야 함): VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 마다
#           arm − videorepa 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 검정 p<0.05) 이고 SA 원점수 짝 차이 평균 ≥ 0,
#           u_mag 회귀 보정 PC 효과 > 0 (u_mag 양쪽 유효한 짝만). 통계는 PC·SA 둘 다 유효한 공통 짝 (교집합) 에서; 그 짝 < 6 이거나 회귀 보정 불가 (u_mag 유효 짝 < 6 등) 면 판단 불가 (결측은 0 이 아님).
#           전체 예 = 그중 하나라도 예 (예 없고 판단 불가 있으면 판단 불가). − base·− baseline 판정과 VideoPhy-2·LPMC·PGML·CLIP 짝 차이는 2 차 줄 (판정 밖).
```

### 1c. TODO_CRITERION (19 행)
old:
```
TODO_CRITERION="예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 판단 불가)"
```
new:
```
TODO_CRITERION="예 = VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 arm − videorepa (SOTA baseline VideoREPA, 같은 data·step·seed·평가) 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 그 arm 판단 불가); − base·− baseline 은 2 차 줄"
```

## 2. lora_loss_arms_body.sh (shells/others/physical_aware/lora_loss_arms_body.sh; 몸통)

### 2a. 머리말 10–11 행
old:
```
#   ⑦ arm 표 (b9_table: base·baseline 대비 짝 검정 + u_mag 보정 줄)
#   판정 (b9_table verdict, 정의는 b9_table.DEFINITION): VideoPhy SA·PC 짝 검정·판정 = video 별 원점수 (0–1) 짝 차이, 요약 = 원점수 평균 + ≥0.5 비율.
```
new:
```
#   ⑦ arm 표 (b9_table: videorepa·base·baseline 대비 짝 검정 + u_mag 보정 줄)
#   판정 (b9_table verdict, 정의는 b9_table.DEFINITION): 기준 arm = videorepa (사용자 규칙 2026-11-17), VJS loss arm 중 하나라도 이기면 예.
#     VideoPhy SA·PC 짝 검정·판정 = video 별 원점수 (0–1) 짝 차이, 요약 = 원점수 평균 + ≥0.5 비율. − base·− baseline 은 2 차 줄.
```

### 2b. 표 단계 (206 행)
old:
```
    --refs base,baseline --metrics_name "${MET_NAME}" --jepa_sign "${B9_VJS_SIGN}" --proxy_arm "${B9_PROXY_ARM}" --min_pairs "${B9_MIN_PAIRS:-6}" || die "arm 표 실패"
```
new:
```
    --refs videorepa,base,baseline --verdict_ref videorepa --metrics_name "${MET_NAME}" --jepa_sign "${B9_VJS_SIGN}" --proxy_arm "${B9_PROXY_ARM}" --min_pairs "${B9_MIN_PAIRS:-6}" || die "arm 표 실패"
```

### 2c. [Done] 판정 문장 (216 행; "− base" 가 박혀 있어 새 판정과 이름이 어긋남)
old:
```
print(d["verdict"], f"{d.get('arm')} − base (PC·SA 공통 짝 {d.get('n_joint')}; PC 짝 {d.get('n_pc')}, SA 짝 {d.get('n_sa')}): PC 원점수 차 {f(d.get('pc_mean_diff'))} (p {f(d.get('pc_sign_p'))}, "
```
new:
```
print(d["verdict"], f"이긴 arm {d.get('winning_arms')} / 판정 arm {d.get('judged_arms')} | 대표 {d.get('arm')} − {d.get('ref')} (PC·SA 공통 짝 {d.get('n_joint')}; PC 짝 {d.get('n_pc')}, SA 짝 {d.get('n_sa')}): PC 원점수 차 {f(d.get('pc_mean_diff'))} (p {f(d.get('pc_sign_p'))}, "
```
