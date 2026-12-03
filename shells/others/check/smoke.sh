#!/bin/bash
# =====================================================================================================
# Check: smoke (CPU) — 모든 TODO·milestone shell 을 DRY_RUN 으로, 그리고 단위 시험
#   목적: 자리를 옮기거나 code 를 고친 뒤 shell 이 끝까지 명령을 조립하는지, 시험이 통과하는지 (GPU·가중치 불필요)
#   Run:     bash shells/others/check/smoke.sh          (PYTEST=0 이면 시험은 건너뜀)
#   판정:    run_B1–B4 (online·offline 은 B5 까지) DRY_RUN exit ∈ {0, 3, 4, 5} (3 선행 없음, 4 구현 없음, 5 선행 판정 아니오), run_M0–M3 DRY_RUN exit 0, pytest exit 0
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
rc=0
for t in full_vjs_measurable_intphys_v1 full_vjs_separates_phys_v1 vjs_reward_lora_improves_phys_v1 contrastive_vjs_beats_single_vjs_v1; do   # 옛 판 (노션 B1~B4)
    DRY_RUN=1 B_PYTHON="${PY}" bash shells/others/exp_main/physical_aware/${t}.sh > /dev/null 2>&1; e=$?
    echo "[smoke] others/exp_main/physical_aware/${t}.sh DRY_RUN exit ${e}"
    [[ ${e} == 0 || ${e} == 3 || ${e} == 4 || ${e} == 5 ]] || rc=1
done
for md in online offline; do for t in exp_add/vjs_phy/full_vjs_measurable_intphys exp_add/vjs_phy/full_vjs_separates_phys exp_main/phy_aware/vjs/ours/vjs_reward_lora_improves_phys exp_main/phy_aware/vjs/ours/contrastive_vjs_beats_single_vjs exp_main/phy_aware/vjs/ours/vjs_lora_improves_pgml_metrics; do   # B1 B2 B3 B4 B5
    DRY_RUN=1 B_PYTHON="${PY}" bash shells/${md}/${t}.sh > /dev/null 2>&1; e=$?
    echo "[smoke] ${md}/${t}.sh DRY_RUN exit ${e}"
    [[ ${e} == 0 || ${e} == 3 || ${e} == 4 || ${e} == 5 ]] || rc=1
done; done
for m in M0 M1 M2 M3; do
    DRY_RUN=1 B_PYTHON="${PY}" bash shells/others/exp_main/jepa_openvid/run_${m}.sh --force > /dev/null 2>&1; e=$?
    echo "[smoke] jepa_openvid/run_${m}.sh DRY_RUN exit ${e}"
    [[ ${e} == 0 ]] || rc=1
done
for s in 00_sample 00b_fetch 01_measure 02_topk 04_analyze; do
    DRY_RUN=1 PYTHON_BIN="${PY}" OPENVID_CSV=datasets/openvid/OpenVid-1M.csv N=10 bash shells/others/exp_main/jepa_openvid/${s}.sh > /dev/null 2>&1; e=$?
    echo "[smoke] jepa_openvid/${s}.sh DRY_RUN exit ${e}"; [[ ${e} == 0 ]] || rc=1
done
for s in 01_measure 02_topk; do
    DRY_RUN=1 PYTHON_BIN="${PY}" bash shells/others/exp_main/imagenet64/${s}.sh > /dev/null 2>&1; e=$?
    echo "[smoke] imagenet64/${s}.sh DRY_RUN exit ${e}"; [[ ${e} == 0 ]] || rc=1
done
if [[ "${PYTEST:-1}" == 1 ]]; then bash shells/others/check/pytest.sh || rc=1; fi
echo "[Done] smoke exit ${rc}"; exit ${rc}
