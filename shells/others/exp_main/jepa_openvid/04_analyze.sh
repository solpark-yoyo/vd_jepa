#!/bin/bash
# 끝난 측정의 분석 (GPU 안 씀, 읽기만 하고 결과는 그 run 폴더의 analysis/ 에 쓴다). 01 과 같은 환경변수로 run 폴더를 정한다.
#   MODE=pairs       bash shells/others/exp_main/jepa_openvid/04_analyze.sh   # 변형 (VARIANTS) 대 원본: Δ<0 비율, Δ 중앙값, bootstrap 95 %, Wilcoxon + Holm, hflip 대조
#   MODE=reliability A=<run 폴더> B=<run 폴더> bash shells/others/exp_main/jepa_openvid/04_analyze.sh   # 조건이 다른 두 run 의 순서 일치 (Spearman, Kendall, 상하위 10 % 겹침)
#   MODE=nuisance    bash shells/others/exp_main/jepa_openvid/04_analyze.sh   # score 가 무엇을 따르는가 (pixel 통계, LIST 가 표본 csv 면 OpenVid column 도)
#   MODE=floor       bash shells/others/exp_main/jepa_openvid/04_analyze.sh   # eps 바닥 (구조적으로 0 인 singular value 하나) 이 순서에 주는 영향
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
MODE="${MODE:-pairs}"; VARIANTS="${VARIANTS:-reverse shuffle freeze hflip}"; CONTROL="${CONTROL:-hflip}"
case "${MODE}" in
    pairs)                                              # 원본 = ${run_base} (변형·꼬리표 없는 폴더), 변형 = ${run_base}_tf=<변형>
        vs=(); for v in ${VARIANTS}; do vs+=("${run_base}_tf=${v}"); done
        run -m utils_local.jepa_score.analyze pairs --base "${run_base}" --variants "${vs[@]}" --control "${CONTROL}" ;;
    reliability)
        run -m utils_local.jepa_score.analyze reliability --a "${A:?A=<run 폴더>}" --b "${B:?B=<run 폴더>}" ;;
    nuisance)
        run -m utils_local.jepa_score.analyze nuisance --run "${out_dir}" ${LIST:+--sample_csv "${LIST}"} ;;
    floor)
        run -m utils_local.jepa_score.analyze floor --run "${out_dir}" --eps "${EPS}" ;;
    *) die "MODE=${MODE} (pairs | reliability | nuisance | floor)" ;;
esac
