# 공식 repo 자리 resolver (2026-11-27) — 결과 요약

- resolver: python `utils_local/common/baselines.py` (`baseline_dir`, 지문 호환 `WRAPPER_COMPAT`·`wrapper_compat`), shell `shells/others/_paths.sh` (`baseline_dir`, `baseline_canon`).
  순서 = `BASELINES_ROOT/<repo>` > `ROOT/baselines/<repo>` > `ROOT/../baselines/<repo>` > `ROOT/utils_local/third_party/<repo>` (repo 마다).
- 조사: `survey.md`. 백업: `backup_before.tar.gz` (수정 전 58 파일). 최종 diff: `diff_final.patch` (40 파일 = 고친 38 + 새 2).
- 아직 적용 안 한 변경: `pending/*.diff` 4 개
  - `utils_local/physbench/videophy_eval.py` — GPU2 leading sgv n100 이 videophy 단계에서 import 할 파일
  - `utils_local/physical_aware/wmreward_bon.py`, `shells/others/physical_aware/vjs_bon_body.sh`, `shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh` — main-table thread 소유
- 지문: B19 `code_fp` 는 공식 repo 파일 경로를 옛 꼴로 적어 hash (값 그대로 1642bda24d28dcf6 확인), 이번 수정으로 바뀐 wrapper 내용은 (바로 전 판, 이번 판) sha 짝으로만 인정 (vrepa_gen·phygenbench_eval·B19 FP_COMPAT).
- Codex: `review/codex_r{1,2,3}.md` + `_response.md`.
- 시험 (CPU; GPU3 실행은 auto-mode 권한에서 거부): 전 944 pass / 6 fail / 2 skip → 뒤 963 pass / 6 fail (같은 6 개, 같은 원인) / 2 skip.

## 옮기기 (아직 하지 않음)
0. 먼저 (GPU2 leading sgv 가 끝나고, main-table thread 와 맞춘 뒤) pending 적용 — 이것 없이 옮기면 VideoPhy 평가·WMReward 가 옛 경로를 찾음:
   ```bash
   cd /mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0
   for d in research_log/baselines_move_261127/pending/*.diff; do patch -p1 --dry-run < "$d" && patch -p1 < "$d" || echo "충돌: $d"; done
   sha256sum utils_local/physbench/videophy_eval.py   # 784bd5c2… 이어야 B19 FP_COMPAT 짝이 맞음 (다르면 짝을 다시 채움)
   ```
1. 1 단계 (`ROOT/baselines/`; 쓰는 process 가 없을 때):
   ```bash
   cd /mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0
   mkdir baselines && mv utils_local/third_party/VideoREPA utils_local/third_party/PhysVid utils_local/third_party/PhyGenBench utils_local/third_party/WMReward utils_local/third_party/SOURCE_*.md baselines/ && rmdir utils_local/third_party
   ```
2. 2 단계 (`vd_jepa/baselines/`, ROOT 옆):
   ```bash
   cd /mnt/aix25201/parksol/vd_jepa
   [ ! -e baselines ] && mv ori_vd_jepa_0/baselines ./baselines
   ```
   docker (H100 image) 로 ROOT 만 mount 하면 `../baselines` 가 안 보임 → `vd_jepa/` 를 mount 하거나 `BASELINES_ROOT=` 를 줄 것. `out.sh`·`in.sh`·`upload.sh` 는 baselines 를 다루지 않음.
