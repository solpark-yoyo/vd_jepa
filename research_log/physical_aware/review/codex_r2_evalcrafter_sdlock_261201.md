- [utils_local/physbench/evalcrafter_t6.py:176](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/evalcrafter_t6.py:176) — **MAJOR**: `convert("RGB").load()`는 PNG의 IDAT CRC 오류나 누락된 IEND를 검출하지 못해 손상된 캐시가 점수 계산에 쓰일 수 있음. **수정:** `verify()`로 PNG 청크 무결성을 검사한 뒤 파일을 다시 열어 끝까지 디코딩하고, 어느 쪽이든 실패하면 재생성한다.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 0 MINOR)