# batch · tqdm · 이어 하기 점검 — leading sgv · truncated VJS (2026-11-27, 사용자 상시 규칙)

규칙 (사용자 11-27): main·aux·idea 모두 batch 연산, tqdm 모니터링, 중간에 끊어도 다시 정상 수행. 폐쇄망 H100 80 GB × 4 로 옮기기 위함.

## 점검 시점 상태
- GPU 2: `leading_sgv_orders_like_pc_a6000_n100.sh` 가 돌고 있음 (pid 300101 `jepa_score.measure`, openvid VJS 단계, 11-27 14:00 KST 시작; 부모 bash 299346 ← tmux 안 `bash -c … GPU=2 bash …`). nvidia-smi·ps 로 확인.
- 그 실행이 다음 단계에서 새 process 로 import 하는 것: `utils_local/physical_aware/sgv_order.py` (svcheck·clip·table), `utils_local/jepa_score/sv_trunc.py`, `utils_local/physical_aware/../physbench/videophy_eval.py`; bash 가 읽는 것: `shells/others/physical_aware/leading_sgv_body.sh` (source 중), 진입 shell.
  → 이 파일들은 **제자리에서 안 고침**. 사본 `workdir/_tmp/staging_leading_sgv_261127/` 에서 고치고 시험, 실행이 끝나면 `bash workdir/_tmp/staging_leading_sgv_261127/apply.sh` 로 바꿔 넣음 (실행 중이면·제자리 파일이 그 사이 바뀌었으면 멈춤, 바꾸기 전 파일은 before/ 에).
- truncated VJS (`truncated_vjs.py`, `truncated_vjs_body.sh`, 진입 shell) 와 새 `utils_local/common/progress.py` 는 실행 사슬 밖 → **제자리**.

## 점검표 (고친 뒤)

| 실험 · 단계 | batch 인자 | tqdm | 끊긴 뒤 같은 명령 | 비고 |
|---|---|---|---|---|
| leading sgv · pick (CPU) | — (목록 만들기, 1 초) | — | ✓ list.csv 가 있으면 건너뜀 | |
| leading sgv · fp (원본 sha) | — (파일 읽기) | ✓ 사본 | ✓ 매번 다시 대조 | |
| leading sgv · captions | — | — | ✓ 매번 다시 (tmp → rename) | |
| leading sgv · vjs (`jepa_score.measure`, GPU) | ✓ `--batch_size` (LS_BATCH) | 영상마다 한 줄 출력 (tqdm 아님) | ✓ 잰 영상 건너뜀 | measure.py = closed server thread 담당 |
| leading sgv · svcheck | — | — | ✓ | |
| leading sgv · clip (CPU 인코딩) | ✓ 사본 `--batch_size` (process, LS_CLIP_BATCH, 기본 1) | ✓ 사본 | ✓ clips.json (원본 sha·구간·out_sha) | 끊긴 인코딩 중간 파일 정리 (사본) |
| leading sgv · videophy (`physbench.videophy_eval`, GPU) | ✓ `--batch_size` (LS_VP_BATCH) | 확인 안 함 (우리 담당 아님) | ✓ (그 code 의 이어 하기) | |
| leading sgv · table (CPU) | — (영상 수백 개) | ✓ 사본 | ✓ 매번 다시 (옛 표 먼저 지움) | |
| truncated VJS · motion (CPU) | ✓ `--batch_size` (TV_MOTION_BATCH) | ✓ | ✓ batch 마다 jsonl 기록, 같은 영상 sha 면 건너뜀 | |
| truncated VJS · db (CPU) | ✓ `--boot_batch` (TV_BOOT_BATCH) | ✓ sv 읽기·bootstrap ρ·bootstrap ΔAUROC | ✓ 같은 입력 (내용 sha)·설정이면 건너뜀, 끊기면 그 DB 만 처음부터 (수십 초) | |
| truncated VJS · table (CPU) | — | — | ✓ 매번 다시 | |
| sv_trunc.py (함수) | — (영상 하나 단위 함수) | — | — | 바꿀 것 없음 |

tqdm 은 tty 가 아니면 (log·tee) `\r` 갱신을 30 초마다 한 줄로 바꿔 log 에 남김 (`utils_local/common/progress.py`).

## 시험 (CPU 합성 입력)
- 출력이 그대로인지: truncated_vjs 고치기 전 사본 대 지금 — 같은 입력에서 `truncvjs_metrics.json` rows·summary, `truncvjs_videos.csv` 같음. sgv_order 지금 (제자리) 대 사본 — clip (clips.json, out_sha 포함) 같음 (사본 batch 1·batch 4 모두), table 세 파일 byte 같음.
- kill -9 → 같은 명령: motion (60 영상, 12 개에서 kill) → 48 개만 새로, 값 = 끊김 없는 실행. db (bootstrap 중 kill) → 결과 = 끊김 없는 실행. clip 사본 (24 영상, batch 2, 6 개에서 kill) → 18 개만 새로, clips.json = 끊김 없는 실행. truncated VJS 몸통 전체 (TERM, intphys2 bootstrap 중) → 같은 명령으로 openvid 는 건너뛰고 끝까지, 합친 표 = 끊김 없는 실행.
- pytest: 제자리 41 개 + 사본 트리 43 개 (test_sgv_order 사본에 clip batch·중간 파일 정리 시험 추가) 통과.

## closed server thread 에 넘길 것 (우리가 안 고침)
- `utils_local/jepa_score/measure.py`: tqdm 없음 (영상마다 print 한 줄은 있음). 이전 Codex 지적 — 완료 판정이 score 만 봄 (`--save_sv 1` 재개인데 sv 가 없는 영상도 건너뜀; 우리는 sgv_order svcheck 로 막음), shard 수·목록이 다른 동시 실행의 lock, source.json 경로가 cwd 기준, `--limit` 음수 허용.
- `utils_local/physbench/videophy_eval.py`: tqdm 여부 확인 필요 (우리 담당 아님).
- `shells/others/physical_aware/_todo.sh`·`_stage.sh` 공통 초기화: 결과 폴더 lock 전에 log 를 씀, online `GPU_LOCK` 기본이 `~/tmp`, cache 가 `~/.cache` (Codex MINOR, 여러 번).

## Codex (gpt-6.1-terra ultra; 원문 `research_log/physical_aware/review/codex_batch_tqdm_r*.md`)
- r1 MAJOR 3·MINOR 2 → 고침: (사본) table 이 clips.json 에 짧은 구간 (allow_short) 이 있으면 멈춤 (`--clips_manifest`), apply.sh 는 pgrep 오류와 "없음" 을 구분하고 바꾸는 동안 leading sgv 결과 폴더 lock (record/.run.lock) 을 모두 잡음, 사본 시험은 같은 트리의 sgv_order.py 를 경로로 읽음 (사본 폴더에서 돌리면 사본을 시험); (제자리) truncated_vjs DEFINITION 을 실제 검정으로.
  apply.sh 는 가짜 ROOT 에서 시험: n100 실행 중 → 멈춤, lock 잡힘 → 멈춤, 둘 다 없으면 바꾸고 before/ 에 옛 파일.
- r2 MAJOR 5·MINOR 1 → 고침: (사본) table 은 `--clips_manifest` 를 주면 필수 검사 (모든 영상 구간 기록, 짧은 구간은 멈춤 또는 `--exclude_short 1` = LS_CLIP_ALLOW_SHORT=1 이면 VJS·PC 모두에서 빼고 excluded_short 기록 → allow_short 로도 실험이 끝까지 감), VJS 구간은 read_scores 와 같은 행 (마지막 유한 score 행) 의 frames, 인코딩 중간 파일은 `<clips>/.tmp/`, apply.sh 는 공통 code lock (`workdir/_locks/leading_sgv_code.lock`; 사본 body 가 실행 내내 shared, apply 는 exclusive) + pgrep + 결과 폴더 lock; (제자리) truncated_vjs db 도 `--clips_manifest` 검사 (짧으면 멈춤 / TV_EXCLUDE_SHORT=1 이면 짝 장면째 뺌), body 가 leading sgv 입력의 clips.json 을 넘김.
  지금 도는 n100 은 LS_CLIP_ALLOW_SHORT 기본 0 (엄격) 이라 짧은 구간이 생기면 clip 단계에서 멈춤 → 제자리 table 의 검사 빠짐은 이 실행에 영향 없음.
- r3 MAJOR 5·MINOR 1 → 고침: (제자리) truncated_vjs db 가 manifest 구간 = 지금 score 행의 VJS 구간, 구간 영상 파일 sha = manifest out_sha 인지 대조 (다르면 멈춤), 짝 수는 빼기 전에 검증, 빼고 3 개 미만이면 멈춤; (사본) table 도 빼고 3 개 미만이면 멈춤, apply.sh 는 lock 을 모두 먼저 잡고 (없는 결과 폴더는 lock 자리만 잠깐) 그 뒤 process 재확인, 파일마다 tmp → mv (원자적), 끊긴 뒤 다시 돌리면 이미 바뀐 파일은 건너뜀, `--rollback`. 가짜 ROOT 시험: 실행 중 → 멈춤, 반쯤 바뀐 상태 → 이어서 끝냄, rollback, 남이 고친 파일 → 멈춤, 만든 lock 자리 지움.
  r3 의 "마지막 score 행에 frames 가 없으면 이전 행 구간" 지적은 제자리 (실행 중) sgv_order.py 에 대한 것으로, 사본에서는 r2 때 이미 고침 (apply 뒤 반영).
- r4 MAJOR 4 → 고침: (제자리 truncated_vjs db · 사본 sgv_order table) manifest 의 fps 도 score 행 native_fps 와 대조, `--videophy_fp` (videophy_eval 의 `<record>/videophy_fingerprint.json`) 로 PC 를 낸 영상 sha = 지금 구간 영상 out_sha 인지 대조 (body 가 넘김); (사본) apply.sh `--rollback` 도 모든 대상이 사본·원래 내용인지 먼저 확인.
- r5 MAJOR 3 → 고침: out_sha·VideoPhy 지문 둘 다 있어야 통과 (None 끼리 같음 방지; 제자리·사본), apply.sh 는 body 를 먼저 바꾸고 `workdir/_locks/leading_sgv_code.APPLYING` 표시를 둔 채 바꾸다 끝나면 지움 (새 body 는 표시가 있으면 시작 거부 → 반쯤 바뀐 상태로 실험이 안 돎; 되돌리기는 거꾸로), sgv_order 를 import 하는 proxy 실험 (topk_vjs_and_wmreward_track_pc_db100) 의 lock 도 잡음.
- r6 MAJOR 2 → 고침: (제자리 body) `TV_<DB>_MOTION` (예 TV_OPENVID_MOTION) 을 모든 DB 에 반영·존재 검사; (사본 apply.sh) proxy 실험의 DB lock 파일 (.run_{gen,openvid,intphys2}.lock, .common.lock) 을 없으면 만들어서라도 잡음 → 바꾸는 동안 새 proxy 실행은 그 lock 에서 멈춤 (가짜 ROOT 시험: proxy lock 잡힘 → 멈춤, 없음 → 바꾸고 만든 자리 지움).
- r7 MAJOR 4·MINOR 1 → MAJOR 고침: (사본 apply.sh) 만든 lock 파일을 지우지 않음 (다른 실행이 그 파일로 잡고 있을 수 있음), lock 경로 중복 제거; (제자리) WMReward 는 행의 video_fp = 지금 구간 영상 지문 (wmreward_bon 의 file_fp 와 같은 계산, 시험으로 같음 확인) 인 행만 씀 (`--wm_clips_dir`); (사본 body) 짧은 구간으로 뺀 영상이 있으면 판정 "부분 완료". MINOR (상속된 GPU_LOCK 경로) 는 공통 설정이라 안 고침.
- r8 MAJOR 2·MINOR 2 → MAJOR·MINOR 1 고침: (제자리) db 재개 지문에 WMReward 영상의 지금 지문을 넣음; (사본 apply.sh) 백업은 tmp → BASE sha 확인 → mv, rollback 전에도 백업이 원래 내용인지 확인 (가짜 ROOT: 잘린 백업이면 되돌리지 않음); (사본 table) 짝 p 를 비울지는 짧은 구간을 뺀 뒤 남은 영상으로. MINOR (online GPU_LOCK 기본이 ~/tmp) 는 공통 설정이라 안 고침.
- r9 MAJOR 3·MINOR 2 → MAJOR·MINOR 1 고침: `--videophy_fp` 는 `--clips_manifest` 와 함께만 (사본 table·제자리 db, body 의 생성 DB 도), motion 은 `--exclude_short 1` 이면 짧은 구간 영상을 건너뜀 (1 frame 영상에서 실패하지 않게, body 가 넘김), (사본 body) LS_DATASETS 가 비면 멈춤. MINOR (GPU_LOCK 경로) 는 공통 설정이라 안 고침.
- r10 MAJOR 2·MINOR 1 → 고침: (제자리) 정의되는 bootstrap 표본이 95 % 미만이면 Δρ CI·p_boot0·p_rho_boot0·ΔAUROC CI 를 내지 않음 (`boot_ok_frac` 열), TV_DBS 중복 제거; (사본 apply.sh) rollback 전 사본 상태인 파일은 유효한 백업이 꼭 있어야 (없으면 멈춤; 가짜 ROOT 시험).
- r11 MAJOR 1·MINOR 1 → MAJOR 고침: motion (제자리)·clip (사본) 의 process 병렬을 ProcessPoolExecutor 로 (worker 가 OOM·crash 로 죽으면 BrokenProcessPool 로 바로 실패, 무기한 대기 없음; 시험: worker os._exit → 바로 예외). motion kill → 재실행 = 끊김 없는 결과 다시 확인. MINOR (GPU_LOCK 경로) 는 공통 설정이라 안 고침.
- r12 MAJOR 3·MINOR 1 → 고침: VJS 측정 행의 short·eof_filled (끝 frame 되풀이) 도 짧은 구간과 같이 다룸 (사본 clip manifest `vjs_short`, table·제자리 db 는 score 행에서 바로); (사본 body) TODO_LEGACY_ROOT 무시, GPU_LOCK 은 workdir 안이어야 (서버 공용 lock 은 진입 shell 이 LS_GPU_LOCK_SHARED_OK=1 — 4090 online leading_sgv_orders_like_pc.sh 에 넣음, 실행 사슬 밖이라 제자리); (사본 apply.sh) 옛 자리 workdir/{online,offline}/physical_aware/<key> lock 도; (제자리) motion 도 짝 장면째 건너뜀.
- r13 MAJOR 3·MINOR 2 → 고침: worker 는 부모가 죽으면 같이 죽음 (prctl PR_SET_PDEATHSIG; 시험: 부모 kill -9 → worker 3 개 모두 사라짐), table 은 고른 DB 와 영상 이름이 겹치는 DB 를 same_family 로 (생성 DB 를 잘못 가리킨 경우), motion 도 score 행의 short·eof_filled 로 짝 장면째 건너뜀; (사본) clip 은 한 worker 가 실패해도 다른 worker 가 끝낸 것은 기록 후 첫 예외, body 의 excluded_short 읽기 실패는 판정 안 함.
- (재개 뒤) r14 병렬 a·b·c MAJOR 2·2·2 → 고침; 다른 thread 가 07:09 에 _todo.sh TODO_RUN_LOCK 을 넣고 제자리 두 몸통을 바꿔서 사본 body 를 그 판으로 rebase (BASE.sha256 갱신, REBASE.txt). multi-GPU: 사본 body 가 measure·videophy_eval 에 --num_gpus (LS_NUM_GPUS) 를 넘김, CPU 가짜 worker 시험.
- r15 병렬 a·b·c MAJOR 1·3·4 → 고침: (사본) table 은 clips_manifest·videophy_fp 필수 (--unverified 1 이면 verified=false), N > 1 은 GPU 마다 lock (LS_GPU_LOCK_TEMPLATE) 을 번호 순으로 모두 쥠·GPU 시간 × N; (제자리) A6000 진입 shell 3 개가 GPU=2,3 목록을 받음 (사본 body 전에는 거부), motion 줄 src 대조 (--motion_clips_dir), DB 겹침에 원본 sha·장면도, 결과 자리는 workdir 안만, WMReward 는 --wm_clips_dir 필수, 빈 motion 목록, 가짜 worker 완료 조건.
- r16 병렬 a·b·c MAJOR 3·1·4 → 고침: 구간 영상의 원본 = VJS 를 잰 원본 (fp 단계 video_sha.json, --video_sha; 사본 clip·table, 제자리 db), VideoPhy 점수 표 = 그 지문의 실행 결과 (지문의 영상 폴더 = 구간 폴더, 표가 지문보다 나중), transform ≠ none 으로 잰 VJS 는 구간 없음, motion 영상 지문을 재개 conf 에, 진입 shell 은 GPU 목록 중복 거부·LS_NUM_GPUS ≤ 장 수·앞 N 장만 씀, truncated body 도 TODO_LEGACY_ROOT 무시, GPU 시간은 단계별 실제 GPU 수 (record/stage_gpus.csv), 가짜 worker 끊긴 줄·순서.
- r17 병렬 a·b·c MAJOR 2·5·3 → 고침: 검증 묶음 (clips.json · VideoPhy 지문 · 원본 video_sha · VideoPhy 공식 출력 videophy_pc.csv) 이 모두 있어야 verified (표의 PC = 이 실행의 공식 출력 줄인지 내용으로 대조 — 실측 10 개 데이터에서 같음 확인), 생성 DB 도 넷 다 필수, 움직임·WMReward 영상 폴더 = PC 구간 영상 (out_sha), 밖의 움직임도 src 대조, 결과 자리 우회 env 없앰 (시험은 monkeypatch), 중복 DB 거부, ΔAUROC bootstrap batch; MINOR: GPU 시간은 단계 시작 전에 GPU 수 기록 (끊겨도), lock 전 실패는 0, GPU_LOCK 경로 검증 후 mkdir, 가짜 worker 단일 GPU 검사.
- r18 병렬 a·b·c MAJOR 1·3·0 (MINOR 4) → 고침: score·구간·플래그를 measure 의 이어 하기와 같은 규칙 (scores*.jsonl 수정 시각 순 마지막 줄, 그 줄 score 가 유한해야) 으로 — 공유 함수 jepa_score/sv_trunc.measure_last_rows (실측 10 개 데이터 그대로 읽힘), db 는 검증 묶음 필수 (없으면 --unverified 1, table 은 그 DB 로 k 를 안 고르고 독립 검정 칸에서 뺌), b5_metrics u_mag 의 src.video_fp 대조, apply rollback 은 검증 통과 뒤에만 APPLYING 표시. MINOR 남김: 공통 초기화 cache·tmp, stage_gpus 와 stage_times 사이 강제 종료.
- r19 병렬 a·b·c MAJOR 1·2·2 → 고침: 다른 scores 파일의 성공 줄끼리 값·구간이 다르면 (파일 시각만으로 최신을 모름) 멈춤 (sv_trunc.measure_last_rows), src_sha·video_sha 둘 다 있어야, 재개 지문에 실제로 고른 줄, VideoPhy 공식 출력은 0–1 만, A6000 진입 shell 이 NUM_GPUS=LS_NUM_GPUS 를 export (옛 몸통도 맞게), GPU lock 은 workdir 안만 (4090 진입 shell 도 workdir/online/_locks/gpu4090.lock — 4090 의 다른 project 와는 더 이상 안 맞춤), GPU 시간은 단계가 끝나 줄이 생긴 뒤 기록, 가짜 worker batch ≥ 1·목록 밖 줄 보존.
- r20 병렬 a·b·c MAJOR 2·1·0 → 고침: 같은 영상의 '각 scores 파일 마지막 줄' 이 파일마다 다르면 (성공·실패 또는 값·구간) 최신을 몰라 멈춤 — 파일 안 순서만 믿음 (measure 의 파일 시각 규칙 자체는 closed server thread 로), motion 은 db 의 --motion_max_side 와 같은 설정 줄만·모든 영상에 값이 있어야 (b5 valid_frac 미달은 따로), fps 가 유한한 양수여야. MINOR 남김: 시험 tmp 가 workdir 밖 (시험만 결과 자리 검사를 끔), 끊긴 다중 GPU 단계의 GPU 시간, finish 의 gpu_hours 에 CPU 단계 포함 (공용 _todo.sh).
- r21 병렬 a·b·c MAJOR 3·1·1 → 3 고침: 4090 shell 이 ROOT 를 정하기 전에 GPU_LOCK 을 쓰던 것 (내 r19 수정의 실수) → _common.sh 먼저, 파일 사이 충돌 검사에 native_fps·short·eof_filled·sv_max·sv_min 도, sv 배열이 그 측정 줄의 것인지 sv_max·sv_min 으로 대조 (실측 10 개 통과).
  남은 MAJOR 2 (공용 code 를 고쳐야 함 → closed server thread 로): ① VideoPhy 공식 출력 (record) 과 지문 (fingerprint) 이 같은 평가 실행인지 실행 ID·해시로 묶기 = physbench/videophy_eval.py, ② VJS 측정 당시 원본 sha 를 측정 줄에 적기 = jepa_score/measure.py (지금은 fp 단계 video_sha.json 과 구간 기록의 src_sha 를 대조).
  multi-GPU 작업은 사용자 지시 (16:44 KST) 로 멈춤 — 사본 body 의 --num_gpus 는 apply 전, GPU 시험 안 함.
