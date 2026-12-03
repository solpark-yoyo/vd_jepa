# GPU 대기열 (B2c_vp10·B13·B14) 이 끝난 뒤 할 일 (2026-11-17)
- [사용자 승인 12:42 KST] 평가기 .bin 삭제: ckpt/original_ckpt/evaluator/phyeval/{videocon_physics,videophy_2_auto}/pytorch_model*.bin + pytorch_model.bin.index.json (~27 GB).
  먼저 videophy_eval.ckpt_id 가 .bin 을 빼고 지문 계산하도록 수정 (+ 옛 지문 호환) → Codex 2 round → 삭제 → 평가 1 회로 같은 점수 확인 → ckpt_structure md·manifest 갱신.
- ckpt 폴더 옮기기 (vjepa/, phyeval/videorepa/), online _cfg (CLIP ViT-B/32, eval 10), VideoPhy-2 공식 caption 생성은 offline shell 에.
- vd_jepa.zip (주제 B 끝난 뒤).
- [사용자 지시 13:39 KST] workdir 를 main_results/ (논문 메인 표) · exp_add/ (보조 실험) 로 재구성:
  main_results/<ckpt 모델명 = ckpt/original_ckpt/ours/ 의 폴더 이름, 예 Wan2.2-TI2V-5B-Diffusers·CogVideoX-5b>/<topic>/<표>/<평가 설정 vp10_seed42|vp344_seed42>/{results,eval,record}/<arm>/ ; exp_add/<topic>/<ID>/{results,eval,record}/.
  _paths.sh 한 곳에서 조립 → code·shell 수정 → Codex 2 round → 옮기는 script (DRY_RUN·기록·멱등) → resume 확인 → 하네스 규칙 4 (전역·프로젝트 CLAUDE.md) 갱신.
- [사용자 지시 14:57 KST] 모든 scaling up 은 shells/offline/main_results/… 로 따로 만든다 (online 에서 돌리지 않음). online 에서 걸었던 B2c 20 clip·400 step 은 GPU 대기 중에 멈춤 (lora_loss_arms_body.sh 가 kill 을 "실패" 로 적음 → 중단으로 적게 고칠 것; B9/eval/B9.json 이 이 멈춤 기록으로 덮임, B2c 판정 원본은 cond 폴더 eval_vs_videorepa/ 에 있음).
  offline main_results shell: Wan2.2·CogVideoX-5b 바탕 모두, OpenVid clip·step 확대, eval vp344_seed42 (VideoPhy) + VideoPhy-2 공식 caption.
- 2026-11-17 15:10 KST: online 확대 B9 (20 clip) 이 공유 latent manifest 를 20 clip 으로 늘려 B14 를 막음 → manifest 를 앞 8 clip 으로 되돌림 (20 clip 판은 manifest_20clips_261117.json 으로 보존). 근본 수정: latent 폴더를 clip 수·csv 별로 나눌 것 (B16 방식).
- [사용자 11-18 08:06] B16 (CogVideoX 학습 비교) 보류. 3 arm 학습 끝, 생성 일부 (base 1 영상) 에서 멈춤. 다시 할 때 같은 명령 (B16_ARMS=base,videorepa,vjs_rw) 으로 이어짐.
- [사용자 11-18 08:07] WMReward (VideoREPA 방식 10 prompt) 도 보류.
- [사용자 지시 11-18 11:54 KST, main_results·exp_add 계획 대체] workdir/<ckpt 이름>/<method>/<method 설정…>/{eval/physical_aware/{videophy,videophy2}/<평가 설정>, results/<평가 설정>, record}. 비교 표 = workdir/<ckpt>/_tables/physical_aware/videophy/<평가 설정>/. 경로 조립 한 곳 → 옮기는 script (DRY_RUN·기록·멱등) → resume 확인 → CLAUDE.md 규칙 4 갱신. B18 강화판 (대기 중) 은 끝난 뒤 옮김.
