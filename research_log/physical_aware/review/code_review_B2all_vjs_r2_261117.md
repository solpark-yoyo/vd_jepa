- [utils_local/lora_train/losses/aprx_vjs.py:82](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/losses/aprx_vjs.py:82) — **MAJOR**: `wan_decode_vjp`가 causal cache를 `no_grad`로 채워 뒤 프레임 점수의 앞 latent에 대한 gradient를 누락합니다. 따라서 `vjs_draft`까지 선언한 `−S_k`의 gradient와 달라집니다. **수정:** cache를 통한 시간축 미분을 보존하는 VJP로 교체하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 0 MINOR)