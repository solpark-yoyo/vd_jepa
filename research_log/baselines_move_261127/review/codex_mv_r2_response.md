# baselines 옮기기 Codex r2 대응
- B19 EVAL_ID: 1642bda24d28dcf6 은 공식 repo 부분 (phygen_stubs + PhyGenEval + PhyGenBench + VideoREPA/evaluation) 만의 code_fp 이고 mv 전·후 같음. 전체 eval_code 는 7eaab3e26ca1f0d7 로,
  repo 를 ROOT/baselines 에 두든 BASELINES_ROOT 로 다른 자리 (symlink 폴더) 에 두든 같음 (자리와 무관함 확인). 11-20 판과 다른 것은 videophy_eval.py 의 batch·shard 기능 변경 (batch_infer_261127) 때문이고
  옮기기와 무관 → FP_COMPAT 의 videophy_eval 짝은 그 변경 때문에 더 맞지 않음 (엄격히 멈춤; 의도). 이 서버에 B19 run_id.txt 없음.
