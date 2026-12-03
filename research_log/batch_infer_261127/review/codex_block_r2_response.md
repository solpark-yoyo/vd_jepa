# batch 단위 나누기 Codex r2 대응
- 옛 k % N shard 로 만든 결과와 섞일 수 있음 → 기록만: 옛 방식으로 batch > 1 shard 를 돈 것은 오늘 시험 폴더 (batch_n_matches_batch1/…/bN_g2_*) 뿐이고 그 폴더는 비교에 다시 쓰지 않음.
  batch 1 이면 두 방식의 나눔과 결과가 같음. shard 방식 버전을 지문에 넣는 것은 gen_conf 에 batch_size 를 넣는 결정과 함께 (사용자 결정 대기).
