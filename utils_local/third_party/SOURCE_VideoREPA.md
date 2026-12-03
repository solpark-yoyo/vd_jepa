# utils_local/third_party/VideoREPA — 출처

- repo: https://github.com/aHapBean/VideoREPA (VideoREPA: Learning Physics for Video Generation through Relational Alignment with Foundation Models, NeurIPS 2025)
- commit: 8d581dc301e18546a1808436c724f59d259d09f9 (2026-03-06), `git clone --depth 1` 로 2026-11-16 에 받음. 파일은 고치지 않음 (패치가 필요하면 따로 둠).
- license: Apache-2.0 (VideoREPA/LICENSE). 그 안의 evaluation/videophy 는 VideoPhy (github Hritikbansal/videophy, MIT; evaluation/videophy/LICENSE).
- 쓰는 곳: B8: VD 물리 타당성 평가기 (`utils_local/physbench/videophy_eval.py` 가 evaluation/{videophy, VIDEOPHY2} 의 공식 script 를 부름).
- 평가기 가중치 (HF, 공개·gated 아님): videophysics/videocon_physics (14.3 GB, VideoPhy), videophysics/videophy_2_auto (14.3 GB, VideoPhy-2)
  → ckpt/original_ckpt/evaluator/phyeval/{videocon_physics, videophy_2_auto}/
- 원 requirements 는 transformers==4.28.1 고정. 이 폴더는 conda env vd (transformers 4.57.6) 로 먼저 시험 (바꾸지 않음).
