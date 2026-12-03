# VBench 전용 conda env `vbench` (2026-11-30, 사용자 지시 23:31 UTC "받고, VBench 전용 env 에 설치")

목적: MOTIVE 재구현 arm 영상의 VBench 6 차원 채점 (`utils_local/motive/vbench_eval.py`, `vbench_table.py`, shell `shells/online/exp_main/data_curation/vbench_all_arms.sh`).
vd env 는 지금 실험이 쓰므로 건드리지 않고 clone 뒤 여기에만 설치.

## 만든 방법
```
~/miniconda3/bin/conda create -y -n vbench --clone vd
P=~/miniconda3/envs/vbench/bin/python
$P -m pip install --no-deps pyiqa==0.1.15.post2 openai-clip==1.0.1 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3
$P -m pip install --no-deps setuptools==80.9.0    # openai-clip 의 `from pkg_resources import packaging` (setuptools ≥ 81 에서 pkg_resources 없음; clone 은 84.2.1)
$P -m pip install --no-deps imageio==2.37.0       # VBench third_party/amt/utils/utils.py 의 `from imageio import imread, imwrite`
$P -m pip install --no-deps "numpy==1.26.4"       # VBench requirements.txt 의 numpy<2.0.0 (사용자 지시 2026-11-30; clone 은 2.2.6)
```
`--no-deps` 로 torch 는 바뀌지 않음 (torch 2.5.1+cu121, torchvision 0.20.1+cu121 = vd 와 같음). numpy 만 1.26.4 (vd 는 2.2.6 그대로).

## 이 env 에서 vd 와 다른 패키지
| 패키지 | 버전 | 쓰는 차원 |
|---|---|---|
| openai-clip (`import clip`) | 1.0.1 | background_consistency (ViT-B/32), aesthetic_quality (ViT-L/14) |
| pyiqa | 0.1.15.post2 | imaging_quality (`pyiqa.archs.musiq_arch.MUSIQ`) |
| omegaconf | 2.3.0 | motion_smoothness (AMT cfg) |
| antlr4-python3-runtime | 4.9.3 | omegaconf 의존 |
| imageio | 2.37.0 | motion_smoothness (AMT utils import) |
| setuptools | 80.9.0 (vd 84.2.1) | openai-clip 의 pkg_resources |
| numpy | 1.26.4 (vd 2.2.6) | VBench requirements `numpy<2.0.0` |

`easydict` 는 설치하지 않음 (`utils_local/motive/dynamic_degree.py` 의 shim). pyiqa 의 다른 선언 의존 (timm, addict, lmdb, facexlib, datasets, …) 은
`pip check` 에 빠졌다고 나오지만 VBench 가 부르는 `pyiqa.archs.musiq_arch` 만 import 하므로 설치하지 않음 (`pip check` 경고는 그대로 둠).
numpy 1.26.4 로 바꾼 뒤 확인 (CPU): torch 2.5.1 (`torch.from_numpy` ok)·scipy 1.15.3·decord 0.6.0·cv2·PIL·torchvision·clip·omegaconf·imageio·
pyiqa MUSIQ·VBench 6 모듈 import ok. `pip check` 는 opencv-python-headless 5.0.0.93 이 `numpy>=2` 를 선언한다고 경고하지만, numpy 2 로 빌드한
확장은 numpy 1.x 에서도 돌도록 만들어짐 (NumPy 2 ABI 하위 호환) — 실제로 cv2 VideoCapture·cvtColor·absdiff (motion_smoothness·dynamic_degree 가 쓰는 것)
를 base 영상 하나로 돌려 81 frame 352×640 uint8, decord 와 RGB 차이 0 확인. 그래서 cv2 는 바꾸지 않음 (vd 와 같은 5.0.0 → 영상 decode 가 motive.dynamic_degree
record (vd env) 와 같음). 깨진 패키지 없음 → numpy 1.26.4 유지.

## 확인 (CPU, GPU 안 씀)
- 6 차원 모듈 import: `vbench.{subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality}` + `pyiqa.archs.musiq_arch.MUSIQ` ok.
- `vbench_eval.load_engine(dim, …, 'cpu')`: 6 차원 모두 ckpt/original_ckpt/evaluator/vbench/ 의 가중치로 모델 로드 ok (subject 8.9 s, background 8.6 s, motion 1.0 s,
  dynamic 0.5 s, aesthetic 14.9 s, imaging 2.8 s). ~/.cache/vbench 는 만들어지지 않음.
- `CUDA_VISIBLE_DEVICES= $P -m utils_local.motive.vbench_eval --check_weights` → 없는 가중치 0 개 (exit 0).
- `CUDA_VISIBLE_DEVICES= $P -m pytest -q -p no:cacheprovider utils_local/check/tests/motive/test_vbench_*.py` → 19 passed (Codex r1 수정 뒤, numpy 1.26.4).

## shell
`vbench_all_arms.sh` 는 env `VBENCH_PY` (기본 `~/miniconda3/envs/vbench/bin/python`) 로 vbench_eval·vbench_table 를 부르고, `run_check gen_ready` 만 PY (vd).
