"""[motive] VBench 6 차원 (MOTIVE 논문 Table 1 과 같음) 채점 — 이미 생성된 영상 (재생성 없음), 공식 code (baselines/VBench @ fd18b3d) 그대로.

  python -m utils_local.motive.vbench_eval --videos <mp4 폴더> --captions <record/<setting>/captions.csv> --out <eval dir> --record <record dir> \
      [--batch_size B] [--dims subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality] \
      [--ckpt_root ckpt/original_ckpt/evaluator/vbench] [--num_gpus N] [--device cuda] [--dd_record <motive.dynamic_degree record 폴더>]
  python -m utils_local.motive.vbench_eval --check_weights [--dims …] [--ckpt_root …]     # 가중치가 있는지만 (CPU, 받지 않음)

평가 목록 = 생성 manifest (--captions; video·caption 열) 의 영상만 (Codex r1). 폴더에 manifest 밖 mp4 가 있거나 manifest 영상이 없으면 멈춤.
공식 code 를 부르는 방식 (VBench README "Evaluate Your Own Videos" = mode=custom_input; 그 6 차원만 custom_input 을 지원):
  - 부모가 vbench.VBench(…).build_full_info_json(<videos>, "vbench", dims, mode="custom_input") 로 공식 meta json 을 <record>/vbench_full_info.json 에
    쓰고, 그 video 목록이 우리 목록 (폴더의 *.mp4, 이름 순) 과 같은지 확인.
  - 차원마다 모델을 compute_<dim>() 안의 줄과 같은 방법으로 한 번 만들고, 영상마다 공식 안쪽 함수를 [영상 하나] 로 부름
    (subject_consistency.subject_consistency, background_consistency.background_consistency, motion_smoothness.motion_smoothness,
     dynamic_degree.dynamic_degree, aesthetic_quality.laion_aesthetic, imaging_quality.technical_quality) → 그 video_results 를 그대로 기록.
    (compute_<dim>() 을 영상마다 부르면 같은 값이지만 모델을 영상마다 다시 읽음 → 안쪽 함수로 같은 계산; 공식 code 는 고치지 않음.)
  - 가중치 경로: 공식 init_submodules 는 ~/.cache/vbench (env VBENCH_CACHE_DIR) 에 없으면 wget 으로 받음 → 부르지 않고,
    같은 dict 를 --ckpt_root (기본 env VBENCH_CKPT_ROOT 또는 ckpt/original_ckpt/evaluator/vbench) 아래 <이름>/ 로 만든다 (WEIGHTS 표).
    없으면 받지 않고 목록·URL 을 찍고 멈춤 (exit 2). VBENCH_CACHE_DIR 도 ckpt_root 로 둬서 ~/.cache/vbench 를 만들지 않음.
  - subject_consistency: 공식 local 모드 = torch.hub.load(<dino repo>, 'dino_vitb16', source='local') 가 hubconf 안에서 가중치를
    load_state_dict_from_url 로 받음 → 우리는 pretrained=False 로 만들고 같은 파일 (dino_vitbase16_pretrain.pth) 을 strict=True 로 넣음 (hubconf 와 같은 일).
  - imaging_quality: --imaging_quality_preprocessing_mode (기본 longer = VBench evaluate.py 기본). 영상 값은 공식 그대로 0–100, 집계는 /100.
  - 장치: 공식 evaluate.py 는 device = torch.device("cuda") (문자열 아님) 를 넘김 → motion_smoothness.initialization 의
    `self.device == 'cuda'` 가 False → VRAM 기반 resize 없는 분기 (anchor 8192², scale 1). wrapper 도 --device 를 늘 torch.device 로 넘겨
    (worker 는 cuda:k → cuda) N·GPU 메모리와 무관하게 같은 분기 (Codex r1).
  - 유한성 (Codex r1; 공식 code 는 max(0, NaN) 등으로 NaN 을 삼킴 → wrapper 가 막음): subject (DINO 출력)·background·aesthetic (CLIP encode_image,
    aesthetic head)·imaging (MUSIQ 출력) 의 모델 출력을 proxy 로 감싸 유한성 확인, 영상 점수도 확인 → 아니면 그 영상은 기록하지 않고 끝에 exit 1.
    dynamic_degree 는 공식 dynamic_degree() 대신 utils_local/motive/dynamic_degree.score_video (같은 DynamicDegree method 순서 + RAFT flow·쌍 점수
    유한성 검사) 로 계산, count_num < 1 (frame 이 너무 적음) 이면 실패.
  - --batch_size B: 공식 안쪽 함수에 영상 B 개 목록을 한 번에 넘김 (함수 안에서 영상마다 독립 → 같은 값). 유한성 실패가 있으면 그 묶음은 영상 하나씩 다시.
  - dynamic_degree: --dd_record 를 주면 utils_local/motive/dynamic_degree.py 의 영상 record 를 다시 씀 — 같은 VBench DynamicDegree method·같은 RAFT
    (record 의 raft_fp = 지금 RAFT 파일 sha256 앞 16, video_sha = 영상 sha256 앞 16, code = motive.dynamic_degree v1, 그리고 지금 VBench
    dynamic_degree code (모듈 + third_party/RAFT) 지문 = 그 record 를 만든 fd18b3d 판 (DD_VB_PINNED) 일 때만). src 열에 출처 표시.
출력:
  <record>/<dim>.jsonl   영상마다 한 줄 {id (= 영상 이름), dim, score (0–1, VBench 집계 단위), native (공식 video_results), n_frames, src, cond, cond_fp}
                         (O_APPEND|O_NOFOLLOW 한 줄 쓰기, 끊긴 끝 줄은 쓰기 전에 잘라냄; 이어 하기 = 같은 id·cond_fp (영상 sha256·차원·가중치 sha256·
                         실제 쓰는 code 지문 (VBench 모듈·utils·distributed·third_party RAFT/AMT, dino repo, clip·pyiqa 소스, motive dd score_video)·인자)
                         의 성한 줄이 있으면 건너뜀). record·out 안 symlink 는 멈춤.
  <out>/vbench_per_video.jsonl  영상마다 {video, caption, video_sha256, n_frames, <dim>: score…, src: {dim: …}} (manifest 순)
  <out>/vbench.json             {dims: {dim: {score (공식 집계식), n, src}}, cond (차원마다 code·가중치 지문·인자), video_sha256, captions, gen, manifest, videos}
                                (먼저 씀) — per_video 줄마다 같은 gen (= gen_fp(cond, video_sha256, captions)); 표가 대조 (Codex r2: 중간에 끊겨 섞이지 않게)
  <out>/vbench_eval_results.json 공식 evaluate() 의 results_dict 꼴 {dim: [집계, [{video_path, video_results}…]]}
  공식 집계: subject·background = Σ video_sim / Σ (frame 수 − 1) (frame 가중), imaging = 영상 평균 / 100, 나머지 = 영상 평균.
--num_gpus N: 영상 k → GPU k % N (utils_local/common/multi_gpu; worker 는 자기 영상만 <record>/<dim>.s<i>of<N>.jsonl 에 씀) → 부모가 shard.merge_jsonl
  로 합치고 위 출력을 만듦 (N 과 무관하게 같은 파일). 시험: env MOTIVE_VBENCH_FACTORY="<module>:<함수>" (dim, paths, device, kwargs) → score_fn(영상 경로 목록) → [(score, native)].
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VBENCH = os.path.join(ROOT, "baselines", "VBench")
CODE = "motive.vbench_eval v3 (vbench fd18b3d custom_input; Codex r2)"
DIMS6 = ("subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality")
DEFAULT_CKPT = os.path.join("ckpt", "original_ckpt", "evaluator", "vbench")

# 가중치 (vbench/utils.py init_submodules·aesthetic_quality.get_aesthetic_model 의 URL 그대로; 크기 = HTTP HEAD content-length, 2026-11-30 확인)
#   key: (ckpt_root 아래 경로, 공식 URL, bytes, 공식 cache 자리)
WEIGHTS = {
    "dino": ("dino/dino_vitbase16_pretrain.pth", "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth",
             343242485, "~/.cache/vbench/dino_model/dino_vitbase16_pretrain.pth (local) | torch hub checkpoints"),
    "dino_repo": ("dino/facebookresearch_dino_main/hubconf.py", "https://github.com/facebookresearch/dino (main; torch.hub code, git clone)",
                  None, "~/.cache/vbench/dino_model/facebookresearch_dino_main/"),
    "clip_b32": ("clip/ViT-B-32.pt", "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
                 353976522, "~/.cache/vbench/clip_model/ViT-B-32.pt (local) | ~/.cache/clip"),
    "clip_l14": ("clip/ViT-L-14.pt", "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
                 932768134, "~/.cache/vbench/clip_model/ViT-L-14.pt (local) | ~/.cache/clip"),
    "aesthetic": ("aesthetic/sa_0_4_vit_l_14_linear.pth", "https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth",
                  4071, "~/.cache/vbench/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"),
    "musiq": ("pyiqa/musiq_spaq_ckpt-358bb6af.pth", "https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth",
              108610983, "~/.cache/vbench/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"),
    "amt_s": ("amt/amt-s.pth", "https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth", 12038359, "~/.cache/vbench/amt_model/amt-s.pth"),
    "raft": ("raft/models/raft-things.pth", "https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip (zip 안 models/raft-things.pth)",
             21108000, "~/.cache/vbench/raft_model/models/raft-things.pth"),
}
NEEDS = {"subject_consistency": ("dino", "dino_repo"), "background_consistency": ("clip_b32",), "motion_smoothness": ("amt_s",),
         "dynamic_degree": ("raft",), "aesthetic_quality": ("clip_l14", "aesthetic"), "imaging_quality": ("musiq",)}
PIP = {"background_consistency": ("clip",), "aesthetic_quality": ("clip",), "imaging_quality": ("pyiqa",), "motion_smoothness": ("omegaconf",)}
# 실제 쓰는 code (지문): VBench 파일·폴더 (baselines/VBench 기준) + 설치 패키지 파일 (패키지 기준) + motive 함수
_VB_COMMON = ("vbench/utils.py", "vbench/distributed.py")
CODE_FILES = {
    "subject_consistency": {"vbench": ("vbench/subject_consistency.py",) + _VB_COMMON},
    "background_consistency": {"vbench": ("vbench/background_consistency.py",) + _VB_COMMON, "clip": ("clip.py", "model.py")},
    "motion_smoothness": {"vbench": ("vbench/motion_smoothness.py", "vbench/third_party/amt") + _VB_COMMON},
    "dynamic_degree": {"vbench": ("vbench/dynamic_degree.py", "vbench/third_party/RAFT") + _VB_COMMON},
    "aesthetic_quality": {"vbench": ("vbench/aesthetic_quality.py",) + _VB_COMMON, "clip": ("clip.py", "model.py")},
    "imaging_quality": {"vbench": ("vbench/imaging_quality.py",) + _VB_COMMON, "pyiqa": ("archs/musiq_arch.py", "archs/arch_util.py")},
}
DD_VB_PINNED = "4e632c24b030fd22"     # vbench dynamic_degree code 지문 (fd18b3d; motive.dynamic_degree record 를 만든 판) — dd_reuse 조건


def wpath(root, key):
    return os.path.join(root, WEIGHTS[key][0])


def missing_weights(root, dims):
    return [k for k in dict.fromkeys(k for d in dims for k in NEEDS[d]) if not os.path.isfile(wpath(root, k))]


def report_weights(root, dims, out=sys.stdout):
    miss = missing_weights(root, dims)
    tot = 0
    for k in dict.fromkeys(k for d in dims for k in NEEDS[d]):
        rel, url, size, cache = WEIGHTS[k]
        have = os.path.isfile(wpath(root, k))
        if not have and size:
            tot += size
        print(f"[vbench_eval] {'있음' if have else '없음'} {k:10s} {os.path.join(root, rel)}  ({'?' if size is None else f'{size / 2**20:.1f} MiB'})  ← {url}",
              file=out)
    print(f"[vbench_eval] 없는 가중치 {len(miss)} 개, 합 {tot / 2**30:.2f} GiB (받지 않음; 받기는 사용자 확인 뒤)", file=out)
    return miss


def file_sha(path):
    from utils_local.motive.common import content_sha
    return content_sha(path)


def weights_fp(root, dim):
    from utils_local.motive.common import dir_fp
    out = {}
    for k in NEEDS[dim]:
        p = wpath(root, k)
        out[k] = dir_fp(os.path.dirname(p)) if k == "dino_repo" else file_sha(p)
    return out


def _hash_paths(h, base, rels):
    for rel in rels:
        p = os.path.join(base, rel)
        if os.path.isdir(p):
            for dp, dn, fn in os.walk(p):
                dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "__pycache__")
                for f in sorted(fn):
                    if f.endswith((".py", ".yaml", ".yml", ".json")):
                        q = os.path.join(dp, f)
                        h.update(os.path.relpath(q, base).encode()); h.update(open(q, "rb").read())
        else:
            h.update(rel.encode()); h.update(open(p, "rb").read() if os.path.isfile(p) else b"missing")


def _pkg_dir(name):
    import importlib.util
    try:
        sp = importlib.util.find_spec(name)                                 # top-level 만 (import 하지 않음)
    except (ImportError, ValueError):
        return None
    return list(sp.submodule_search_locations)[0] if sp and sp.submodule_search_locations else None


def code_fp(dim):
    """차원이 실제로 부르는 code 지문 (VBench 모듈·third_party, clip·pyiqa 소스, dd 는 motive score_video 원문)."""
    out = {}
    for pkg, rels in CODE_FILES[dim].items():
        base = VBENCH if pkg == "vbench" else _pkg_dir(pkg)
        h = hashlib.sha256()
        if base is None:
            h.update(b"missing")
        else:
            _hash_paths(h, base, rels)
        out[pkg] = h.hexdigest()[:16]
    out["wrapper"] = wrapper_fp()
    if dim == "dynamic_degree":
        import inspect
        from utils_local.motive import dynamic_degree as DD
        out["motive_score_video"] = hashlib.sha256(inspect.getsource(DD.score_video).encode()).hexdigest()[:16]
    return out


def wrapper_fp():
    """이 파일의 점수 계산 부분 (모델 만들기·proxy·유한성·장치) 원문 지문 (Codex r2: wrapper 를 고치면 옛 점수를 다시 쓰지 않게)."""
    import inspect
    src = "".join(inspect.getsource(f) for f in (load_engine, Finite, _check, _finite_score, vb_device, _vb))
    return hashlib.sha256((CODE + src).encode()).hexdigest()[:16]


def vbench_fp(dim):
    """VBench 쪽 code 지문만 (dd_reuse 의 고정값 비교용)."""
    h = hashlib.sha256()
    _hash_paths(h, VBENCH, CODE_FILES[dim]["vbench"])
    return h.hexdigest()[:16]


def cond_fp(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def gen_fp(cond_all, vsha, caps):
    """vbench.json 과 vbench_per_video.jsonl 의 세대 지문: 평가 조건 + 영상 sha + caption. 표가 두 파일의 gen 과 다시 계산한 값을 대조."""
    return cond_fp({"cond": cond_all, "video_sha256": vsha, "captions": caps})


# ---------------------------------------------------------------- 공식 VBench 모델 (compute_<dim> 의 줄 그대로) → f([영상 경로…]) → [(score 0–1, native)]
class NotFinite(ValueError):
    pass


def _check(x, what):
    import torch
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if not bool(torch.isfinite(t.float()).all()):
        raise NotFinite(f"{what} 출력이 유한하지 않음")
    return x


class Finite:
    """모델 proxy: 호출·encode_image 출력이 유한한지 확인 (공식 code 는 max(0, NaN) 로 NaN 을 0 으로 감춤 — Codex r1). 나머지 속성은 그대로."""

    def __init__(self, obj, what, key=None):
        object.__setattr__(self, "_obj", obj); object.__setattr__(self, "_what", what); object.__setattr__(self, "_key", key)

    def __call__(self, *a, **k):
        out = self._obj(*a, **k)
        if self._key is not None:                                        # dict 출력 (AMT: {'imgt_pred': …}) 은 그 key 만 확인
            _check(out[self._key], f"{self._what}[{self._key}]")
            return out
        return _check(out, self._what)

    def encode_image(self, *a, **k):
        return _check(self._obj.encode_image(*a, **k), self._what + ".encode_image")

    def __getattr__(self, k):
        return getattr(self._obj, k)

    def __setattr__(self, k, v):
        setattr(self._obj, k, v)


def _vb(root):
    os.environ["VBENCH_CACHE_DIR"] = os.path.abspath(root)              # 공식 utils.CACHE_DIR (import 때 읽음): ~/.cache/vbench 를 만들지 않게
    from utils_local.motive.dynamic_degree import vbench_dd
    vbench_dd()                                                          # sys.path + easydict shim (env 에 easydict 없음)


def vb_device(device):
    """공식 evaluate.py 와 같이 torch.device (문자열 'cuda' 가 아님 → motion_smoothness 는 resize 없는 분기). worker 의 cuda:k 는 미리 cuda 로."""
    import torch
    return torch.device(device)


def n_frames_of(path):
    from decord import VideoReader                                       # 공식 load_video 와 같은 reader (frame 수만; decode 없음)
    return len(VideoReader(path, num_threads=1))


def _finite_score(x, what):
    x = float(x)
    if not np.isfinite(x):
        raise NotFinite(f"{what} 점수가 유한하지 않음")
    return x


def load_engine(dim, paths, device, kwargs):
    _vb(paths["root"])
    import torch
    dev = vb_device(device)
    if dim == "subject_consistency":
        import vbench.subject_consistency as M
        model = torch.hub.load(repo_or_dir=os.path.dirname(paths["dino_repo"]), model="dino_vitb16", source="local", pretrained=False)
        model.load_state_dict(torch.load(paths["dino"], map_location="cpu"), strict=True)   # hubconf dino_vitb16(pretrained=True) 와 같은 일
        model = Finite(model.to(dev), "DINO")

        def f(ps):
            rs = M.subject_consistency(model, ps, dev, False)[1]
            return [(_finite_score(r["video_results"], dim), {"video_results": float(r["video_results"])}) for r in rs]
    elif dim == "background_consistency":
        import clip
        import vbench.background_consistency as M
        clip_model, preprocess = clip.load(paths["clip_b32"], device=dev)
        clip_model = Finite(clip_model, "CLIP-B/32")

        def f(ps):
            rs = M.background_consistency(clip_model, preprocess, ps, dev, False)[1]
            return [(_finite_score(r["video_results"], dim), {k: (float(r[k]) if k != "cnt_per_video" else int(r[k]))
                                                              for k in ("video_results", "video_sim", "cnt_per_video")}) for r in rs]
    elif dim == "motion_smoothness":
        import vbench.motion_smoothness as M
        motion = M.MotionSmoothness(os.path.join(VBENCH, "vbench/third_party/amt/cfgs/AMT-S.yaml"), paths["amt_s"], dev)
        motion.model = Finite(motion.model, "AMT", key="imgt_pred")     # 보간 frame 이 uint8 로 바뀌기 전에 유한성 확인 (Codex r2)

        def f(ps):
            rs = M.motion_smoothness(motion, ps)[1]
            return [(_finite_score(r["video_results"], dim), {"video_results": float(r["video_results"])}) for r in rs]
    elif dim == "dynamic_degree":
        import vbench.dynamic_degree as M
        from utils_local.motive import dynamic_degree as DD
        _, padder = DD.vbench_dd()
        args = sys.modules["easydict"].EasyDict({"model": paths["raft"], "small": False, "mixed_precision": False, "alternate_corr": False})
        dyn = M.DynamicDegree(args, dev)

        def f(ps):
            out = []
            for p in ps:                                                 # DynamicDegree.infer 와 같은 순서 + 유한성 (motive.dynamic_degree.score_video)
                try:
                    move, scores, prm = DD.score_video(dyn, padder, p, 1)
                except DD.NotFinite as e:
                    raise NotFinite(str(e))
                if int(prm["count_num"]) < 1:
                    raise NotFinite(f"count_num {prm['count_num']} < 1 (frame {len(scores) + 1} 개): 정지 영상도 동적으로 판정되므로 기록 안 함")
                out.append((float(move), {"video_results": bool(move), "n_pairs": len(scores), "thres": float(prm["thres"]),
                                          "count_num": int(prm["count_num"])}))
            return out
    elif dim == "aesthetic_quality":
        import clip
        import vbench.aesthetic_quality as M
        aes = Finite(M.get_aesthetic_model(os.path.dirname(paths["aesthetic"])).to(dev), "aesthetic head")   # 파일이 있으므로 받지 않음 (preflight)
        clip_model, _ = clip.load(paths["clip_l14"], device=dev)
        clip_model = Finite(clip_model, "CLIP-L/14")

        def f(ps):
            rs = M.laion_aesthetic(aes, clip_model, ps, dev)[1]
            return [(_finite_score(r["video_results"], dim), {"video_results": float(r["video_results"])}) for r in rs]
    elif dim == "imaging_quality":
        from pyiqa.archs.musiq_arch import MUSIQ
        import vbench.imaging_quality as M
        model = MUSIQ(pretrained_model_path=paths["musiq"])
        model.to(dev)
        model.training = False                                           # 공식 그대로 (eval() 이 아님)
        model = Finite(model, "MUSIQ")

        def f(ps):
            rs = M.technical_quality(model, ps, dev, **kwargs)[1]
            return [(_finite_score(r["video_results"], dim) / 100.0, {"video_results": float(r["video_results"])}) for r in rs]
    else:
        raise SystemExit(f"[vbench_eval] 모르는 차원 {dim}")
    return f


# ---------------------------------------------------------------- 기록
def rec_file(record, dim):
    return os.path.join(record, f"{dim}.jsonl")


def _safe_path(path):
    """쓰기 대상: symlink 가 아니고 realpath 가 허용 root (workdir; 시험 tmp) 아래 (Codex r1)."""
    from utils_local.motive.outpath import check_out
    if os.path.islink(path):
        raise SystemExit(f"[vbench_eval] 쓰기 대상이 symlink: {path}")
    check_out(path, "vbench_eval")
    return path


def heal_tail(path):
    """끊긴 끝 줄 (줄바꿈 없음) 을 잘라냄 → 다음 append 가 깨진 줄 뒤에 붙지 않게 (Codex r1 MINOR)."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return
    with open(_safe_path(path), "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        data = f.seek(0) or f.read()
        f.truncate(data.rfind(b"\n") + 1)


def append_line(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _safe_path(path)
    line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        os.write(fd, line); os.fsync(fd)
    finally:
        os.close(fd)


def good_rows(record, dim, cfp):
    """<record>/<dim>.jsonl + 모든 shard 조각 → {id: 마지막 성한 줄 (cond_fp 가 지금과 같음, score 유한)}."""
    from utils_local.common import shard as SH
    out = {}
    p = rec_file(record, dim)
    for q in [p] + SH.part_paths(p):
        for r in SH.read_jsonl(q):
            i = r.get("id")
            if i in cfp and r.get("cond_fp") == cfp[i] and SH.all_finite(r) and SH.finite_keys(r, ("score",)):
                out[i] = r
    return out


def dd_reuse(dd_record, root, vids, videos, record, cfp, conds, done):
    """motive.dynamic_degree 의 영상 record 를 다시 씀 (같은 RAFT·영상·motive code·VBench dd code (고정 지문) 일 때만) → 기록 줄 수."""
    from utils_local.motive import dynamic_degree as DD
    if vbench_fp("dynamic_degree") != DD_VB_PINNED:
        print(f"[vbench_eval] VBench dynamic_degree code 지문 {vbench_fp('dynamic_degree')} ≠ 고정값 {DD_VB_PINNED} → 재사용 안 함 (새로 계산)", flush=True)
        return 0
    raft_fp = DD.file_fp(wpath(root, "raft"))
    n = 0
    for v in vids:
        if v in done:
            continue
        p = DD.rec_path(dd_record, v)
        r = DD.read_rec(p, {"code": DD.CODE, "raft_fp": raft_fp, "video_sha": DD.video_fp(os.path.join(videos, v))})   # 유한성·0/1 검사 포함
        if r is None:
            continue
        if int(r.get("count_num", 0)) < 1:                                # 직접 계산 경로와 같은 규칙 (Codex r2)
            print(f"[vbench_eval] dynamic_degree {v}: 기존 기록 count_num {r.get('count_num')} < 1 → 재사용 안 함", flush=True)
            continue
        append_line(rec_file(record, "dynamic_degree"), {
            "id": v, "dim": "dynamic_degree", "score": float(r["dynamic"]),
            "native": {"video_results": bool(r["dynamic"]), "n_pairs": len(r["scores"]), "thres": float(r["thres"]), "count_num": int(r["count_num"])},
            "n_frames": None, "src": "motive.dynamic_degree (VBench DynamicDegree, 같은 RAFT)", "src_record": os.path.relpath(p, ROOT),
            "cond": conds[v], "cond_fp": cfp[v]})
        n += 1
    return n


def worker_argv(argv):
    """worker 는 GPU 하나만 봄 → --device cuda:k → cuda (dynamic_degree 와 같은 규칙)."""
    from utils_local.motive.dynamic_degree import worker_argv as w
    return w(argv)


def aggregate(dim, rows):
    """공식 compute_<dim> 의 집계식."""
    s = [r["score"] for r in rows]
    if dim in ("subject_consistency", "background_consistency"):
        nf = [r.get("n_frames") for r in rows]
        if all(isinstance(x, int) and x > 1 for x in nf):
            return float(sum(a * (b - 1) for a, b in zip(s, nf)) / sum(b - 1 for b in nf))
    return float(np.mean(s))


def read_manifest(path, videos):
    """생성 manifest (captions.csv: video, caption) → [(영상 이름, caption)] (manifest 순). 폴더와 다르면 멈춤 (Codex r1)."""
    import csv
    if not os.path.isfile(path):
        raise SystemExit(f"[vbench_eval] manifest 없음: {path}")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows or "video" not in rows[0]:
        raise SystemExit(f"[vbench_eval] manifest 에 video 열이 없거나 비었음: {path}")
    items = [(os.path.basename(r["video"]), (r.get("caption", r.get("prompt")) or "").strip()) for r in rows]
    names = [n for n, _ in items]
    if len(set(names)) != len(names) or any(not n.endswith(".mp4") for n in names):
        raise SystemExit(f"[vbench_eval] manifest video 가 겹치거나 mp4 가 아님: {path}")
    have = sorted(f for f in os.listdir(videos) if f.endswith(".mp4"))
    lack, extra = sorted(set(names) - set(have)), sorted(set(have) - set(names))
    if lack or extra:
        raise SystemExit(f"[vbench_eval] manifest 와 영상 폴더가 다름: 없는 영상 {lack[:3]} ({len(lack)}), manifest 밖 mp4 {extra[:3]} ({len(extra)})")
    return items


def main(argv=None):
    from utils_local.common import multi_gpu as MG
    from utils_local.common import shard as SH
    from utils_local.common.progress import pbar
    from utils_local.motive.common import factory
    from utils_local.motive.outpath import check_no_links, check_out
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos"); ap.add_argument("--captions", help="생성 manifest (record/<setting>/captions.csv)"); ap.add_argument("--out"); ap.add_argument("--record")
    ap.add_argument("--dims", default=",".join(DIMS6))
    ap.add_argument("--ckpt_root", default=os.environ.get("VBENCH_CKPT_ROOT") or os.path.join(ROOT, DEFAULT_CKPT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=1, help="공식 안쪽 함수에 한 번에 넘기는 영상 수 (영상마다 독립 → 같은 값)")
    ap.add_argument("--dd_record", default="", help="motive.dynamic_degree 의 record 폴더 (같은 RAFT·영상·code 면 그 0/1 을 다시 씀)")
    ap.add_argument("--imaging_quality_preprocessing_mode", default="longer", choices=["longer", "shorter", "shorter_centercrop", "None"])
    ap.add_argument("--check_weights", action="store_true", help="가중치가 있는지만 보고 끝 (없으면 exit 1)")
    SH.add_shard_args(ap); MG.add_args(ap)
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    dims = [d for d in a.dims.split(",") if d]
    bad = [d for d in dims if d not in DIMS6] + ([d for d in dims if dims.count(d) > 1][:1])
    if not dims or bad:
        raise SystemExit(f"[vbench_eval] --dims 는 {DIMS6} 중 (겹치지 않게): {a.dims}")
    if a.batch_size < 1:
        raise SystemExit("[vbench_eval] --batch_size ≥ 1")
    root = a.ckpt_root if os.path.isabs(a.ckpt_root) else os.path.join(ROOT, a.ckpt_root)
    if a.check_weights:
        return 1 if report_weights(root, dims) else 0
    for k in ("videos", "captions", "out", "record"):
        if not getattr(a, k):
            raise SystemExit(f"[vbench_eval] --{k} 필요")
    if not os.path.isdir(a.videos):
        raise SystemExit(f"[vbench_eval] 영상 폴더 없음: {a.videos}")
    items = read_manifest(a.captions, a.videos)
    vids = [n for n, _ in items]; caps = dict(items)
    check_out(a.record, "vbench_eval"); check_out(a.out, "vbench_eval")
    fake = os.environ.get("MOTIVE_VBENCH_FACTORY")
    if not fake:
        miss = missing_weights(root, dims)
        if miss:
            report_weights(root, dims, out=sys.stderr)
            print(f"[vbench_eval] 가중치 없음: {miss} → 멈춤 (자동으로 받지 않음)", file=sys.stderr, flush=True); return 2
    os.makedirs(a.record, exist_ok=True)
    check_no_links(a.record, "vbench_eval"); check_no_links(a.out, "vbench_eval")   # 안쪽 symlink 금지 (Codex r1)
    worker = a.num_shards > 1
    if worker and a.device.startswith("cuda:"):
        a.device = "cuda"
    kwargs = {"imaging_quality_preprocessing_mode": a.imaging_quality_preprocessing_mode}
    vsha = {v: file_sha(os.path.join(a.videos, v)) for v in vids}
    wfp = {d: weights_fp(root, d) for d in dims} if not fake else {d: {"fake": fake} for d in dims}
    cfp_code = {d: code_fp(d) for d in dims}
    conds = {d: {v: {"code": CODE, "dim": d, "video_sha256": vsha[v], "weights": wfp[d], "code_fp": cfp_code[d],
                     "kwargs": kwargs if d == "imaging_quality" else {}} for v in vids} for d in dims}
    cfp = {d: {v: cond_fp(conds[d][v]) for v in vids} for d in dims}
    done = lambda d: good_rows(a.record, d, cfp[d])
    if not worker:
        if not fake:                                                     # 공식 custom_input meta (부모만; 영상 목록 확인)
            _vb(root)
            from vbench import VBench
            meta = VBench(vb_device(a.device), None, a.record).build_full_info_json(os.path.abspath(a.videos), "vbench", dims, mode="custom_input")
            got = sorted(os.path.basename(x["video_list"][0]) for x in json.load(open(meta)))
            if got != sorted(vids):
                raise SystemExit(f"[vbench_eval] VBench custom_input 목록이 manifest 와 다름: {len(got)} vs {len(vids)}")
        for d in dims:
            heal_tail(rec_file(a.record, d))
        if a.dd_record and "dynamic_degree" in dims:
            n = dd_reuse(a.dd_record, root, vids, a.videos, a.record, cfp["dynamic_degree"], conds["dynamic_degree"], done("dynamic_degree"))
            print(f"[vbench_eval] dynamic_degree: motive.dynamic_degree record {n} 개 재사용 ({a.dd_record})", flush=True)
    failed = []
    if a.num_gpus > 1:
        if worker:
            raise SystemExit("[vbench_eval] --num_gpus 와 --num_shards 는 함께 쓰지 않음")
        MG.check_num_gpus(a.num_gpus)
        total = len(vids) * len(dims)
        rc = MG.run_on_gpus("utils_local.motive.vbench_eval", worker_argv(argv), a.num_gpus, os.path.join(a.record, "log"),
                            done_fn=lambda: sum(len(done(d)) for d in dims), total=total, desc=f"vbench ×{a.num_gpus}gpu")
        if rc:
            return rc
    else:
        mine = SH.shard_items(vids, a.shard_id, a.num_shards)
        for d in dims:
            have = done(d)
            todo = [v for v in mine if v not in have]
            print(f"[vbench_eval] {d}: {len(mine) - len(todo)} done, {len(todo)} to do -> {a.record}", flush=True)
            if not todo:
                continue
            fn = factory("MOTIVE_VBENCH_FACTORY", load_engine)(d, {"root": root, **{k: wpath(root, k) for k in NEEDS[d]}}, a.device, kwargs)
            dst = SH.part_path(rec_file(a.record, d), a.shard_id, a.num_shards)
            heal_tail(dst)
            bar = pbar(total=len(todo), desc=f"[vbench_eval] {d}", unit="영상")
            for s in range(0, len(todo), a.batch_size):
                chunk = todo[s:s + a.batch_size]
                paths = [os.path.join(a.videos, v) for v in chunk]
                try:
                    res = fn(paths)
                except NotFinite:
                    res = None
                if res is None or len(res) != len(chunk):                    # 묶음 안 실패 → 영상 하나씩 (실패 영상만 빠짐)
                    res = []
                    for v, p in zip(chunk, paths):
                        try:
                            res.append(fn([p])[0])
                        except NotFinite as e:
                            print(f"[vbench_eval] {d} {v}: {e} → 기록 안 함", flush=True); failed.append((d, v)); res.append(None)
                for v, p, r in zip(chunk, paths, res):
                    if r is None:
                        continue
                    score, native = r
                    native = dict(native)
                    nf = native.pop("n_frames", None) if "n_frames" in native else (None if fake else n_frames_of(p))
                    append_line(dst, {"id": v, "dim": d, "score": float(score), "native": native, "n_frames": nf, "src": "vbench",
                                      "cond": conds[d][v], "cond_fp": cfp[d][v]})
                bar.update(len(chunk))
            bar.close()
            del fn
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        if failed:
            print(f"[vbench_eval] 유한하지 않아 기록하지 않은 (차원, 영상) {len(failed)} 개: {failed[:5]}", flush=True)
            return 1
        if worker:
            return 0
    # 부모: 합치기 → 출력
    rows = {}
    for d in dims:
        _safe_path(rec_file(a.record, d))
        miss = SH.merge_jsonl(rec_file(a.record, d), a.num_gpus, vids, key="id", need=("score",),
                              ok=lambda r, d=d: r.get("cond_fp") == cfp[d].get(r.get("id")), remove_parts=True)
        if miss:
            print(f"[vbench_eval] {d}: 점수 없는 영상 {len(miss)} (예 {miss[:3]}) → 같은 명령으로 이어서", flush=True); return 1
        g = done(d)
        rows[d] = [g[v] for v in vids]
    os.makedirs(a.out, exist_ok=True)
    nf = {}
    for d in dims:
        for r in rows[d]:
            if isinstance(r.get("n_frames"), int):
                nf.setdefault(r["id"], r["n_frames"])
    per = [{"video": v, "caption": caps[v], "video_sha256": vsha[v], "n_frames": nf.get(v), **{d: rows[d][i]["score"] for d in dims},
            "src": {d: rows[d][i]["src"] for d in dims}} for i, v in enumerate(vids)]
    for d in ("subject_consistency", "background_consistency"):        # 공식 frame 가중 집계용 frame 수 (dd 재사용 줄에는 없음)
        if d in rows:
            for r in rows[d]:
                if r.get("n_frames") is None:
                    r["n_frames"] = nf.get(r["id"])
    summ = {d: {"score": aggregate(d, rows[d]), "n": len(vids), "src": sorted({r["src"] for r in rows[d]})} for d in dims}
    official = {d: [summ[d]["score"], [{"video_path": os.path.join(a.videos, v), "video_results": rows[d][i]["native"].get("video_results")}
                                       for i, v in enumerate(vids)]] for d in dims}
    cond_all = {d: {k: v for k, v in conds[d][vids[0]].items() if k != "video_sha256"} for d in dims}
    gen = gen_fp(cond_all, {v: vsha[v] for v in vids}, caps)              # 점수·조건 파일을 묶는 세대 지문 (Codex r2)
    for r in per:
        r["gen"] = gen

    def wr(name, txt):
        p = _safe_path(os.path.join(a.out, name))
        tmp = f"{p}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(txt)
        os.replace(tmp, p)
    wr("vbench.json", json.dumps({"dims": summ, "n": len(vids), "cond": cond_all, "video_sha256": {v: vsha[v] for v in vids},
                                  "captions": caps, "gen": gen, "manifest": os.path.abspath(a.captions),
                                  "videos": os.path.abspath(a.videos)}, indent=1, ensure_ascii=False))     # 조건 먼저, 점수 (gen 대조) 뒤
    wr("vbench_per_video.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per))
    wr("vbench_eval_results.json", json.dumps(official, indent=1, ensure_ascii=False))
    print("[Done] vbench " + " ".join(f"{d}={summ[d]['score']:.4f}" for d in dims) + f" (n {len(vids)}) -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
