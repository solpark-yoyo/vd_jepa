"""영상별 물리 위반 점수 (violation_pair_accuracy · physics_iq_best_of_n · verifier_time_cost 공용). 점수는 모두 클수록 위반.

metric
  geo_dinov2 · geo_dinov3 · geo_cornet · geo_vonenet   GeoPhys 공식 code (baselines/GeoPhys) 의 frame 읽기·전처리·forward 그대로 (최대 60 frame).
        npz: layer·prep 마다 Gram (atom: flat·mean·cls), --tokens 1 이면 token step (공식 store 와 같은 값). csv 열 = "<layer>|<prep>|<signal>" (atom mean = frame 하나 → 벡터 하나) 와 "…|flat" (patch token 을 이어 붙인 벡터)
        ( 공식 gram_signals; 클수록 위반으로 읽음).
        Gram 은 공식과 같이 float32. 공식과 다른 점: 가중치를 로컬에서 읽음 (dinov3 는 gated 라 폴더가 없으면 exit 4), VOneNet 은 공식 문서대로 ResNet-50 ImageNet fallback.
  videomae   VideoMAE-large pretrain (MCG-NJU, decoder 포함): 전체에서 고르게 16 frame, tube mask 0.9, 고정 mask 4 개의 복원 손실 (norm-pix MSE) 평균.
        논문이 설정을 적지 않아 우리가 정한 값 (재현이 아님).
  wm_vitg · wm_vitl   WMReward 공식 compute_wmreward.py 설정 (≤ 49 frame 고르게, 256², window 16, context 8, stride 8, mean, seed 42). ViT-g = 공식 기본.
  voe   ours (VoE): 영상 전체, 24 fps 로 다시 고른 열, 간격 step, 16 frame window (4 칸씩), context 4·8·12 의 tubelet 오차 최댓값 (원래 값).
        step = 4 가 기본이고, 목록에서 가장 짧은 영상이 window 하나를 만들 수 있는 가장 큰 값 (≤ 4) 으로 줄임 (예 LikePhys 약 2 초). csv 열 s4·s8·s12·voe_mean.

출력 <out>/<metric>/items/<이름>.npz (영상마다 하나 = 이어 하기 단위; 내용 sha256·조건 확인) · condition.json · 끝에 <out>/<metric>.csv (목록 순서).
--batch_size = 미리 decode 하는 영상 수 (GPU 계산은 영상 하나씩 → batch·shard·--num_gpus 와 무관하게 같은 값).
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import urllib.parse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CKPT = os.path.join(ROOT, "ckpt", "original_ckpt", "evaluator")
GEO = os.path.join(ROOT, "baselines", "GeoPhys")
METRICS = ("geo_dinov2", "geo_dinov3", "geo_cornet", "geo_vonenet", "videomae", "wm_vitl", "wm_vitg", "voe")
GEO_LAYERS = {"dinov2": ["12"], "dinov3": ["12", "18"], "cornet": ["V1", "IT"], "vonenet": ["vone_block"]}
GEO_INIT_SEED = GEO_FORWARD_SEED = 0
GEO_SIGNALS = ("curv", "angcons", "speedstd", "accel", "prederr")
CODE_VER = 1
N_MASKS, MASK_RATIO, VMAE_T = 4, 0.9, 16


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def geophys():
    for d in (GEO, os.path.join(ROOT, "baselines", "CORnet"), os.path.join(ROOT, "baselines", "vonenet")):
        if not os.path.isdir(d):
            raise SystemExit(f"[score] 공식 code 없음: {d}")
        if d not in sys.path:
            sys.path.insert(0, d)
    import geophys as G  # noqa: F401
    from geophys import backbones, extract, signals
    return backbones, extract, signals


# ------------------------------------------------------------------ scorer 들: load (CPU decode) → run (GPU) → {이름: 배열·값}
class GeoScorer:
    def __init__(self, name, device="cuda", preps=("direct", "hf"), tokens=False):
        self.name, self.device, self.preps, self.tokens = name, device, preps, tokens
        self.B, self.E, self.S = geophys()
        import torch
        import transformers
        if name in ("dinov2", "dinov3"):
            d = os.path.join(CKPT, "geophys", "dinov2-large" if name == "dinov2" else "dinov3-vitl16-pretrain-lvd1689m")
            if not os.path.isfile(os.path.join(d, "config.json")):
                print(f"[score] {name} 가중치 없음 ({d}) — DINOv3 는 gated", file=sys.stderr, flush=True); raise SystemExit(4)
            orig = transformers.AutoModel.from_pretrained
            transformers.AutoModel.from_pretrained = lambda repo, **kw: orig(d, local_files_only=True)   # 공식 repo 이름 → 로컬 폴더
            try:
                self.ext = self.B.get_backbone(name, device)
            finally:
                transformers.AutoModel.from_pretrained = orig
        else:
            os.environ["TORCH_HOME"] = os.path.join(CKPT, "geophys", "torch_home")   # torch hub 가중치를 로컬에서 (CORnet-S · ResNet-50)
            for f in ("cornet_s-1d3f7974.pth",) if name == "cornet" else ("resnet50-0676ba61.pth",):
                if not os.path.isfile(os.path.join(os.environ["TORCH_HOME"], "hub", "checkpoints", f)):
                    raise SystemExit(f"[score] {name} 가중치 없음: {f}")
            torch.hub.set_dir(os.path.join(os.environ["TORCH_HOME"], "hub"))
            np.random.seed(GEO_INIT_SEED); torch.manual_seed(GEO_INIT_SEED)      # VOneNet Gabor 채널 선택이 무작위 초기화 → 실행·shard 와 무관하게 고정
            os.environ["GEOPHYS_SEED"] = str(GEO_FORWARD_SEED)                    # 공식 _forward 의 VOneNet noise seed (env 로 바뀌지 않게)
            if name == "vonenet":
                import vonenet
                orig = vonenet.get_model

                def get_model(*a, pretrained=True, **kw):
                    if pretrained:
                        raise RuntimeError("공식 VOneNet checkpoint 는 받지 않음 (공식 fallback 사용)")
                    return orig(*a, pretrained=False, **kw)
                vonenet.get_model = get_model
            self.ext = self.B.get_backbone(name, device)
        self.layers = GEO_LAYERS[name]

    def decode(self, path):
        fr = self.B.load_frames(path)
        if len(fr) < 4:
            raise RuntimeError(f"{path}: frame {len(fr)} 개")
        return fr

    def prep(self, fr):
        return {p: self.B.prep_frames(fr, p) for p in self.preps}

    def load(self, path):
        return self.prep(self.decode(path))

    def run(self, inp):
        import torch
        out = {"n_frames": np.array(len(next(iter(inp.values()))))}
        for p, fx in inp.items():
            pooled, toks = self.E._forward(self.ext, fx, self.device)
            for L in self.layers:
                for at in self.ext.ATOMS:
                    z = pooled[L][at]; out[f"gram|{L}|{p}|{at}"] = (z @ z.T).float().cpu().numpy()
                if not self.tokens:
                    continue
                tok = toks[L]                                         # 아래는 공식 extract.extract 의 token step 과 같은 식
                for var in ("raw", "l2"):
                    zz = tok if var == "raw" else tok / (tok.norm(dim=-1, keepdim=True) + 1e-8)
                    v = zz[1:] - zz[:-1]; sq = (v * v).sum(-1); dt = (v[:-1] * v[1:]).sum(-1)
                    out[f"sq|{L}|{p}|{var}"] = sq.T.cpu().numpy().astype(np.float32); out[f"dot|{L}|{p}|{var}"] = dt.T.cpu().numpy().astype(np.float32)
                    if var == "raw":
                        mu = sq.sqrt().mean(0, keepdim=True) + 1e-8
                        out[f"sq|{L}|{p}|spd"] = (sq / mu ** 2).T.cpu().numpy().astype(np.float32)
                        out[f"dot|{L}|{p}|spd"] = (dt / mu ** 2).T.cpu().numpy().astype(np.float32)
        return out

    def row(self, z):
        r = {}
        for k in z.files if hasattr(z, "files") else z:
            if k.startswith("gram|") and k.rsplit("|", 1)[1] in ("mean", "flat"):
                _, L, p, at = k.split("|"); sfx = "" if at == "mean" else "|flat"; G = np.array(z[k], np.float64); G = G[None]
                with np.errstate(all="ignore"):
                    s = self_signals(G)
                for n in GEO_SIGNALS:
                    r[f"{L}|{p}|{n}{sfx}"] = float(s[n][0])
        return r


def self_signals(G):
    """공식 gram_signals 에서 우리가 쓰는 5 신호 (T × T Gram)."""
    _, _, S = geophys()
    return S.gram_signals(G, ars=[])


class VideoMAEScorer:
    def __init__(self, device="cuda"):
        import torch
        from transformers import VideoMAEForPreTraining
        d = os.path.join(CKPT, "videomae", "videomae-large")
        self.m, info = VideoMAEForPreTraining.from_pretrained(d, local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise SystemExit(f"[score] VideoMAE ckpt 에 key 없음 (decoder?): {info['missing_keys'][:5]}")
        self.m = self.m.eval().to(device); self.device = device
        n, g = 196, torch.Generator().manual_seed(0)
        k = int(n * MASK_RATIO); ms = []
        for _ in range(N_MASKS):
            m = torch.zeros(n, dtype=torch.bool); m[torch.randperm(n, generator=g)[:k]] = True; ms.append(m.repeat(VMAE_T // 2))
        self.mask = torch.stack(ms).to(device)

    def decode(self, path):
        from decord import VideoReader
        vr = VideoReader(path); idx = np.linspace(0, len(vr) - 1, VMAE_T).round().astype(int)
        return vr.get_batch(idx).asnumpy()

    def load(self, path):
        return self.prep(self.decode(path))

    def prep(self, arr):
        from torchvision.transforms.functional import center_crop, resize
        from torchvision.transforms import InterpolationMode
        import torch
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255
        x = center_crop(resize(x, 224, InterpolationMode.BICUBIC, antialias=True), [224, 224])
        return (x - torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)

    def run(self, x):
        import torch
        with torch.no_grad():
            v = x.to(self.device).unsqueeze(0).expand(N_MASKS, -1, -1, -1, -1)
            return {"score": np.array(float(self.m(v, bool_masked_pos=self.mask).loss))}

    def row(self, z):
        return {"score": float(z["score"])}


class WMScorer:
    def __init__(self, size, device="cuda"):
        import copy
        import torch
        from utils_local.physical_aware import wmreward_bon as W
        self.W, self.device = W, device
        self.wm, backbones, _ = W.load_official()
        if size == "vitl":
            self.models = W.build_models(backbones, device=device)
        else:
            path = os.path.join(CKPT, "wmreward", "vitg.pt")
            if not os.path.isfile(path):
                raise SystemExit(f"[score] ViT-g 가중치 없음: {path}")
            orig = torch.hub.load_state_dict_from_url
            seen = {}

            def local_url(url, *a, map_location=None, **kw):
                if not url.endswith("/vitg.pt"):
                    raise SystemExit(f"[score] 예상 밖 URL {url} (내려받지 않음)")
                sd = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                seen["sd"] = {k: dict(sd[k]) for k in ("encoder", "predictor")}
                return sd
            torch.hub.load_state_dict_from_url = local_url
            try:
                enc, pred = backbones.vjepa2_vit_giant(pretrained=True)
            finally:
                torch.hub.load_state_dict_from_url = orig
            for n, m in (("encoder", enc), ("predictor", pred)):     # 공식은 strict=False → 빠진 key 확인
                miss = set(m.state_dict()) - set(backbones._clean_backbone_key(dict(seen["sd"][n])))
                if miss:
                    raise SystemExit(f"[score] ViT-g {n} 에 key 없음: {sorted(miss)[:3]}")
            self.models = [m.to(device).eval() for m in (enc, copy.deepcopy(enc), pred)]
        self.wm.set_deterministic(42)

    def decode(self, path):
        return self.wm.get_video(path, max_frames=49)

    def load(self, path):
        return self.prep(self.decode(path))

    def prep(self, arr):
        import torch
        from torchvision.transforms.functional import resize
        v = torch.from_numpy(arr).permute(3, 0, 1, 2).float()   # compute_wmreward.load_video_as_tensor 와 같은 줄
        v = resize(v.permute(1, 0, 2, 3), [256, 256]).permute(1, 0, 2, 3)
        return ((v / 127.5) - 1.0).unsqueeze(0)

    def run(self, x):
        import torch
        enc, tgt, pred = self.models
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            l = self.wm.compute_vjepa_loss_sliding_window(
                video_tensor=x.to(self.device), encoder=enc, target_encoder=tgt, predictor=pred, img_size=256, window_size=16, loss_exp=2,
                masking_mode="causal", context_frames=8, is_vae_output=True, seed=42, stride=8, mode="mean")
        return {"score": np.array(float(l))}

    def row(self, z):
        return {"score": float(z["score"])}


class VoEScorer:
    FPS = 24.0

    def __init__(self, step, device="cuda", batch=8):
        from utils_local.physical_aware import wmreward_bon as W
        from utils_local.physical_aware.vjepa_proxy import extract as X
        self.W, self.X, self.device, self.step, self.batch = W, X, device, step, batch
        X.use("v2")
        X.CONFIGS = [(f"s{step}f_c{c}", step, False, ("causal", c)) for c in (4, 8, 12)]
        self.wm, backbones, _ = W.load_official()
        self.models = W.build_models(backbones, device=device)

    @staticmethod
    def n24(path):
        from decord import VideoReader
        from utils_local.physical_aware.vjepa_proxy.extract import resample_idx
        vr = VideoReader(path)
        return len(resample_idx(len(vr), fps_of(vr, path), VoEScorer.FPS))

    def prep(self, fr):
        return fr

    def load(self, path):
        return self.decode(path)

    def decode(self, path):
        from decord import VideoReader
        from utils_local.physical_aware.vjepa_proxy.extract import resample_idx
        from PIL import Image
        vr = VideoReader(path); idx = resample_idx(len(vr), fps_of(vr, path), self.FPS)
        return [Image.fromarray(f) for f in vr.get_batch(idx).asnumpy()]

    def run(self, fr):
        import torch
        X = self.X
        v = self.W.frames_to_tensor(fr).to(self.device)
        x = self.wm.build_pt_video_transform(256)(((v + 1.0) * 127.5)[0].permute(1, 0, 2, 3)).to(torch.float32)
        j = X.Job("v", x, "")
        ws = X.windows(j.n, self.step)
        if not ws:
            raise RuntimeError(f"frame {j.n} 개 (24 fps) 로 16 frame window 를 못 만듦 (step {self.step})")
        for i in range(0, len(ws), self.batch):
            X.run_batch(self.models, [(j, self.step, False, w) for w in ws[i:i + self.batch]], self.device)
        out = {}
        for c in (4, 8, 12):
            e = np.stack([j.out[f"s{self.step}f_c{c}"]["err"][w] for w in ws]).astype(np.float64)      # [W, P, 16, 16]
            out[f"s{c}"] = np.array(e.mean((2, 3)).max()); out[f"err_c{c}"] = e.mean((2, 3)).astype(np.float32)
        out["n_windows"] = np.array(len(ws))
        return out

    def row(self, z):
        s = [float(z[f"s{c}"]) for c in (4, 8, 12)]
        return {"s4": s[0], "s8": s[1], "s12": s[2], "voe_mean": float(np.mean(s))}


def make_scorer(metric, device="cuda", step=4, preps=("direct", "hf"), tokens=False):
    if metric.startswith("geo_"):
        return GeoScorer(metric[4:], device, preps, tokens)
    if metric == "videomae":
        return VideoMAEScorer(device)
    if metric == "voe":
        return VoEScorer(step, device)
    return WMScorer(metric[3:], device)


# ------------------------------------------------------------------ 실행
def read_list(path):
    with open(path, newline="", encoding="utf-8") as f:
        v = [r["video"] for r in csv.DictReader(f)]
    if not v or len(set(v)) != len(v):
        raise SystemExit(f"[score] {path}: 비었거나 video 중복")
    return v


def item_name(v):
    return urllib.parse.quote(v, safe="") + ".npz"          # 되돌릴 수 있는 이름 (겹치지 않음)


def item_path(a, v):
    return os.path.join(a.out, a.metric, "items", item_name(v))


def need_keys(a):
    if not a.metric.startswith("geo_"):
        return {"videomae": ["score"], "voe": ["s4", "s8", "s12", "n_windows"]}.get(a.metric, ["score"])
    atoms = ["flat", "mean"] + (["cls"] if a.metric in ("geo_dinov2", "geo_dinov3") else [])
    out = [f"gram|{L}|{p}|{at}" for L in GEO_LAYERS[a.metric[4:]] for p in a.preps.split(",") for at in atoms]
    return out + ([f"{k}|{L}|{p}|{v}" for k in ("sq", "dot") for L in GEO_LAYERS[a.metric[4:]] for p in a.preps.split(",") for v in ("raw", "l2", "spd")] if a.tokens else [])


def item_ok(a, v, sha=None):
    try:
        with np.load(item_path(a, v), allow_pickle=False) as z:
            return set(need_keys(a)) <= set(z.files) and str(z["video"]) == v and (sha is None or str(z["video_sha"]) == sha) and all(
                np.all(np.isfinite(z[k])) for k in z.files if z[k].dtype.kind == "f" and k not in ("row",))
    except Exception:
        return False


def voe_step(vids, root):
    """목록에서 가장 짧은 영상으로 정함. decord 를 CUDA 초기화 전에 쓰면 segfault / 'random_device could not be read' 가 남 (A6000 2026-12-02 에 두 번) → 따로 process 에서."""
    import subprocess
    r = subprocess.run([sys.executable, "-c", "import sys, json; from utils_local.physical_aware.detection_metric.score import VoEScorer; "
                        "print('N24', min(VoEScorer.n24(p) for p in json.load(sys.stdin)))"], input=json.dumps([os.path.join(root, v) for v in vids]),
                       capture_output=True, text=True, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode:
        raise SystemExit(f"[score] voe_step 실패: {r.stderr[-500:]}")
    n = int(r.stdout.split("N24")[1])
    for s in (4, 3, 2, 1):
        if len(range(0, n, s)) >= 16:
            return s
    raise SystemExit(f"[score] voe: 가장 짧은 영상 24 fps 기준 {n} frame < 16")


def ckpt_id(p):
    """가중치 전체 sha256. 큰 파일은 느린 /mnt 에서 수 분 → 크기·mtime_ns 가 같으면 기록 (workdir/online/_cache/ckpt_sha256.json) 을 씀."""
    cp = os.path.join(ROOT, "workdir", "online", "_cache", "ckpt_sha256.json"); st = os.stat(p); k = f"{os.path.relpath(p, ROOT)}:{st.st_size}:{st.st_mtime_ns}"
    try:
        d = json.load(open(cp))
    except (OSError, ValueError):
        d = {}
    if k not in d:
        d[k] = file_sha(p); os.makedirs(os.path.dirname(cp), exist_ok=True); t = f"{cp}.tmp.{os.getpid()}"
        json.dump(d, open(t, "w"), indent=1); os.replace(t, cp)
    return d[k]


def fps_of(vr, path):
    f = float(vr.get_avg_fps())
    if not np.isfinite(f) or f <= 0:
        raise RuntimeError(f"[score] {path}: fps {f}")
    return f


def ckpt_files(m):
    from utils_local.physical_aware.wmreward_bon import VITL_LOCAL
    th = os.path.join(CKPT, "geophys", "torch_home", "hub", "checkpoints")
    return {"geo_dinov2": [os.path.join(CKPT, "geophys/dinov2-large/model.safetensors")], "geo_dinov3": [os.path.join(CKPT, "geophys/dinov3-vitl16-pretrain-lvd1689m/model.safetensors")],
            "geo_cornet": [os.path.join(th, "cornet_s-1d3f7974.pth")], "geo_vonenet": [os.path.join(th, "resnet50-0676ba61.pth")],
            "videomae": [os.path.join(CKPT, "videomae/videomae-large/model.safetensors")], "wm_vitg": [os.path.join(CKPT, "wmreward/vitg.pt")],
            "wm_vitl": [VITL_LOCAL], "voe": [VITL_LOCAL]}[m]


def condition(a, vids):
    import subprocess
    c = {"code_ver": CODE_VER, "metric": a.metric, "ckpt": [[os.path.relpath(p, ROOT), os.path.getsize(p), ckpt_id(p)] for p in ckpt_files(a.metric)]}
    if a.metric.startswith("geo_"):
        c.update(preps=a.preps, tokens=a.tokens, init_seed=GEO_INIT_SEED, forward_seed=GEO_FORWARD_SEED, layers=GEO_LAYERS[a.metric[4:]],
                 geophys_commit=subprocess.run(["git", "-C", GEO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    elif a.metric == "voe":
        c.update(step=a.voe_step, base_fps=VoEScorer.FPS, window=16, wstride=4, contexts=[4, 8, 12])
    elif a.metric == "videomae":
        c.update(n_masks=N_MASKS, mask_ratio=MASK_RATIO, frames=VMAE_T)
    else:
        c.update(protocol="compute_wmreward.py: 49 frames, 256, window 16, ctx 8, stride 8, mean, seed 42")
    return c


def check_condition(a, vids):
    d = os.path.join(a.out, a.metric); os.makedirs(os.path.join(d, "items"), exist_ok=True)
    p = os.path.join(d, "condition.json"); c = json.loads(json.dumps(condition(a, vids)))
    if os.path.exists(p):
        old = json.load(open(p))
        if old != c:
            raise SystemExit(f"[score] {p} 와 설정이 다름 → 다른 --out 을 쓰거나 지우고 다시\n{old}\n{c}")
    else:
        t = f"{p}.tmp.{os.getpid()}"; json.dump(c, open(t, "w"), indent=1); os.replace(t, p)


def write_csv(a, vids):
    sc = {"geo": GeoScorer, "vid": VideoMAEScorer, "wm_": WMScorer, "voe": VoEScorer}[a.metric[:3]]
    rows = []
    for v in vids:
        with np.load(item_path(a, v), allow_pickle=False) as z:
            rows.append({"video": v, **sc.row(None, z)})
    p = os.path.join(a.out, f"{a.metric}.csv"); t = f"{p}.tmp.{os.getpid()}"
    with open(t, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(t, p); print(f"[score] {a.metric}: {len(rows)} 영상 → {p}", flush=True)


def run(a, vids):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from utils_local.common.progress import pbar
    from utils_local.common.shard import shard_items
    mine = shard_items(vids, a.shard_id, a.num_shards)
    shas = {v: file_sha(os.path.join(a.data_root, v)) for v in pbar(mine, desc="sha", unit="video")}
    left = [v for v in mine if not item_ok(a, v, shas[v])]
    print(f"[score] {a.metric} shard {a.shard_id}/{a.num_shards}: {len(mine)} 영상, 남은 {len(left)}", flush=True)
    if not left:
        return 0
    if os.path.exists(os.path.join(a.out, f"{a.metric}.csv")):       # shard 로 직접 다시 계산할 때도 옛 csv 를 남기지 않음 (모든 shard 뒤 같은 명령을 --num_shards 1 로 부르면 다시 씀)
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(a.out, f"{a.metric}.csv"))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    sc = make_scorer(a.metric, a.device, a.voe_step, tuple(a.preps.split(",")), bool(a.tokens))
    bar = pbar(total=len(mine), initial=len(mine) - len(left), desc=f"{a.metric} s{a.shard_id}", unit="video")
    with ThreadPoolExecutor(max(1, a.batch_size)) as ex:
        for i in range(0, len(left), a.batch_size):
            chunk = left[i:i + a.batch_size]
            for v, inp in zip(chunk, ex.map(lambda v: sc.load(os.path.join(a.data_root, v)), chunk)):
                out = sc.run(inp)
                bad = [k for k, x in out.items() if not np.all(np.isfinite(x))]
                if bad:
                    raise RuntimeError(f"[score] {v}: 유한하지 않은 값 {bad[:3]}")
                p = item_path(a, v); t = f"{p}.tmp.{os.getpid()}.npz"
                np.savez(t, video=np.array(v), video_sha=np.array(shas[v]), **out); os.replace(t, p); bar.update(1)
    bar.close()
    return 0


def main(argv=None):
    from utils_local.common import multi_gpu as MG
    from utils_local.common.shard import add_shard_args, check_shard
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", required=True, choices=METRICS); ap.add_argument("--list", required=True, help="csv (열 video = --data_root 아래 상대 경로)")
    ap.add_argument("--data_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=4, help="미리 decode 하는 영상 수 (GPU 는 영상 하나씩)")
    ap.add_argument("--preps", default="direct,hf"); ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--voe_step", type=int, default=0, help="0 = 목록에서 자동"); ap.add_argument("--device", default="cuda")
    MG.add_args(ap); add_shard_args(ap)
    a = ap.parse_args(argv); check_shard(a.shard_id, a.num_shards)
    if a.device != "cuda":
        raise SystemExit("[score] --device 는 cuda 만 (공식 WMReward 가 기본 cuda 장치를 씀; GPU 는 CUDA_VISIBLE_DEVICES 로)")
    if a.batch_size < 1 or not set(a.preps.split(",")) <= {"direct", "hf"}:
        raise SystemExit("[score] --batch_size ≥ 1, --preps 는 direct,hf")
    if not os.path.realpath(a.out).startswith(os.path.join(os.path.realpath(ROOT), "workdir") + os.sep):
        raise SystemExit(f"[score] 결과는 {ROOT}/workdir 안: {a.out}")
    vids = read_list(a.list)
    miss = [v for v in vids if not os.path.isfile(os.path.join(a.data_root, v))]
    if miss:
        raise SystemExit(f"[score] 영상 없음 {len(miss)} 개: {miss[:3]}")
    if a.metric == "voe" and not a.voe_step:
        a.voe_step = voe_step(vids, a.data_root); argv += ["--voe_step", str(a.voe_step)]
    need = [p for p in ckpt_files(a.metric) if not os.path.exists(p)]
    if need:
        print(f"[score] {a.metric} 가중치 없음: {need}", file=sys.stderr, flush=True); return 4
    check_condition(a, vids)
    if a.num_shards == 1:                                     # 다시 계산할 영상이 있으면 옛 csv 를 먼저 없앰 (중간에 끊겨도 table 이 옛 점수를 읽지 않게)
        p = os.path.join(a.out, f"{a.metric}.csv")
        if os.path.exists(p) and any(not item_ok(a, v, file_sha(os.path.join(a.data_root, v))) for v in vids):
            os.remove(p)
    if a.num_gpus > 1:
        rc = MG.run_on_gpus("utils_local.physical_aware.detection_metric.score", argv, a.num_gpus, os.path.join(a.out, a.metric, "log"),
                            done_fn=lambda: sum(os.path.exists(item_path(a, v)) for v in vids), total=len(vids), desc=f"{a.metric} ×{a.num_gpus}gpu")
        if rc:
            return rc
    else:
        rc = run(a, vids)
        if rc or a.num_shards > 1:
            return rc
    bad = [v for v in vids if not item_ok(a, v)]
    if bad:
        print(f"[score] 빠진 영상 {len(bad)} 개: {bad[:3]}", file=sys.stderr, flush=True); return 3
    write_csv(a, vids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
