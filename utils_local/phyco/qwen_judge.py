"""Qwen2.5-VL 물리 judge: video [0,1] frame → r = ζ_yes − ζ_no (마지막 위치 logit). 미분 가능 (S2 reward 최적화에 씀).

전처리 (학습·평가·reward 모두 이 한 함수; train/test 가 같게):
  frames01 [B, T, 3, H, W] (float, [0,1]) → bilinear resize (align_corners=False, antialias=False) 로 (rh, rw) (28 의 배수) →
  CLIP mean/std 정규화 → HF Qwen2VLVideoProcessor._preprocess 와 같은 patch 순서로 [B·grid_t·gh·gw, 3·2·14·14].
  T 가 홀수면 마지막 frame 반복 (HF 와 같음). HF resize (bicubic) 는 쓰지 않음: 미분 가능해야 하고 학습·reward 가 같은 식이어야 함.
질문 하나 = sequence 하나. B video × Q 질문 → B·Q sequence (video patch 는 질문마다 복제). padding 은 왼쪽 → logit[:, -1].
"""
import os

import torch
import torch.nn.functional as F

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
PATCH, TPATCH, MERGE = 14, 2, 2
SYSTEM = "You are a careful physics judge for videos."
PC_QUESTION = ("Does this video follow physical commonsense, i.e. objects move, collide, deform and interact as they would in the "
               "real world, without impossible motion, vanishing or morphing? Answer Yes or No.")


def check_out(path, what="출력"):
    """쓰기 경로는 ROOT (실행 위치) 의 workdir/·ckpt/lora_ckpt/·datasets/ 아래만 (결과가 엉뚱한 곳에 쓰이지 않게). 아니면 멈춤."""
    rp = os.path.realpath(path)
    ok = [os.path.realpath(os.path.join(os.getcwd(), d)) + os.sep for d in ("workdir", os.path.join("ckpt", "lora_ckpt"), "datasets")]
    ok += [os.path.realpath(d) + os.sep for d in os.environ.get("PHYCO_EXTRA_OUT", "").split(":") if d]     # 시험용 (pytest tmp)
    if not any((rp + os.sep).startswith(o) for o in ok):
        raise SystemExit(f"[phyco] {what} 경로가 workdir/·ckpt/lora_ckpt/·datasets/ 밖: {path} (ROOT 에서 실행)")
    return path


def rule_question(rule):
    return f"Does this video satisfy the following physical statement: \"{rule.strip()}\"? Answer Yes or No."


def check_size(rh, rw):
    f = PATCH * MERGE
    if rh % f or rw % f:
        raise ValueError(f"judge 해상도 {rh}x{rw} 는 {f} 의 배수여야 함")


def resize01(frames01, rh, rw):
    """[B, T, 3, H, W] → [B, T, 3, rh, rw] (미분 가능)."""
    B, T, C, H, W = frames01.shape
    x = frames01.reshape(B * T, C, H, W)
    if (H, W) != (rh, rw):
        x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False, antialias=False)
    return x.reshape(B, T, C, rh, rw)


def to_patches(frames01, rh, rw):
    """frames01 [B, T, 3, H, W] in [0,1] → (pixel_values_videos [B·N, 1176], grid_thw LongTensor [B, 3]). 미분 가능."""
    check_size(rh, rw)
    x = resize01(frames01, rh, rw)
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    x = (x - mean) / std
    if x.shape[1] % TPATCH:
        x = torch.cat([x, x[:, -1:].repeat(1, TPATCH - x.shape[1] % TPATCH, 1, 1, 1)], dim=1)
    B, T, C = x.shape[:3]
    gt, gh, gw = T // TPATCH, rh // PATCH, rw // PATCH
    x = x.view(B, gt, TPATCH, C, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    x = x.reshape(B * gt * gh * gw, C * TPATCH * PATCH * PATCH)
    grid = torch.tensor([[gt, gh, gw]] * B, dtype=torch.long, device=x.device)
    return x, grid


def chat_text(processor, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def answer_ids(tok):
    """"Yes"·"No" 첫 token id (assistant 첫 token; 공백 없음)."""
    y = tok.encode("Yes", add_special_tokens=False); n = tok.encode("No", add_special_tokens=False)
    if len(y) != 1 or len(n) != 1:
        raise RuntimeError(f"Yes/No 가 token 하나가 아님: {y} {n}")
    return y[0], n[0]


class Judge:
    """model·processor 묶음. reward(frames01, questions) → [B, Q] (ζ_yes − ζ_no)."""

    def __init__(self, ckpt, lora=None, device="cuda", dtype=torch.bfloat16, rh=252, rw=448, fps=2.0, attn="sdpa"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(ckpt, torch_dtype=dtype, local_files_only=True,
                                                                         attn_implementation=attn).to(device)
        if lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora, is_trainable=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device, self.dtype, self.rh, self.rw, self.fps = torch.device(device), dtype, rh, rw, fps
        self.yes, self.no = answer_ids(self.processor.tokenizer)
        self._tok_cache = {}

    def text_inputs(self, questions, grid_t):
        """질문 목록 → (input_ids, attention_mask) (video token 수 = grid_t·gh·gw / 4; 왼쪽 padding). 같은 (질문, grid) 는 cache."""
        gh, gw = self.rh // PATCH, self.rw // PATCH
        n_tok = grid_t * gh * gw // (MERGE * MERGE)
        vid = self.processor.video_token if hasattr(self.processor, "video_token") else "<|video_pad|>"
        texts = []
        for q in questions:
            t = chat_text(self.processor, q)
            if t.count(vid) != 1:
                raise RuntimeError(f"chat template 안 video token 수가 1 이 아님: {t.count(vid)}")
            texts.append(t.replace(vid, vid * n_tok))
        enc = self.processor.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc["input_ids"], enc["attention_mask"]

    def logits_pair(self, model, frames01, questions, spg=None):
        """frames01 [B, T, 3, H, W] ([0,1], grad 가능), questions: 길이 B·Q 아닌 Q 개 (모든 video 에 같은 질문) 또는
        list of list (video 마다 질문 목록, 길이 같음) → (ζ_yes, ζ_no) 각 [B, Q] (float32).
        spg: video 마다 temporal grid 한 칸의 초 (= 2 × 뽑은 frame 사이 실제 간격) [B]; None 이면 2 / self.fps."""
        B = frames01.shape[0]
        qs = [list(questions)] * B if isinstance(questions[0], str) else [list(q) for q in questions]
        Q = len(qs[0])
        if any(len(q) != Q for q in qs):
            raise ValueError("video 마다 질문 수가 같아야 함")
        pix, grid = to_patches(frames01.to(self.device, torch.float32), self.rh, self.rw)
        n_per = int(grid[0].prod())
        pix = pix.view(B, n_per, -1)
        pix = pix[:, None].expand(B, Q, n_per, pix.shape[-1]).reshape(B * Q * n_per, -1).to(self.dtype)
        grid = grid[:, None].expand(B, Q, 3).reshape(B * Q, 3)
        flat_q = [q for row in qs for q in row]
        sp = torch.full((B,), TPATCH / self.fps) if spg is None else torch.as_tensor(spg, dtype=torch.float32).view(B)
        sp = sp[:, None].expand(B, Q).reshape(B * Q).to(self.device)
        ids, am = self.text_inputs(flat_q, int(grid[0, 0]))
        out = model(input_ids=ids.to(self.device), attention_mask=am.to(self.device), pixel_values_videos=pix,
                    video_grid_thw=grid, second_per_grid_ts=sp,
                    use_cache=False, logits_to_keep=1)
        lg = out.logits[:, -1].float()
        return lg[:, self.yes].view(B, Q), lg[:, self.no].view(B, Q)

    def reward(self, frames01, questions, grad=False, model=None, spg=None):
        with torch.set_grad_enabled(grad):
            zy, zn = self.logits_pair(model or self.model, frames01, questions, spg=spg)
        return zy - zn


def vid_fp(path):
    """영상 파일 지문 = 크기 + mtime_ns + 앞뒤 1 MiB sha256 (wan.file_fp). 전체 hash 는 수만 영상·느린 /mnt 에서 너무 비쌈 →
    mtime 으로 교체를 잡음 (같은 크기·같은 앞뒤·같은 mtime 으로 가운데만 바뀌는 경우는 잡지 못함; 받은 data 는 고치지 않으므로 받아들임)."""
    from utils_local.jepa_reward.wan import file_fp
    st = os.stat(path)
    return f"{st.st_size}:{st.st_mtime_ns}:{file_fp(path)}"


def spg_of(n_src, fps_src, n):
    """원 영상 n_src frame (fps_src) 에서 처음·끝 포함 고르게 n 장 → temporal grid 한 칸의 초 = 2 × (n_src−1)/fps_src/(n−1)."""
    return TPATCH * (max(n_src, 2) - 1) / float(fps_src) / max(n - 1, 1)


def load_frames(path, n):
    """mp4 → ([n, 3, H, W] float [0,1], spg). decord, 처음·끝 포함 고르게 n 장, 원 크기 (resize 는 resize01)."""
    import decord
    import numpy as np
    vr = decord.VideoReader(path, ctx=decord.cpu(0))
    L = len(vr)
    idx = np.linspace(0, L - 1, num=n).round().astype(np.int64)
    arr = vr.get_batch(idx.tolist()).asnumpy()                     # [n, H, W, 3] uint8
    fps = float(vr.get_avg_fps())
    import math
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps 가 유한한 양수가 아님 ({fps}): {path}")
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0, spg_of(L, fps, n)


def cache_frames(path, n, rh, rw, cache_dir):
    """judge 학습·평가용: load_frames → resize01 (to_patches 와 같은 식) → uint8 저장 (+ spg). 다음부터 읽기만. 반환 ([n, 3, rh, rw] float, spg).
    key = 절대 경로 + vid_fp (크기·mtime·앞뒤 1 MiB sha256) + n·rh·rw. tmp 는 process 마다 다른 이름 → os.replace (여러 GPU 동시 안전).
    주의: uint8 양자화가 한 번 들어감 (학습·평가는 같은 cache; S2 reward 의 frame 은 float 그대로)."""
    import hashlib
    key = hashlib.sha256(f"{os.path.abspath(path)}|{vid_fp(path)}|{n}|{rh}|{rw}".encode()).hexdigest()[:24]
    q = os.path.join(cache_dir, key[:2], key + ".pt")
    if os.path.exists(q):
        d = torch.load(q, weights_only=True)
        return d["u8"].float() / 255.0, float(d["spg"])
    x, spg = load_frames(path, n)
    x = resize01(x[None], rh, rw)[0]
    u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8)
    os.makedirs(os.path.dirname(q), exist_ok=True)
    tmp = f"{q}.{os.getpid()}.tmp"
    torch.save({"u8": u8, "spg": torch.tensor(spg)}, tmp); os.replace(tmp, q)
    return u8.float() / 255.0, spg
