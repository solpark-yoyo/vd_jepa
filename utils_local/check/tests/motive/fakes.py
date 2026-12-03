"""motive 시험용 가짜 모델 (CPU; env MOTIVE_*_FACTORY="utils_local.check.tests.motive.fakes:<함수>" 로 worker subprocess 에도 끼움)."""
import torch
import torch.nn as nn


class FakeTr(nn.Module):
    """WanTransformer3DModel 과 같은 호출 꼴: tr(hidden_states, timestep, encoder_hidden_states, return_dict=False)[0]."""

    def __init__(self, c=8, txt=16, hid=12):
        super().__init__()
        self.proj_in = nn.Linear(c, hid)
        self.txt = nn.Linear(txt, hid)
        self.t_emb = nn.Linear(1, hid)
        self.mix = nn.Conv3d(hid, hid, 3, padding=1)
        self.proj_out = nn.Linear(hid, c)
        self.unused = nn.Linear(3, 3)                                  # grad = None 인 parameter (skip 경로)

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        x = hidden_states.permute(0, 2, 3, 4, 1)
        t = self.t_emb((timestep.float().mean(1, keepdim=True) / 1000).to(x.dtype))
        h = self.proj_in(x) + self.txt(encoder_hidden_states.mean(1))[:, None, None, None] + t[:, None, None, None]
        h = self.mix(torch.nn.functional.gelu(h).permute(0, 4, 1, 2, 3)).permute(0, 2, 3, 4, 1)
        return (self.proj_out(torch.nn.functional.gelu(h)).permute(0, 4, 1, 2, 3),)


def fake_transformer(ckpt, device):
    torch.manual_seed(0)
    return FakeTr().to(torch.bfloat16).to(device)


def fake_tracker(ckpt, device):
    """clip 의 밝기 변화로 정해지는 가짜 flow [B,T,H,W,2] (같은 입력 → 같은 출력)."""
    def track(video, mode="track0", pair_batch=8):
        v = video.float().mean(2)                                      # [B,T,H,W]
        d = v - v[:, :1]
        if mode == "pair":                                             # [:, f] = f → f−1 (frame f 좌표), [:, 0] = 0 → 1
            d = torch.zeros_like(v); d[:, 1:] = v[:, :-1] - v[:, 1:]; d[:, 0] = v[:, 1] - v[:, 0]
        return torch.stack([d, 0.5 * d], dim=-1) / 10
    return track


def fake_encoder(a):
    def enc(x, caption):
        T, _, H, W = x.shape
        F = (T - 1) // 4 + 1
        z = torch.nn.functional.adaptive_avg_pool3d(x.permute(1, 0, 2, 3)[None], (F, H // 16, W // 16))[0]
        return z.repeat(16, 1, 1, 1)[:48] / 255.0, torch.full((512, 4096), float(len(caption)))
    return enc
