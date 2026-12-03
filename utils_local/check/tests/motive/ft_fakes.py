"""motive.finetune 시험용 작은 가짜 transformer (CPU, fp32). env MOTIVE_FT_FACTORY="utils_local.check.tests.motive.ft_fakes:make" 로 끼움.
Wan 과 같은 호출 꼴 + wan.inject 의 LoRA 대상 이름 (blocks.<i>.attn1.to_q 등) 을 가짐."""
import torch
import torch.nn as nn


class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        # to_k 의 bias 는 softmax 에서 상쇄 → 참 gradient 0 (fp 잡음만) → Adam 이 잡음을 ±lr 로 키워 N 비교가 흔들림 → bias 없음
        self.to_q, self.to_k, self.to_v = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.Linear(d, d)
        self.to_out = nn.ModuleList([nn.Linear(d, d)])

    def forward(self, x):
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        a = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)
        return self.to_out[0](a @ v)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn1 = Attn(d)
        self.ff = nn.Linear(d, d)

    def forward(self, x):
        x = x + self.attn1(x)
        return x + torch.tanh(self.ff(x))


class FakeWan(nn.Module):
    def __init__(self, c=4, txt=6, d=8, n=2):
        super().__init__()
        self.proj_in = nn.Linear(c, d)
        self.txt = nn.Linear(txt, d)
        self.t_emb = nn.Linear(1, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(n)])
        self.proj_out = nn.Linear(d, c)

    def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict=False):
        B, C, F, H, W = hidden_states.shape
        x = hidden_states.permute(0, 2, 3, 4, 1).reshape(B, F * H * W, C)
        t = self.t_emb(timestep.float()[:, :1] / 1000)[:, None]
        h = self.proj_in(x) + self.txt(encoder_hidden_states.float().mean(1))[:, None] + t
        for blk in self.blocks:
            h = blk(h)
        out = self.proj_out(h).reshape(B, F, H, W, C).permute(0, 4, 1, 2, 3)
        return (out,)


def make(ckpt, device):
    torch.manual_seed(0)
    return FakeWan().to(device)
