"""`vjs_rw`: reward-weighted flow matching L = Σ_i (w_i / w̄)·L_base,i / B (B3·B5 의 jepa_reward/train.py 와 같은 가중 꼴) 를 B9 의 실제 clip 위에.
가중치 w 는 --rw_weights csv (열 stem, weight; 예: 학습 clip 의 정확 VJS 를 jepa_reward/reward.py 로 바꾼 값). 없는 clip 은 1.
정규화 w̄ = 학습 clip 전체 (manifest stems) 의 평균 가중치 (고정 상수): batch 안 Σw 로 나누면 batch 1 에서 가중치가 상쇄되어 base 와 같아짐.
가중치는 유한·음 아님·전체 합 > 0 이어야 함 (아니면 멈춤). 보조 항 없음 (λ 0).
B9 의 가중치 csv 는 lora_train/rw_weights.py (학습 clip = 실제 OpenVid clip 의 정확 VJS → w = n·softmax(z/β), z = 그룹 안 표준화).
`vjs_rw_contrastive` (B4 꼴) 는 같은 class, 가중치만 reward = VJS(v) − VJS(time-shuffle v) 로 만든 csv (이름이 달라 LoRA 폴더·conf 가 따로)."""
import csv
import hashlib
import json
import math

import torch

from utils_local.lora_train.losses.base import Loss


def read_weights(path):
    w = {}
    for r in csv.DictReader(open(path)):
        try:
            x = float(r["weight"])
        except (TypeError, ValueError):
            raise SystemExit(f"[vjs_rw] {path}: {r.get('stem')} 의 weight {r.get('weight')!r} 가 수가 아님")
        if not math.isfinite(x) or x < 0:
            raise SystemExit(f"[vjs_rw] {path}: {r.get('stem')} 의 weight {x} (유한하고 0 이상이어야 함)")
        w[r["stem"]] = x
    return w


def norm_const(w, stems):
    """학습 clip 전체의 평균 가중치 (없는 clip = 1). 합이 0 이하이거나 유한하지 않으면 멈춤."""
    v = [w.get(s, 1.0) for s in stems]
    m = sum(v) / len(v) if v else float("nan")
    if not math.isfinite(m) or m <= 0:
        raise SystemExit(f"[vjs_rw] 학습 clip {len(v)} 개의 가중치 합이 양수가 아님 (평균 {m})")
    return m


class VjsRwLoss(Loss):
    name = "vjs_rw"

    def __init__(self, a):
        super().__init__(a)
        if not a.rw_weights:
            raise SystemExit("[lora_train] --loss vjs_rw 는 --rw_weights csv (stem, weight) 가 필요")
        self.w = read_weights(a.rw_weights)
        self.wbar = None

    def conf(self):
        items = [[k, v] for k, v in sorted(self.w.items())]                # list (JSON 왕복과 같은 꼴)
        if getattr(self.a, "lazy_data", 0):                                # 64,000 clip: conf (step 마다 resume.pt) 에 목록 대신 hash
            return {"rw_weights_sha": hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16], "rw_weights_n": len(items), "rw_norm": "dataset_mean"}
        return {"rw_weights": items, "rw_norm": "dataset_mean"}

    def setup(self, ctx):
        self.wbar = norm_const(self.w, ctx["stems"])

    def base_weights(self, ctx, b):
        if self.wbar is None:
            self.wbar = norm_const(self.w, ctx["stems"])
        return torch.tensor([self.w.get(ctx["stems"][i], 1.0) / self.wbar for i in b["idx"]], dtype=torch.float32)


class VjsRwContrastiveLoss(VjsRwLoss):
    """`vjs_rw_contrastive`: vjs_rw 와 같은 가중 flow matching, 가중치 csv 만 contrastive reward (rw_weights.py --mode contrastive)."""
    name = "vjs_rw_contrastive"
