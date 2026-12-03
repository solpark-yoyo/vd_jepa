"""학습 data 를 필요할 때 읽는 부품 (train.py·b18_train.py 의 --lazy_data 1; OpenVid 64,000 clip 처럼 RAM 에 다 올릴 수 없을 때).

  LazyClips    clip 번호 → <data>/<stem>.pt 를 getitem 에서 읽는 sequence (최근 --lazy_cache 개만 RAM 에 둠)
  ClipView     LazyClips 의 일부 clip 의 한 항목 (b18 의 positive latent 등)
  LazyTeacher  stem → repa teacher feature (디스크 cache 에서 읽음)
  quick_ids    latent 지문 = (이름, 크기, 앞뒤 1 MiB sha256). 파일 내용 전체를 읽지 않음
  epoch_batch  --epochs: seed 로 섞은 순열을 앞에서부터 잘라 epoch 마다 모든 clip 을 정확히 한 번 (마지막 batch 는 작을 수 있음)
--lazy_data 0 (기본) 경로는 이 파일의 pick_batch 가 jepa_reward.train.batch_of 를 그대로 부르는 것 말고는 쓰지 않는다."""
import hashlib
import json
import math
import os
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch

from utils_local.jepa_reward.aux_data import file_fp
from utils_local.jepa_reward.train import batch_of

FP_KIND = "name,size,sha256(first+last 1MiB)"
PLOT_EVERY = 100                  # lazy 학습은 step 이 수만 개라 loss 그림을 이 간격으로만 다시 그림


class LRU:
    """key → load(key) 의 최근 cap 개만 들고 있음 (cap ≤ 0 = 들고 있지 않음)."""

    def __init__(self, cap, load):
        self.cap, self.load, self.d, self.n_loads = int(cap), load, OrderedDict(), 0

    def get(self, key):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = self.load(key)
        self.n_loads += 1
        if self.cap > 0:
            self.d[key] = v
            while len(self.d) > self.cap:
                self.d.popitem(last=False)
        return v


class LazyClips(Sequence):
    """eager 의 `[torch.load(<stem>.pt) …]` 와 같은 값을 돌려주는 sequence. epochs > 0 이면 pick_batch 가 epoch_batch 를 씀."""

    def __init__(self, folder, stems, cache=32, epochs=0):
        self.folder, self.stems, self.epochs = folder, list(stems), int(epochs)
        self.lru = LRU(cache, lambda i: torch.load(os.path.join(self.folder, self.stems[i] + ".pt"), map_location="cpu", weights_only=False))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        if not isinstance(i, int):
            raise TypeError(f"LazyClips 번호는 int 만: {type(i)}")
        n = len(self.stems)
        if not -n <= i < n:
            raise IndexError(i)
        return self.lru.get(i % n)


class ClipView(Sequence):
    """clips 의 ids 번째 clip 들의 key 항목 (conv 를 거쳐서)."""

    def __init__(self, clips, ids, key, conv=None):
        self.clips, self.ids, self.key, self.conv = clips, list(ids), key, conv

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.clips[self.ids[i]][self.key]
        return self.conv(x) if self.conv else x


class LazyTeacher:
    """stem → teacher token (fp32). cache_teacher 가 만든 <out_dir>/<stem>.pt 를 필요할 때 읽음."""

    def __init__(self, out_dir, cache=32):
        self.lru = LRU(cache, lambda s: torch.load(os.path.join(out_dir, s + ".pt"), map_location="cpu", weights_only=True).float())

    def __getitem__(self, stem):
        return self.lru.get(stem)


def sha16(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]


def stems_key(stems):
    """conf 에 stem 목록 대신 넣는 값 (conf 는 step 마다 resume.pt 에 저장됨)."""
    return {"n": len(stems), "sha": sha16(list(stems))}


def quick_ids(folder, stems, workers=8):
    """[[stem, 크기, 앞뒤 1 MiB sha256], …] (stems 순서). 없는 파일이 있으면 멈춤."""
    def one(s):
        p = os.path.join(folder, s + ".pt")
        return [s, os.path.getsize(p), file_fp(p)] if os.path.isfile(p) else None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, stems))
    miss = [s for s, x in zip(stems, out) if x is None]
    if miss:
        raise SystemExit(f"[lazy_data] {folder} 에 없는 latent {len(miss)} 개: {miss[:5]}")
    return out


def steps_per_epoch(n, bs):
    return math.ceil(n / bs)


@lru_cache(maxsize=2)
def _perm(n, seed, e):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100003 + e)).tolist()


def epoch_batch(n, step, bs, seed):
    """step → epoch e 의 순열을 bs 개씩 자른 k 번째 조각. (n, step, bs, seed) 만의 함수라 resume 해도 같음."""
    e, k = divmod(step, steps_per_epoch(n, bs))
    return _perm(n, seed, e)[k * bs:(k + 1) * bs]


def pick_batch(data, step, bs, seed):
    """step 의 clip 번호. --epochs 를 쓴 LazyClips 만 epoch_batch, 나머지는 옛 batch_of 그대로."""
    if getattr(data, "epochs", 0):
        return epoch_batch(len(data), step, bs, seed)
    return batch_of(len(data), step, bs, seed)


def check_args(a, tag):
    """--lazy_data·--lazy_cache·--epochs 조합 확인."""
    if a.lazy_data not in (0, 1):
        raise SystemExit(f"[{tag}] --lazy_data 는 0|1: {a.lazy_data}")
    if a.lazy_cache < 0:
        raise SystemExit(f"[{tag}] --lazy_cache ≥ 0: {a.lazy_cache}")
    if a.epochs < 0:
        raise SystemExit(f"[{tag}] --epochs ≥ 0: {a.epochs}")
    if a.epochs and not a.lazy_data:
        raise SystemExit(f"[{tag}] --epochs 는 --lazy_data 1 전용")
