"""motive 단계 (flow·latents·grads) 가 같이 쓰는 작은 도움 함수: 목록 csv, 지문, tmp → os.replace 저장, 건너뜀 기록, 바꿔 끼울 loader.

바꿔 끼우기 (시험): env MOTIVE_TRACKER_FACTORY / MOTIVE_ENCODER_FACTORY / MOTIVE_TR_FACTORY = "<module>:<함수>" 이면 기본 loader 대신 그 함수
  (--num_gpus > 1 의 worker 는 subprocess 라 env 로 넘김). 실험에서는 쓰지 않음.
"""
import concurrent.futures as cf
import csv
import hashlib
import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_rows(path, cols, limit=0):
    """csv → dict 행 (header 에 cols 가 있어야 함; id 가 비었거나 겹치면 멈춤)."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        miss = [c for c in cols if c not in (rd.fieldnames or [])]
        if miss:
            raise SystemExit(f"[motive] {path}: header 에 {miss} 열이 없음 ({rd.fieldnames})")
        rows = list(rd)
    if limit:
        rows = rows[:limit]
    ids = [r["id"] for r in rows]
    if not ids or any(not i for i in ids):
        raise SystemExit(f"[motive] {path}: 목록이 비었거나 빈 id")
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise SystemExit(f"[motive] {path}: 같은 id 가 둘 이상 {dup}")
    bad = [i for i in ids if "/" in i or i.startswith(".")]
    if bad:
        raise SystemExit(f"[motive] {path}: 파일 이름으로 쓸 수 없는 id {bad[:5]}")
    return rows


def fp(obj):
    """json 으로 만들 수 있는 값 → 16 자 sha256."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


_SHA = {}                 # key → sha (process 안; 어느 cache 에서 왔든 같은 key 면 같은 내용)
_PENDING = {}             # cache json 경로 → {key: sha} (아직 쓰지 않은 것; 계산할 때의 경로에만 씀)
_LOADED = set()


def sha_cache_path():
    """전체 sha256 cache json (env MOTIVE_SHA_CACHE, 없으면 ROOT/workdir/_cache/file_sha.json).
    결과만 workdir/ 에 둔다는 규칙 → ROOT/workdir 밖이면 멈춤 (시험만 env MOTIVE_ALLOW_OUTSIDE=1 + PYTEST_CURRENT_TEST 일 때 허용; conftest)."""
    p = os.environ.get("MOTIVE_SHA_CACHE") or os.path.join(ROOT, "workdir", "_cache", "file_sha.json")
    wd = os.path.realpath(os.path.join(ROOT, "workdir"))
    rp = os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(p))), os.path.basename(p))
    test_ok = os.environ.get("MOTIVE_ALLOW_OUTSIDE") == "1" and bool(os.environ.get("PYTEST_CURRENT_TEST"))   # 시험 process 안에서만 (Codex r2)
    if os.path.commonpath([wd, rp]) != wd and not test_ok:
        raise SystemExit(f"[motive] MOTIVE_SHA_CACHE={p!r} 가 {wd} 밖 (결과는 workdir/ 아래에만)")
    return p


def flush_sha_cache():
    """기억한 sha 를 그것을 계산할 때의 cache json 에 합쳐 씀 (원자적; 다른 process 가 쓴 것과 합침 — 겹쳐서 잃은 기록은 다음에 다시 계산될 뿐)."""
    for p, new in list(_PENDING.items()):
        if not new:
            continue
        d = read_json(p) or {}
        d.update(new)
        try:
            atomic_write(p, lambda f: f.write(json.dumps(d)), mode="w")
            _PENDING[p] = {}
        except OSError:
            pass


import atexit                                                            # noqa: E402
atexit.register(flush_sha_cache)


def content_sha(path, chunk=1 << 22, flush_every=200):
    """파일 전체 sha256. (realpath, inode, size, mtime_ns, ctime_ns) → sha 를 process 안과 cache json 에 기억 (큰 가중치·latent 를 한 번만 읽음).
    ctime_ns 는 내용·mtime 을 바꾸면 (touch -d 로 mtime 을 되돌려도) 바뀌므로 같은 크기로 몰래 바뀐 파일도 다시 읽음.
    cache 안 key 꼴만 바뀌고 돌려주는 값 (sha256) 은 같음 → conf_fp 는 그대로."""
    cp = sha_cache_path()
    if cp not in _LOADED:
        _LOADED.add(cp)
        for k, v in (read_json(cp) or {}).items():
            _SHA.setdefault(k, v)
    st = os.stat(path)
    k = f"{os.path.realpath(path)}|{st.st_ino}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}"
    if k not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        _SHA[k] = h.hexdigest()
        pend = _PENDING.setdefault(cp, {})
        pend[k] = _SHA[k]
        if len(pend) >= flush_every or st.st_size > (1 << 28):            # 큰 파일 (가중치) 은 바로 기록
            flush_sha_cache()
    return _SHA[k]


def file_sha(path):
    """없으면 None."""
    return content_sha(path) if os.path.isfile(path) else None


def dir_fp(top, subs=None):
    """폴더 (또는 그 안 subs) 의 파일 상대 경로 + 크기 + 전체 sha256 → 16 자 지문 ('.' 로 시작하는 파일·폴더, 문서·그림은 뺌)."""
    items = []
    for t in ([os.path.join(top, x) for x in subs] if subs else [top]):
        for dp, dn, fn in os.walk(t):
            dn[:] = sorted(d for d in dn if not d.startswith("."))
            for f in sorted(fn):
                if f.startswith(".") or f.endswith((".md", ".ipynb", ".png", ".jpg", ".lock")):
                    continue
                q = os.path.join(dp, f)
                items.append([os.path.relpath(q, top), os.path.getsize(q), content_sha(q)])
    return fp(items) if items else "missing"


def src_fp(root, rel):
    """원 영상 지문 = 내용만 (크기 + 전체 sha256; 경로·video_root 는 넣지 않음 → 같은 내용의 복사본은 같고, 같은 이름·크기의 다른 영상은 다름)."""
    p = os.path.join(root, rel)
    if not os.path.isfile(p):
        return {"size": None, "sha256": None}
    return {"size": os.path.getsize(p), "sha256": content_sha(p)}


def setup_device(device):
    """--device → torch.device. cuda:k 면 torch.cuda.set_device(k) (AllTracker 의 .cuda()·aux_data encoder 의 "cuda" 가 같은 GPU 를 쓰게)."""
    import torch
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is not None:
        torch.cuda.set_device(dev)
    return dev


def remove_quiet(*paths):
    for p in paths:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def atomic_write(path, write_fn, mode="wb"):
    """write_fn(f) 로 tmp 에 쓰고 os.replace (끊겨도 반쪽 파일이 완료로 보이지 않게)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, mode) as f:
        write_fn(f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, d):
    atomic_write(path, lambda f: f.write(json.dumps(d, ensure_ascii=False, indent=1)), mode="w")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def skipped_path(out):
    return os.path.join(out, "_skipped.jsonl")


def read_skipped(out):
    """<out>/_skipped.jsonl → {id: conf_fp} (마지막 줄이 이김; 깨진 줄은 무시). 마지막 줄이 무효화 (conf_fp None, unskip_skipped) 면 뺌.
    skip 은 부르는 쪽이 지금 conf_fp 와 같은 기록만 인정함."""
    from utils_local.common.shard import read_jsonl
    last = {r["id"]: r.get("conf_fp") for r in read_jsonl(skipped_path(out)) if "id" in r}
    return {k: v for k, v in last.items() if v is not None}


def unskip(out, id_, skipped=None):
    """성공한 clip 의 옛 skip 기록을 무효화 (conf_fp None 줄을 덧붙임; 기록이 없으면 아무것도 안 함)."""
    sk = read_skipped(out) if skipped is None else skipped
    if id_ in sk:
        add_skipped(out, id_, None, "unskip: computed ok")
        sk.pop(id_, None)


def add_skipped(out, id_, conf_fp, reason):
    """한 줄 append (O_APPEND 한 번 쓰기 → shard 여럿이 같이 써도 줄이 섞이지 않음)."""
    os.makedirs(out, exist_ok=True)
    line = (json.dumps({"id": id_, "conf_fp": conf_fp, "reason": reason}, ensure_ascii=False) + "\n").encode()
    fd = os.open(skipped_path(out), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def factory(env_name, default):
    """env 에 "<module>:<함수>" 가 있으면 그 함수, 없으면 default."""
    spec = os.environ.get(env_name, "")
    if not spec:
        return default
    mod, fn = spec.split(":")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return getattr(importlib.import_module(mod), fn)


def batches(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def parallel_map(fn, items, workers):
    """batch 안 읽기 (PyAV decode·torch.load) 를 thread 로 동시에 (순서 유지)."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with cf.ThreadPoolExecutor(min(workers, len(items))) as ex:
        return list(ex.map(fn, items))


def check_device(a, tag):
    from utils_local.common import multi_gpu as MG
    if a.num_shards > 1 and not MG.device_ok(a.device):
        raise SystemExit(f"[{tag}] worker (--num_shards {a.num_shards}) 는 --device cuda 만 (cpu 는 시험 MG_SKIP_CUDA_CHECK=1)")
