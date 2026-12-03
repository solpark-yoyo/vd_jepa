"""B12: B9 (B2c 전체 비교) 의 arm 결과를 조건이 같을 때만 가져오기 (CPU, 원본은 읽기만).

  python -m utils_local.physical_aware.b12_reuse find --b9_dir workdir/<MODE>/physical_aware/B9 --arm base --want GEN_H=256 --want STEPS=40 … \
      --n_videos 8 --metrics_name pgml_…/metrics.jsonl [--vp2 1]       → 맞는 B9 <cond> 폴더 경로를 한 줄 출력 (없으면 빈 출력, exit 0)
  python -m utils_local.physical_aware.b12_reuse copy --src <B9 cond> --dst workdir/<MODE>/physical_aware/B12 --arm base
맞음 = <cond>/record/cond.txt 의 key=value 가 --want 와 모두 같고 (key 가 없으면 다름), --vp_ckpt·--vp2_ckpt 의 지금 지문이 그 arm 의
  VideoPhy fingerprint 와 같고, 그 arm 의 결과가 다 있음:
  record/<arm>/gen/list.csv 행 = results/<arm>/*.mp4 수 = --n_videos, eval/<arm>/videophy_per_video.csv (VP2 면 videophy2 도) 행 = n,
  record/<arm>/vjs/scores.jsonl 유한 점수 = n, eval/<arm>/<metrics_name> 행 = n. 여러 개가 맞으면 이름 순 첫째.
copy = results/<arm>, record/<arm>, eval/<arm> 를 <dst>/…/<arm>.tmp 로 복사 → rename, 대상이 complete 이면 record/<arm>/reused_from.txt 에 출처 (완료 표시).
  id 검사: list.csv id 집합 = mp4 = VideoPhy (sa·pc 유한) = VJS (유한) = 지표 (최신 행의 u_mag·valid_frac 유한; b9_table 이 읽는 행) 의 id 집합, 중복 없음.
  평가기 검사 (Codex r2): bench 마다 fingerprint 의 ckpt 가 지금 가중치와 같고, videos 지문 (mp4 내용 sha256·크기·caption sha) 이 지금 mp4·list.csv prompt 와 같음.
  끊김 (Codex r2): 복사 전에 record/.reuse_<arm>.json (출처) 을 쓰고, 다음 실행은 그 출처와 같으면 이미 rename 된 폴더를 출처와 대조 (파일 목록·크기) 해 두고
  나머지만 이어 복사; 끝나면 완료 표시를 쓰고 진행 파일을 지움.
  check = 완료 표시가 있는 arm 을 다시 검증 (완전성 + 평가기 지문); 실패하면 exit 1 (shell 이 표시 파일만 보고 건너뛰지 않게).
  학습 arm (Codex r3): --train_args "<lora_train.train 인자>" 를 주면 그 인자로 지금 입력의 ident (train.idents: Wan ckpt·학습 latent 내용·clip csv·
    teacher·V-JEPA) 를 계산해 record/<arm>/conf.json 의 ident 와 같을 때만 맞음 (cond.txt 의 경로만 같고 내용이 바뀐 입력을 막음).
  이어 복사 (Codex r3): 진행 파일에 복사 시작 때 출처 세 폴더의 파일마다 내용 지문 (작은 파일 = sha256 전체, mp4 = 크기 + 앞뒤 1 MiB sha256) 을 적고,
    다음 실행은 출처와 이미 rename 된 폴더가 그 지문과 같을 때만 이어 감."""
import argparse
import csv
import json
import math
import os
import re
import shutil


def read_cond(path):
    out = {}
    if not os.path.exists(path):
        return None
    for line in open(path):
        line = line.rstrip("\n")
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


ARM_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _stem(v):
    b = os.path.basename(str(v))
    return b[:-4] if b.lower().endswith(".mp4") else b


def _fin(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x)


def _csv_ids(p, cols):
    """csv 의 video id 목록 (cols 가 모두 유한한 행만). 없으면 None."""
    if not os.path.exists(p):
        return None
    out = []
    for r in csv.DictReader(open(p, newline="")):
        if all(_fin(r.get(c)) for c in cols):
            out.append(_stem(r["video"]))
    return out


def _jsonl_ids(p, key):
    """VJS scores.jsonl: 유한 점수가 있는 id (b9_table·reward.read_scores 와 같게 마지막 유한 값)."""
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("id") is not None and _fin(r.get(key)):
            out[_stem(r["id"])] = 1
    return list(out)


METRIC_KEYS = ("u_mag", "valid_frac")


def _metric_ids(p, keys=METRIC_KEYS):
    """b5 지표 jsonl: b9_table (b5_metrics.read_done) 처럼 id 마다 최신 행만 보고, 그 행의 keys 가 모두 유한한 id (Codex r2)."""
    if not os.path.exists(p):
        return None
    last = {}
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and r.get("id") is not None:
            last[_stem(r["id"])] = r
    return [k for k, r in last.items() if all(_fin(r.get(c)) for c in keys)]


def complete(cond, arm, n, metrics_name, vp2=1):
    """list.csv 의 video id 집합 (중복 없음, n 개) 과 mp4·VideoPhy (sa·pc 유한)·VJS (유한)·지표 (u_mag 유한) 의 id 집합이 모두 같아야 (Codex r1)."""
    rec, ev, res = (os.path.join(cond, x, arm) for x in ("record", "eval", "results"))
    lp = os.path.join(rec, "gen", "list.csv")
    if not os.path.exists(lp):
        return False
    ids = [_stem(r["video"]) for r in csv.DictReader(open(lp, newline=""))]
    want = set(ids)
    if len(ids) != n or len(want) != n:
        return False
    srcs = [[_stem(f) for f in os.listdir(res) if f.endswith(".mp4")] if os.path.isdir(res) else None,
            _csv_ids(os.path.join(ev, "videophy_per_video.csv"), ("sa", "pc")),
            _jsonl_ids(os.path.join(rec, "vjs", "scores.jsonl"), "score"), _metric_ids(os.path.join(ev, metrics_name))]
    if vp2:
        srcs.append(_csv_ids(os.path.join(ev, "videophy2_per_video.csv"), ("sa", "pc")))
    return all(x is not None and len(x) == len(set(x)) and set(x) == want for x in srcs)


def evaluator_ok(cond, arm, ckpts):
    """ckpts = {bench: 평가기 폴더}. record/<arm>/videophy/*_fingerprint.json 의 bench 마다 ckpt 지문 (videophy_eval.ckpt_id: 파일 크기·mtime_ns)
    이 지금 가중치와 같아야 (경로만이 아니라; Codex r1)."""
    if not ckpts:
        return True
    from utils_local.physbench.videophy_eval import FP_VERSION, ckpt_id
    d = os.path.join(cond, "record", arm, "videophy")
    got = {}
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith("_fingerprint.json"):
                try:
                    j = json.load(open(os.path.join(d, f)))
                except (OSError, json.JSONDecodeError):
                    continue
                got[j.get("bench")] = j.get("ckpt") or {}
    for bench, ck in ckpts.items():
        g = got.get(bench)
        if not g or g.get("fp_version") != FP_VERSION or g.get("files") != ckpt_id(ck) or os.path.abspath(g.get("path", "")) != os.path.abspath(ck):
            return False
    return videos_ok(cond, arm, list(ckpts))


def videos_ok(cond, arm, benches):
    """bench 마다 <bench>_fingerprint.json 의 videos 지문 (video_fp: caption sha·크기·내용 sha256; key = 평가 때 절대 경로 → basename 으로 맞춤) 이
    지금 results/<arm>/*.mp4 와 list.csv prompt (= VideoPhy caption) 와 모두 같아야 (영상·caption 이 바뀐 옛 점수를 가져오지 않게; Codex r2)."""
    from utils_local.physbench.videophy_eval import video_fp
    rec, res = os.path.join(cond, "record", arm), os.path.join(cond, "results", arm)
    lp = os.path.join(rec, "gen", "list.csv")
    if not os.path.exists(lp):
        return False
    caps = {os.path.basename(r["video"]): r.get("prompt", "") for r in csv.DictReader(open(lp, newline=""))}
    fps = {}
    d = os.path.join(rec, "videophy")
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        if f.endswith("_fingerprint.json"):
            try:
                j = json.load(open(os.path.join(d, f)))
            except (OSError, json.JSONDecodeError):
                continue
            fps[j.get("bench")] = {os.path.basename(k): v for k, v in (j.get("videos") or {}).items()}
    for bench in benches:
        fv = fps.get(bench)
        if fv is None:
            return False
        for b, cap in caps.items():
            vp = os.path.join(res, b)
            if not os.path.isfile(vp) or fv.get(b) != video_fp(vp, cap):
                return False
    return True


def current_ident(train_args):
    """lora_train.train 과 같은 인자 → 지금 입력의 ident (train.idents 그대로). 학습 data manifest 가 없으면 None (확인 불가)."""
    import shlex
    from types import SimpleNamespace
    from utils_local.lora_train import train as T
    av = shlex.split(train_args)
    a = T.parser().parse_args(av if "--out" in av else av + ["--out", os.devnull])     # --out 은 ident 에 안 들어감
    mp = os.path.join(a.data, "manifest.json")
    if not os.path.exists(mp):
        return None
    man = json.load(open(mp))
    return json.loads(json.dumps(T.idents(a, SimpleNamespace(name=a.loss), man, man.get("stems") or [])))


def train_ident_ok(cond, arm, train_args):
    """record/<arm>/conf.json 의 ident = 지금 입력의 ident (train_args 없으면 검사 안 함 = baseline)."""
    if not train_args:
        return True
    cp = os.path.join(cond, "record", arm, "conf.json")
    try:
        old = json.load(open(cp)).get("ident")
    except (OSError, json.JSONDecodeError):
        return False
    cur = current_ident(train_args)
    return cur is not None and old == cur


def find(b9_dir, arm, want, n, metrics_name, vp2=1, ckpts=None, train_args=""):
    if not ARM_RE.match(arm):
        raise SystemExit(f"[b12_reuse] arm 이름 {arm!r}")
    if not os.path.isdir(b9_dir):
        return None
    for c in sorted(os.listdir(b9_dir)):
        cond = os.path.join(b9_dir, c)
        kv = read_cond(os.path.join(cond, "record", "cond.txt"))
        if kv is None or any(kv.get(k) != v for k, v in want.items()):
            continue
        if complete(cond, arm, n, metrics_name, vp2) and evaluator_ok(cond, arm, ckpts) and train_ident_ok(cond, arm, train_args):
            return cond
    return None


PARTS = ("results", "record", "eval")


def _file_fp(q, chunk=1 << 20):
    """작은 파일 (csv·json·jsonl 등) = 내용 sha256 전체, mp4 = 크기 + 앞뒤 chunk 의 sha256."""
    import hashlib
    h = hashlib.sha256(); n = os.path.getsize(q)
    with open(q, "rb") as f:
        if q.lower().endswith(".mp4"):
            h.update(str(n).encode()); h.update(f.read(chunk))
            if n > chunk:
                f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
        else:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
    return h.hexdigest()


def _tree_fp(top):
    """{상대 경로: 내용 지문} (폴더가 없으면 None)."""
    if not os.path.isdir(top):
        return None
    out = {}
    for dp, dn, fn in os.walk(top):
        dn.sort()
        for f in sorted(fn):
            q = os.path.join(dp, f); out[os.path.relpath(q, top)] = _file_fp(q)
    return out


def verify(dst, arm, n, metrics_name, vp2=1, ckpts=None, train_args=""):
    """완료 표시가 있는 arm 이 지금도 완전하고 평가기·영상 지문 (+ 학습 arm 은 입력 ident) 이 맞는지."""
    return complete(dst, arm, n, metrics_name, vp2) and evaluator_ok(dst, arm, ckpts) and train_ident_ok(dst, arm, train_args)


def copy(src, dst, arm, n, metrics_name, vp2=1, ckpts=None, train_args=""):
    """세 폴더를 .tmp 로 복사 → rename. 진행 파일 (record/.reuse_<arm>.json = 출처) 로 끊긴 복사를 같은 명령으로 이어 감 (Codex r2).
    진행 파일·완료 표시 없이 대상이 이미 있으면 섞지 않고 멈춤. 복사 뒤 대상이 complete·평가기 지문이 맞을 때만 완료 표시를 씀."""
    if not ARM_RE.match(arm):
        raise SystemExit(f"[b12_reuse] arm 이름 {arm!r}")
    src = os.path.abspath(src)
    mark = os.path.join(dst, "record", arm, "reused_from.txt")
    prog = os.path.join(dst, "record", f".reuse_{arm}.json")
    if os.path.exists(mark):
        got = open(mark).read().strip()
        if got != src:
            raise SystemExit(f"[b12_reuse] {arm}: 이미 다른 출처에서 가져옴 ({got})")
        if not verify(dst, arm, n, metrics_name, vp2, ckpts, train_args):
            raise SystemExit(f"[b12_reuse] {arm}: 완료 표시가 있으나 결과가 완전하지 않거나 평가기·영상 지문이 다름 → 손으로 확인 (섞지 않음)")
        print(f"[b12_reuse] {arm}: 이미 가져옴 (다시 검증함)", flush=True); return
    resumed = False
    now = {part: _tree_fp(os.path.join(src, part, arm)) for part in PARTS}
    if os.path.exists(prog):
        try:
            pj = json.load(open(prog))
        except (OSError, json.JSONDecodeError):
            pj = {}
        if pj.get("src") != src:
            raise SystemExit(f"[b12_reuse] {arm}: 끊긴 복사의 출처 ({pj.get('src')}) 가 지금 출처와 다름 → 섞지 않음")
        if pj.get("fp") != now:
            raise SystemExit(f"[b12_reuse] {arm}: 끊긴 복사 뒤 출처 내용이 바뀜 (진행 파일 지문 ≠ 지금) → 섞지 않음")
        resumed = True
    else:
        for part in PARTS:
            d = os.path.join(dst, part, arm)
            if os.path.exists(d):
                raise SystemExit(f"[b12_reuse] {d} 가 이미 있음 (완료 표시·진행 파일 없음) → 섞지 않음; 옆으로 옮기거나 B12_REUSE=0")
        os.makedirs(os.path.dirname(prog), exist_ok=True)
        with open(prog + ".tmp", "w") as f:
            json.dump({"src": src, "arm": arm, "fp": now}, f)
        os.replace(prog + ".tmp", prog)
    for part in PARTS:
        s, d = os.path.join(src, part, arm), os.path.join(dst, part, arm)
        if not os.path.isdir(s):
            raise SystemExit(f"[b12_reuse] 없음: {s}")
        if os.path.exists(d):
            if resumed and _tree_fp(d) == now[part]:
                continue                                          # 지난 실행에서 rename 까지 끝난 폴더 (내용 지문이 시작 때 출처와 같음)
            raise SystemExit(f"[b12_reuse] {d} 가 출처 {s} 와 다름 → 섞지 않음")
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.exists(d + ".tmp"):
            shutil.rmtree(d + ".tmp")
        shutil.copytree(s, d + ".tmp")
        os.replace(d + ".tmp", d)
    if not verify(dst, arm, n, metrics_name, vp2, ckpts, train_args):
        raise SystemExit(f"[b12_reuse] {arm}: 복사한 결과가 완전하지 않거나 평가기·영상 지문이 다름 (완료 표시 안 씀)")
    with open(mark + ".tmp", "w") as f:
        f.write(src + "\n")
    os.replace(mark + ".tmp", mark)
    os.remove(prog)
    print(f"[b12_reuse] {arm}: {src} → {dst}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("find"); s.add_argument("--b9_dir", required=True); s.add_argument("--arm", required=True)
    s.add_argument("--want", action="append", default=[]); s.add_argument("--n_videos", type=int, required=True)
    s.add_argument("--metrics_name", required=True); s.add_argument("--vp2", type=int, default=1)
    s.add_argument("--vp_ckpt", default=""); s.add_argument("--vp2_ckpt", default="")
    s.add_argument("--train_args", default="", help="학습 arm: lora_train.train 인자 (ident 대조; 없으면 검사 안 함)")
    for name in ("copy", "check"):
        s = sub.add_parser(name); s.add_argument("--dst", required=True); s.add_argument("--arm", required=True)
        if name == "copy":
            s.add_argument("--src", required=True)
        s.add_argument("--n_videos", type=int, required=True); s.add_argument("--metrics_name", required=True); s.add_argument("--vp2", type=int, default=1)
        s.add_argument("--vp_ckpt", default=""); s.add_argument("--vp2_ckpt", default="")
        s.add_argument("--train_args", default="")
    a = ap.parse_args(argv)
    ck = {k: v for k, v in (("videophy", a.vp_ckpt), ("videophy2", a.vp2_ckpt if a.vp2 else "")) if v}
    if a.cmd == "find":
        want = dict(w.split("=", 1) for w in a.want)
        c = find(a.b9_dir, a.arm, want, a.n_videos, a.metrics_name, a.vp2, ck, a.train_args)
        print(c or "")
        return 0
    if a.cmd == "check":
        if not ARM_RE.match(a.arm):
            raise SystemExit(f"[b12_reuse] arm 이름 {a.arm!r}")
        if not os.path.exists(os.path.join(a.dst, "record", a.arm, "reused_from.txt")):
            print(f"[b12_reuse] {a.arm}: 완료 표시 없음", flush=True); return 1
        if not verify(a.dst, a.arm, a.n_videos, a.metrics_name, a.vp2, ck, a.train_args):
            print(f"[b12_reuse] {a.arm}: 가져온 결과가 완전하지 않거나 평가기·영상 지문이 다름", flush=True); return 1
        print(f"[b12_reuse] {a.arm}: 가져온 결과 검증 통과", flush=True); return 0
    copy(a.src, a.dst, a.arm, a.n_videos, a.metrics_name, a.vp2, ck, a.train_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
