"""생성기 공통: 최종 영상을 --videos_dir (results/<prompt_name>/) 에 바로 쓸 때의 이름·경로·조건 확인. 표준 library 만 씀 (env physvid 에서도 돎).

  --videos_dir 없음: 옛 규약 그대로 <out>/videos/<pid>_s<seed>.mp4, list.csv 의 video 열 = videos/<pid>_s<seed>.mp4
  --videos_dir 있음: <videos_dir>/v<sha256(생성 prompt 글) 앞 12>_s<seed>.mp4, list.csv 의 video 열 = --out 기준 상대 경로 (join(out, 열) 로 읽는 b5_metrics 등이 그대로 돎)

results/<prompt_name>/ 은 prompt 수가 다른 실행 (record/<prompt_name>/<N>/gen) 이 함께 쓴다. pid 는 목록의 줄 번호라 목록마다 뜻이 다르므로 (vp10 의 p01 ≠ vp344 의 p01)
이름을 prompt 글에서 만든다: 같은 글·seed 면 목록이 달라도 같은 파일 (이어 하기), 다른 글이면 다른 파일. 다른 이름의 영상은 건드리지 않는다."""
import csv
import glob
import hashlib
import json
import os

CONF_SKIP = ("prompts_fp", "legacy_adopted")       # 목록 전체의 지문·기록용 표시: 실행 (prompt 수) 마다 달라도 영상 조건은 같음


def video_id(prompt, seed):
    """results 폴더의 영상 이름 (확장자 없음): 생성에 넣는 글 그대로의 sha256 앞 12 자 + seed."""
    return f"v{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:12]}_s{seed}"


def named(items, videos_dir):
    """items [(pid, prompt, seed, vid)] → --videos_dir 이면 vid 를 video_id 로 바꿈."""
    return [(pid, p, s, video_id(p, s)) for pid, p, s, _ in items] if videos_dir else items


def video_path(out, videos_dir, vid):
    return os.path.join(videos_dir, f"{vid}.mp4") if videos_dir else os.path.join(out, "videos", f"{vid}.mp4")


def list_entry(out, videos_dir, vid):
    """list.csv 의 video 열 (--out 기준 상대 경로)."""
    return os.path.relpath(video_path(out, videos_dir, vid), out) if videos_dir else f"videos/{vid}.mp4"


def peer_dirs(out):
    """같은 results 폴더를 쓰는 다른 실행의 생성 기록 폴더: <record/<prompt_name>>/*/<gen> (지금 --out 은 뺌)."""
    out = os.path.abspath(out)
    base = os.path.dirname(os.path.dirname(out))
    return [d for d in sorted(glob.glob(os.path.join(glob.escape(base), "*", os.path.basename(out)))) if d != out and os.path.isfile(os.path.join(d, "list.csv"))]


def peer_records(record_dir):
    """vrepa_gen 처럼 gen_conf.json·captions.csv 를 record 폴더에 바로 두는 생성기의 다른 실행: <record/<prompt_name>>/* (지금 폴더는 뺌)."""
    record_dir = os.path.abspath(record_dir)
    return [d for d in sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(record_dir)), "*")))
            if d != record_dir and os.path.isfile(os.path.join(d, "gen_conf.json")) and os.path.isfile(os.path.join(d, "captions.csv"))]


def _conf(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if k not in CONF_SKIP}


def check_shared(out, videos_dir, names, conf, tag, flat=False):
    """names = 이번 영상 이름들. 다른 실행이 같은 이름의 영상을 다른 생성 조건 (step·LoRA 등) 으로 만들었으면 멈춤 (옛 영상을 이번 결과로 쓰지 않음).
    flat=True: out = record 폴더 자체 (vrepa_gen; 영상 목록 = captions.csv), 아니면 out = <record>/gen (영상 목록 = list.csv)."""
    if not videos_dir:
        return
    now, names = {k: v for k, v in conf.items() if k not in CONF_SKIP}, set(names)
    for d in peer_records(out) if flat else peer_dirs(out):
        old = _conf(os.path.join(d, "gen_conf.json"))
        if old is None or old == now:
            continue
        with open(os.path.join(d, "captions.csv" if flat else "list.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not flat:   # 다른 영상 폴더 (예: arm 마다 results 가 따로) 를 쓰는 실행은 이름이 같아도 겹치지 않음
            vd = os.path.realpath(videos_dir)
            rows = [r for r in rows if os.path.dirname(os.path.realpath(os.path.join(d, r["video"]))) == vd]
        both = sorted(names & {os.path.splitext(os.path.basename(r["video"]))[0] for r in rows})
        if both:
            diff = {k: (old.get(k), now.get(k)) for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)}
            raise SystemExit(f"[{tag}] {videos_dir} 의 영상 {both[:3]} (총 {len(both)} 개) 를 {d} 가 다른 생성 조건으로 만들었음: {diff} → 섞지 않고 멈춤")
