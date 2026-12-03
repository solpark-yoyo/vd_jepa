"""VJS triplet 선호 학습 공통 보조 (2026-11-27): tqdm 진행 막대 (log 에도 ETA 가 남게), 학습 log 의 resume 정리.

  bar(total, initial, desc)  → tqdm (stdout, mininterval 기본 30 s; log 파일로 가도 몇 줄만). TP_TQDM=0 이면 끔.
  eta(t_start, done_now, done0, total) → "ETA 1h23m" (이번 실행에서 처리한 단위의 평균 속도로).
  trim_log(path, cols, step0, last_row) → 학습 log 를 step ≤ step0 행만 남기고 (끊겨 반쯤 쓴 줄·resume 뒤 다시 할 step 의 행 제거),
      resume.pt 의 마지막 행이 log 에 없으면 되살림. tmp → rename.
"""
import csv
import os
import sys
import time


def bar(total, initial=0, desc="", unit="it"):
    from tqdm import tqdm
    off = os.environ.get("TP_TQDM", "1") == "0"
    return tqdm(total=total, initial=initial, desc=desc, unit=unit, file=sys.stdout, dynamic_ncols=False, ncols=100, ascii=True,
                mininterval=float(os.environ.get("TP_TQDM_INTERVAL", "30")), disable=off)


def eta(t_start, done_now, done0, total):
    n = done_now - done0
    if n <= 0:
        return "ETA ?"
    s = (time.time() - t_start) / n * max(0, total - done_now)
    h, r = divmod(int(s), 3600)
    return f"ETA {h}h{r // 60:02d}m"


def trim_log(path, cols, step0, last_row=None):
    """→ csv 행 목록 (헤더 뺀). step 열 (첫 열) 이 1..step0 인 완전한 행만, 같은 step 은 마지막 것."""
    keep = {}
    if os.path.exists(path):
        raw = open(path, "rb").read()
        if raw and not raw.endswith(b"\n"):                 # 개행 전에 끊긴 마지막 줄은 열 수가 맞아도 버림 (Codex 261127 r1)
            raw = raw[:raw.rfind(b"\n") + 1]
        import io
        with io.StringIO(raw.decode("utf-8", errors="replace"), newline="") as f:
            for r in csv.reader(f):
                if len(r) != len(cols) or r[0] == cols[0]:
                    continue
                try:
                    s = int(r[0])
                except ValueError:
                    continue
                if 1 <= s <= step0:
                    keep[s] = r
    if last_row is not None and int(last_row[0]) <= step0:
        keep[int(last_row[0])] = [str(x) for x in last_row]   # resume.pt 의 행이 기준
    rows = [keep[s] for s in sorted(keep)]
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    os.replace(tmp, path)
    return rows
