"""진행 표시 (사용자 규칙 2026-11-27: 모든 실험에 tqdm 모니터링). tty 면 보통 tqdm, tty 가 아니면 (log 파일·tee) '\\r' 갱신을
줄 바꿈으로 바꿔 log 에 한 줄씩 남김 (mininterval 초마다 한 줄).

  from utils_local.common.progress import pbar
  for v in pbar(vids, desc="[x] 영상", unit="영상"): ...
  bar = pbar(total=n, desc=...); bar.update(k); bar.close()
"""
import sys

from tqdm import tqdm


class _Lines:
    """tqdm 이 쓰는 '\\r…' 갱신을 '…\\n' 한 줄로 (빈 갱신은 버림)."""

    def __init__(self, f):
        self.f = f

    def write(self, s):
        s = s.replace("\r", "").replace("\x1b[A", "")
        if s.strip():
            self.f.write(s.rstrip("\n") + "\n")

    def flush(self):
        self.f.flush()


def pbar(iterable=None, total=None, desc="", unit="it", file=None, mininterval=None, **kw):
    f = file or sys.stderr
    tty = hasattr(f, "isatty") and f.isatty()
    return tqdm(iterable, total=total, desc=desc, unit=unit, file=f if tty else _Lines(f), ascii=not tty,
                mininterval=mininterval if mininterval is not None else (1 if tty else 30), dynamic_ncols=tty,
                ncols=None if tty else 100, **kw)
