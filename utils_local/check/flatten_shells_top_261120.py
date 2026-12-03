"""shells/ 맨 위를 online/·offline/·others/ (+ README.md) 만 남기기 (2026-11-20 사용자: "shells 안에 offline, online, others 폴더만").

  python -m utils_local.check.flatten_shells_top_261120 [--apply] [--root .]      (기본: 계획만)
  1. 전달 stub (shells/check/·shells/common/·shells/exp_main/ 아래, 주석 말고 한 줄 `source|exec bash "$(dirname …)/<본체>"`) 를 지움.
     지우기 전에 본체가 있는지 확인하고, 그 stub 경로를 쓰는 참조를 본체 경로로 고침.
  2. 맨 위 낱 shell (_common.sh·_paths.sh·_runtime_env.sh) → shells/others/ (others/_common.sh 의 전달 stub 은 본체로 바꿈).
     이 파일들을 가리키는 참조를 고침: 'shells/_X.sh' 글자, 그리고 자기 자리 기준 상대 경로 (`…/../../_paths.sh` 꼴, 올라간 곳이 shells/ 이면 others/ 를 끼움).
  3. 빈 폴더 정리. 기록 research_log/shell_flatten_done_261120.tsv. 여러 번 돌려도 안전 (끝난 것은 건너뜀).
  실험 python (utils_local/ 의 check 밖) 은 code 지문 때문에 고치지 않음 (주석의 옛 경로는 남음). 돌고 있는 실행이 있으면 --apply 거부.
"""
import argparse
import os
import re
import sys

from utils_local.check import rename_shells_261120 as RN

DONE = "research_log/shell_flatten_done_261120.tsv"
TOP_FILES = ("_common.sh", "_paths.sh", "_runtime_env.sh")
STUB_DIRS = ("shells/check", "shells/common", "shells/exp_main")
FWD = re.compile(r'^\s*(?:source|exec bash) "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/([^"]+)"')
PREFIX = [("shells/check/", "shells/others/check/"), ("shells/common/physical_aware/", "shells/others/physical_aware/"),
          ("shells/exp_main/", "shells/others/exp_main/")] + [(f"shells/{f}", f"shells/others/{f}") for f in TOP_FILES]
UPS = re.compile(r"((?:\.\./)*\.\.)(\"?)/(_common|_paths|_runtime_env)\.sh")
CD_UPS = re.compile(r'(\$\(cd "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)((?:/\.\.)+)" && pwd -P\))/(_common|_paths|_runtime_env)\.sh')
VAR_DEF = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)="\$\(cd "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)((?:/\.\.)+)" && pwd -P\)"', re.M)
PATCHES = [  # (파일, 옛, 새) — 옮긴 뒤 자리 기준
    ("shells/others/_paths.sh", '[[ -n "${ROOT:-}" ]] || ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"',
     '[[ -n "${ROOT:-}" ]] || ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"   # shells/others/ 에서 두 칸 위 (2026-11-20)'),
    ("utils_local/check/tests/*", '"shells", "_paths.sh"', '"shells", "others", "_paths.sh"'),
    ("utils_local/check/tests/*", '"shells", "_common.sh"', '"shells", "others", "_common.sh"'),
]


def stubs(root):
    out = {}
    for top in STUB_DIRS:
        for dp, _, fs in os.walk(os.path.join(root, top)):
            for n in fs:
                p = os.path.relpath(os.path.join(dp, n), root)
                lines = [l for l in open(os.path.join(root, p), encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
                m = FWD.match(lines[0]) if len(lines) == 1 else None
                if not m:
                    sys.exit(f"[flatten] 전달 stub 이 아님 (멈춤): {p}")
                body = os.path.normpath(os.path.join(os.path.dirname(p), m.group(1)))
                if not os.path.isfile(os.path.join(root, body)):
                    sys.exit(f"[flatten] stub 의 본체가 없음 (멈춤): {p} → {body}")
                out[p] = body
    return out


def fix_ups(text, path):
    """자기 자리 기준 상대 경로로 맨 위 낱 shell 을 가리키면 others/ 를 끼움 (올라간 곳이 shells/ 일 때만)."""
    d = os.path.dirname(path)

    def r1(m):
        up = os.path.normpath(os.path.join(d, m.group(1)))
        return f"{m.group(1)}{m.group(2)}/others/{m.group(3)}.sh" if up == "shells" else m.group(0)

    def r2(m):
        up = os.path.normpath(os.path.join(d, m.group(2).lstrip("/")))
        return f"{m.group(1)}/others/{m.group(3)}.sh" if up == "shells" else m.group(0)
    t = UPS.sub(r1, text)
    t = CD_UPS.sub(r2, t)
    for var, ups in VAR_DEF.findall(t):   # VAR="$(cd "$(dirname …)/../.." && pwd -P)" 가 shells/ 이면 ${VAR}/_X.sh → ${VAR}/others/_X.sh
        if os.path.normpath(os.path.join(d, ups.lstrip("/"))) == "shells":
            t = re.sub(r"\$\{" + re.escape(var) + r"\}/(_common|_paths|_runtime_env)\.sh", "${" + var + "}/others/\\1.sh", t)
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root); os.chdir(root)
    st = stubs(root)
    moves = [(f"shells/{f}", f"shells/others/{f}") for f in TOP_FILES if os.path.exists(f"shells/{f}")]
    # 옮길 낱 shell 의 새 내용: 옛 자리 내용을 새 자리 기준으로 (상대 경로는 같은 others/ 안이라 그대로)
    srcs = dict(moves)
    files = [p for p in RN.text_files(root) if p not in st and p != "utils_local/check/flatten_shells_top_261120.py"]
    new_text, n_ref = {}, 0
    for p in files:
        dest = srcs.get(p, p)
        if dest == "shells/others/_common.sh" and p not in srcs:
            continue                                   # 지금의 전달 stub (본체로 바뀜)
        try:
            t0 = open(p, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        t = t0
        for o, nw in PREFIX:
            t = re.sub(r"(?<![A-Za-z0-9_.-])" + re.escape(o), nw, t)
        if p.endswith((".sh", ".new_layout")) and p not in srcs:
            t = fix_ups(t, p)
        for fp, o, nw in PATCHES:
            if RN.fnmatch_path(fp, dest) and o in t and nw not in t:
                t = t.replace(o, nw)
        if t != t0 or p in srcs:
            new_text[p] = (dest, t); n_ref += (t != t0)
    print(f"[flatten] 전달 stub 지움 {len(st)} · 낱 shell 옮김 {len(moves)} · 참조 고친 파일 {len([p for p in new_text if p not in srcs])}")
    if not a.apply:
        print("[flatten] 계획만 (--apply 로 실제)"); return 0
    b = [] if os.environ.get("RENAME_SIM") == "1" else RN.busy(root)
    if b:
        print("[flatten] 거부: 돌고 있는 실행이 있음", *b, sep="\n  ", file=sys.stderr); return 3
    logf = open(DONE, "a", encoding="utf-8")

    def log(*r):
        logf.write("\t".join(r) + "\n"); logf.flush()

    def write(path, text, mode_from):
        tmp = path + ".tmp_flatten"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, os.stat(mode_from).st_mode); os.replace(tmp, path)
    for o, n in moves:                                  # 새 자리에 본체 (others/_common.sh stub 은 본체로 덮음) → 옛 것 지움
        write(n, new_text[o][1], o); os.remove(o); log("move", o, n)
    for p, (d, t) in new_text.items():                  # 참조 (규칙이 멱등)
        if p not in srcs and os.path.exists(p):
            write(p, t, p); log("edit", p, "")
    for p, body in sorted(st.items()):
        os.remove(p); log("drop_stub", p, body)
    for dp, _, _ in sorted(os.walk("shells"), reverse=True):
        if dp.startswith(STUB_DIRS) and not os.listdir(dp):
            os.rmdir(dp); log("rmdir", dp, "")
    logf.close()
    print("[flatten] 끝"); return 0


if __name__ == "__main__":
    sys.exit(main())
