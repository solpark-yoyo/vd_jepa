"""shell 안의 TODO 번호 배정 (TODO_ID=B19) 없애기 (2026-11-20 사용자: "B20, B10 이런 식으로 관리하지 않았으면", "TODO=B19 이런 식으로 배정하지 말자").

  python -m utils_local.check.exp_keys_261120 [--apply]      (기본: 계획만; 이름 바꾸기·phy_aware·맨 위 정리 뒤에 돌림)
  1. 진입 shell (shells/online·offline 아래, shells/others/check·others/exp_main 의 진입) 의 `TODO_ID=<번호>` 를
     `source "<…>/others/_exp.sh" || exit 2` 로 바꿈. _exp.sh 는 진입 shell 파일 이름 = EXP_NAME 으로 표에서 옛 결과 key (TODO_ID) 를 찾음.
  2. 표 shells/others/physical_aware/_exp_keys.tsv (EXP_NAME · 결과 key · 노션 번호 · 짧은 이름) 를 만듦. 결과 key 는 지금 값 그대로라
     workdir·ckpt 경로·eval/<key>.json 이 같음 (resume 유지). 새 실험은 결과 key 칸에 EXP_NAME 을 적음.
  3. 진입 shell 둘째 줄 `# B20: 생성 영상 …` → `# 생성 영상 … (B20)`, log 첫 줄 `[B20: 이름]` → `[<EXP_NAME>] 이름 (B20)`.
  shell 몸통 안의 내부 key (_front_wan.sh 가 method 마다 정하는 B9·B13·B14) 와 workdir·ckpt·python 은 그대로.
"""
import argparse
import os
import re
import sys

TSV = "shells/others/physical_aware/_exp_keys.tsv"
EXP_SH = "shells/others/_exp.sh"
ASSIGN = re.compile(r"(^\s*|;\s*)TODO_ID=([A-Za-z][A-Za-z0-9_]*)(?=\s*(;|\n|$))", re.M)
HEAD = re.compile(r"\A(#![^\n]*\n)# (B[0-9]+[A-Za-z0-9_]*)(?: \(([^)]*)\))?:\s*([^\n]*)\n")
EXP_BODY = r'''#!/bin/bash
# 실험 key (사용자 2026-11-20: shell 안에서 TODO 번호를 배정하지 않음). 진입 shell 이 `source …/others/_exp.sh || exit 2` 로 부름.
#   EXP_NAME = 진입 shell 파일 이름 (.sh 뺀 것). 결과 key (TODO_ID: workdir·ckpt 경로·eval/<key>.json 에 이미 쓰인 값) 는 표 한 곳에서:
#   shells/others/physical_aware/_exp_keys.tsv  (EXP_NAME <tab> 결과 key <tab> 노션 번호 <tab> 짧은 이름). 새 실험은 결과 key 칸에 EXP_NAME.
#   표에 없으면 멈춤 (return 2). 같은 이름의 online·offline shell 은 같은 key.
EXP_NAME="$(basename "${BASH_SOURCE[1]:-$0}")"; EXP_NAME="${EXP_NAME%.new_layout}"; EXP_NAME="${EXP_NAME%.sh}"
_exp_row="$(awk -F'\t' -v e="${EXP_NAME}" '$1==e{print; exit}' "$(dirname "${BASH_SOURCE[0]}")/physical_aware/_exp_keys.tsv" 2> /dev/null)"
if [[ -z "${_exp_row}" ]]; then
  echo "[exp] ${EXP_NAME}: shells/others/physical_aware/_exp_keys.tsv 에 없음 (한 줄 더하기: <이름> <결과 key> <노션 번호> <짧은 이름>, tab 으로)" >&2; return 2
fi
IFS=$'\t' read -r _ TODO_ID EXP_NOTION EXP_TITLE < <(printf '%s\n' "${_exp_row}"); unset _exp_row   # here-string 은 bash 5.0 에서 tmp 파일을 씀 (DRY_RUN·읽기 전용; Codex r1)
'''
OLDMV = '    && mv "${RES_JSON}.tmp.$$" "${RES_JSON}"   # tmp → rename'
NEWMV = '    && mv "${RES_JSON}.tmp.$$" "${RES_JSON}" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패 (${RES_JSON})" >&2; exit 1; }   # tmp → rename'
NAMES_SRC = "shells/others/physical_aware/_todo.sh"


def todo_names(root):
    s = open(os.path.join(root, NAMES_SRC), encoding="utf-8").read()
    return dict(re.findall(r'\[([A-Za-z0-9_]+)\]="([^"]*)"', s))


def entries(root):
    out = []
    for top in ("shells/online", "shells/offline", "shells/others/check", "shells/others/exp_main"):
        for dp, _, fs in os.walk(os.path.join(root, top)):
            for n in sorted(fs):
                if not n.endswith((".sh", ".new_layout")) or n.startswith("_"):
                    continue
                p = os.path.relpath(os.path.join(dp, n), root)
                code = "\n".join(l for l in open(os.path.join(root, p), encoding="utf-8").read().split("\n") if not l.lstrip().startswith("#"))
                m = ASSIGN.search(code)
                if m:
                    out.append((p, m.group(2)))
    return out


def exp_name(p):
    return os.path.basename(p).split(".sh")[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root); os.chdir(root)
    names = todo_names(root)
    ent = entries(root)
    keys = {}
    if os.path.exists(TSV):                       # 지난 실행의 표 (이어서)
        for l in open(TSV, encoding="utf-8"):
            if l.strip() and not l.startswith("#"):
                f = l.rstrip("\n").split("\t"); keys[f[0]] = tuple(f[1:4])
    for p, k in ent:
        e = exp_name(p); notion = re.match(r"B[0-9]+[a-z]?", k).group(0) if re.match(r"B[0-9]+", k) else k
        row = (k, notion, names.get(k) or names.get(notion) or "")
        if e in keys and keys[e][0] != k:
            sys.exit(f"[exp] 같은 이름 {e} 가 다른 key ({keys[e][0]} ≠ {k}) — 멈춤")
        keys.setdefault(e, row)
    # 바꿀 내용
    changes = {}
    for p, k in ent:
        t0 = open(p, encoding="utf-8").read()
        rel = os.path.relpath(EXP_SH, os.path.dirname(p))
        src = f'source "$(dirname "${{BASH_SOURCE[0]}}")/{rel}" || exit 2'
        lines = t0.split("\n")
        for i, l in enumerate(lines):             # 주석이 아닌 줄의 첫 배정만
            if l.lstrip().startswith("#"):
                continue
            m = ASSIGN.search(l)
            if m:
                lines[i] = l[:m.start(0)] + m.group(1) + src + l[m.end(0):]
                break
        t = "\n".join(lines)
        t = HEAD.sub(lambda m: f"{m.group(1)}# {m.group(4)} ({m.group(2)}{', ' + m.group(3) if m.group(3) else ''})\n", t, count=1)
        changes[p] = t
    # log 첫 줄·LOOP_RESULTS 제목 (몸통 공용)
    extra = {}
    for f in ("shells/others/physical_aware/_todo.sh",):
        t0 = open(f, encoding="utf-8").read()
        t = t0.replace('echo "[${TODO_ID}: ${TODO_NAME}] (${MODE})', 'echo "[${EXP_NAME:-${TODO_ID}}] ${TODO_NAME} (${TODO_ID}, ${MODE})')
        t = t.replace('echo "## [${MODE}] ${TODO_ID}: ${TODO_NAME} — ', 'echo "## [${MODE}] ${EXP_NAME:-${TODO_ID}}: ${TODO_NAME} (${TODO_ID}) — ')
        t = t.replace(OLDMV, NEWMV)
        if t != t0:
            extra[f] = t
    tests = {}
    f = "utils_local/check/tests/physical_aware/test_b20_b28.py"
    if os.path.exists(f):
        t0 = open(f, encoding="utf-8").read()
        t = t0.replace('assert first.startswith(f"[{tid}: ")', 'assert f"({tid}" in first and first.startswith("[")').replace(
            'assert head.startswith(f"# {tid}: ")', 'assert head.rstrip().endswith(f"({tid})") or f"({tid}," in head')
        if t != t0:
            tests[f] = t
    tsv = "#EXP_NAME\t결과 key (workdir·ckpt·eval/<key>.json)\t노션 번호\t짧은 이름\n" + "".join(
        f"{e}\t{v[0]}\t{v[1]}\t{v[2]}\n" for e, v in sorted(keys.items()))
    print(f"[exp] 진입 shell 배정 {len(changes)} · 표 {len(keys)} 줄 · 몸통 {len(extra)} · 시험 {len(tests)}")
    if not a.apply:
        for p, k in ent[:5]:
            print(f"  {p}: TODO_ID={k} → EXP_NAME={exp_name(p)}")
        print("[exp] 계획만 (--apply 로 실제)"); return 0

    from utils_local.check import rename_shells_261120 as RN
    b = [] if os.environ.get("RENAME_SIM") == "1" else RN.busy(root)
    if b:
        print("[exp] 거부: 돌고 있는 실행이 있음", *b, sep="\n  ", file=sys.stderr); return 3

    def write(path, text):
        tmp = path + ".tmp_exp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        if os.path.exists(path):
            os.chmod(tmp, os.stat(path).st_mode)
        os.replace(tmp, path)
    write(TSV, tsv)                               # 표 먼저 (진입 shell 이 바로 읽을 수 있게)
    if not os.path.exists(EXP_SH) or open(EXP_SH, encoding="utf-8").read() != EXP_BODY:
        write(EXP_SH, EXP_BODY)
    for d in (changes, extra, tests):
        for p, t in d.items():
            write(p, t)
    print("[exp] 끝"); return 0


if __name__ == "__main__":
    sys.exit(main())
