"""ckpt·workdir·shells 경로 규칙 점검 (CPU, 파일을 쓰지 않음). 규칙: ~/.claude/CLAUDE.md 전역 규칙 4·5, research_log/physical_aware/WORKDIR_LAYOUT_261119.md.

  python -m utils_local.check.check_layout --root . --logs <DRY_RUN log …>   → 규칙에 어긋난 경로·shell 을 출력, 있으면 exit 1
log 안의 ckpt/…·workdir/… 경로와 shells/ 아래 run_*.sh 자리를 검사한다. Wan2.2 의 옛 LoRA 자리처럼 이미 끝난 결과는 LEGACY 로 허용.
workdir = <online|offline>/<exp_main|exp_smoke>/<ckpt>/<method>/<k=v>/…/{results/<prompt_name>, eval/physical_aware/<bench>/<N>, eval/train,
record/<prompt_name>/<N>, record/<prompt_name>/generation.txt, record/train}. 설정 이름 (vp344_seed42_…) 은 이 세 곳의 폴더가 될 수 없고, 영상은 record 에 두지 않는다.
offline shell 의 log 가 workdir/online 을 가리키면 (또는 그 반대) 위반."""
import argparse
import os
import re
import sys

KV = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=[^/=]+$")
SEED = re.compile(r"^seed=\d+$")
METHOD = re.compile(r"^[a-z0-9]+$")
AREAS = ("results", "eval", "record")
MODES = ("online", "offline")
EXPS = ("exp_main", "exp_smoke")
PROMPT_NAMES = ("videophy", "videophy2", "phygenbench")
PROMPT_N = re.compile(r"^((first)?\d+|all)$")                    # 344 · 10 · first10 · 590 · 160 (wd_layout.prompt_n)
SETTING_NAME = re.compile(r"_seed\d")                            # vp344_seed42_480x832x81: results·eval·record 아래 폴더로 쓰면 안 됨
TOP_OTHER = ("run.pid", "jepa_score", "check", "_tmp")           # method 결과가 아닌 workdir 바로 아래 자리
RECORD_OTHER = ("train", "split", "superseded")                  # record/<prompt_name> 이 아닌 자리 (학습 기록·B18 split·옛 code 판)
LOG_MODE = re.compile(r"shells_(online|offline)_")               # check_layout.sh 의 log 이름 (shell 경로의 / 를 _ 로 바꿈)
LEGACY_OURS = ("Wan2.2-TI2V-5B-Diffusers", "CogVideoX-5b")     # 규칙 전에 끝난 결과가 있는 바탕 모델
BASELINE_LOSSES = ("pgml_loss", "pgml_trans_loss", "repa", "videorepa")
PATH_RE = re.compile(r"(?:^|[\s=\"'(])(?:[^\s\"'()=]*/)?((?:ckpt/(?:lora_ckpt|original_ckpt)|workdir)/[^\s\"'()|,;]*)")


def check_area(rest):
    """method 폴더 아래 results·eval·record 의 구조. rest[0] = 영역 이름."""
    area, q = rest[0], rest[1:]
    bad = [x for x in q if SETTING_NAME.search(x) and not x.endswith((".mp4", ".csv", ".json", ".txt", ".log"))]
    if bad:
        return f"{area} 아래에 설정 이름 폴더를 두지 않음 (<prompt_name>·<N> 으로): {bad[0]}"
    if not q:
        return None
    if area == "results":
        return None if q[0] in PROMPT_NAMES else f"results 아래는 {PROMPT_NAMES} 만: {q[0]}"
    if area == "eval":
        if q[0] == "train":
            return None
        if q[0] != "physical_aware":
            return f"eval 아래는 physical_aware · train 만: {q[0]}"
        return None if len(q) < 3 or PROMPT_N.match(q[2]) else f"eval/physical_aware/<bench>/ 아래는 prompt 수 N (344 · 10 · first10 …): {q[2]}"
    if q[0] in RECORD_OTHER:
        return None
    if q[0] not in PROMPT_NAMES:
        return f"record 아래는 {PROMPT_NAMES} · {RECORD_OTHER} 만: {q[0]}"
    if q[-1].endswith(".mp4") or "videos" in q:
        return "최종 영상은 results/<prompt_name>/ 에만 (record 에 영상 없음)"
    if len(q) > 1 and q[1] != "generation.txt" and not PROMPT_N.match(q[1]):
        return f"record/<prompt_name>/ 아래는 generation.txt 와 prompt 수 N 만: {q[1]}"
    return None


def check_workdir(p):
    q = p.split("/")[1:]
    if not q or not q[0] or q[0] == "_analysis" or q[0] in TOP_OTHER:
        return None
    if q[0] not in MODES:
        return "옛 구조 (workdir/<online|offline>/<exp_main|exp_smoke>/<ckpt>/… 이어야 함)"
    if len(q) < 2:
        return None
    if q[1] not in EXPS:
        return f"옛 구조 (workdir/{q[0]}/ 아래는 {EXPS} 만): {q[1]}"
    q = q[2:]                                                        # q[0] = <ckpt>
    if len(q) < 2:
        return None
    if q[1] in ("_tables", "_runs", "_data"):
        return None if len(q) < 3 or q[2] == "physical_aware" else f"{q[1]} 아래는 physical_aware 만: {q[2]}"
    if q[1].startswith("_"):
        return f"모르는 공용 폴더 {q[1]}"
    rest = q[2:]
    keys = []
    while rest and "=" in rest[0]:
        keys.append(rest.pop(0))
    bad = [k for k in keys if not KV.match(k)]
    if bad:
        return f"설정 폴더는 k=v 하나씩: {bad}"
    if any(k.startswith("res=") for k in keys) and not SEED.match(keys[-1]):        # 학습한 method 만 seed 폴더 (wmreward 등 학습 없는 것은 없음)
        return f"설정 폴더의 마지막은 seed=S: {keys[-1]}"
    if rest and rest[0] not in AREAS:
        return f"method 폴더 아래는 {AREAS} 만: {rest[0]}"
    return check_area(rest) if rest else None


def check_log_mode(log_name, p):
    """offline shell 의 log 에 workdir/online 경로 (또는 그 반대) 가 있으면 이유."""
    m = LOG_MODE.search(log_name); q = p.split("/")
    if m and len(q) > 1 and q[0] == "workdir" and q[1] in MODES and q[1] != m.group(1):
        return f"{m.group(1)} shell 이 workdir/{q[1]} 을 씀 (WD_MODE 확인)"
    return None


def check_lora(p):
    q = p.split("/")[2:]
    if not q or not q[0]:
        return None
    if q[0] not in ("ours", "baselines"):
        return "lora_ckpt 아래는 ours · baselines 만"
    tail = q[4:] if q[0] == "baselines" else q[4:]
    if q[0] == "baselines":
        if len(q) > 1 and not METHOD.match(q[1]):
            return f"baseline 방법 이름은 소문자 한 단어: {q[1]}"
    elif len(q) > 2 and q[2] in BASELINE_LOSSES and q[1] not in LEGACY_OURS:
        return f"baseline 방법의 LoRA 는 lora_ckpt/baselines/<방법>/ 아래: {q[2]}"
    if len(q) >= 6 and not SEED.match(tail[1] if len(tail) > 1 else ""):
        return f"<ID>/<hp>/seed=S 꼴이 아님: {'/'.join(tail[:2])}"
    return None


def check_original(p):
    q = p.split("/")[2:]
    if len(q) >= 2 and q[0] == "baselines" and len(q) >= 3 and q[2] not in ("teacher", "released"):
        return f"baselines/<방법>/ 아래는 teacher · released 만: {q[2]}"
    return None


def check_path(p):
    p = p.rstrip("/.:")
    if "<" in p or "…" in p or "$" in p:                          # 설명 글의 틀 (실제 경로가 아님)
        return None
    if p.startswith("workdir/"):
        return check_workdir(p)
    if p.startswith("ckpt/lora_ckpt/"):
        return check_lora(p)
    if p.startswith("ckpt/original_ckpt/"):
        return check_original(p)
    return None


# 2026-11-20 사용자 규칙: shells/<online|offline>/<exp_main|exp_add>/<묶음 2–3 낱말>/[baselines|ours/]<보이고자 하는 바>.sh
# 묶음 = 대상+성질 1–3 낱말 (spectral·vjs·vjs_phy·baseline_repro …), exp_main/_rows/{baselines,ours}/<method>_<model>.sh = 본 표 행 (vs_* 가 부름), exp_main/_all/ = 두 계열 묶음 (2026-11-20 2 차)
SHELL_NEW = re.compile(r"^shells/(online|offline)/(exp_main|exp_add)/(_rows/(baselines|ours)|_all|[a-z][a-z0-9]*(_[a-z0-9]+){0,2}(/[a-z][a-z0-9_]*){0,2})/[a-z][a-z0-9_]*\.sh$")   # 예 exp_main/phy_aware/vjs/ours/vjs_rw.sh
OLD_NAME = re.compile(r"(^|/)run_(?!all\.sh$)[A-Za-z0-9_]+\.sh$")   # 영역 전체 run_all.sh 는 사용자 확정 이름   # TODO 번호·method 이름 파일 (옛 꼴): 경고
SHELL_OK = (SHELL_NEW,
            re.compile(r"^shells/(online|offline)/exp_main/lora_phys_gain/((baselines|ours)/)?[a-z][a-z0-9_]*\.sh$"),   # 11-20 1 차 자리 (2 차로 옮기기 전)
            re.compile(r"^shells/(online|offline)/main_results/[a-z_]+/(baselines|ours)/run_[a-z0-9_]+_[a-z0-9]+\.sh$"),
            re.compile(r"^shells/(online|offline)/main_results/[a-z_]+/(make_table|run_all|run_bench|run_main|run_rest)_[a-z0-9]+\.sh$"),
            re.compile(r"^shells/(online|offline)/exp_add/[a-z_]+/run_[A-Za-z0-9_]+\.sh$"))


def check_shell(rel):
    return None if any(r.match(rel) for r in SHELL_OK) else "shells/{online,offline}/{main_results/<topic>/{baselines,ours},exp_add/<topic>} 자리가 아님"


def shell_warnings(root):
    """새 규칙 경고 (exit 에 영향 없음): 옛 꼴 이름 (run_<ID>.sh·run_<method>_<model>.sh·make_table_*), 새 자리 꼴이 아님, 같은 TODO 의 online·offline 자리가 다름.
    `_` 로 시작하는 helper·`_cfg.sh` 와 한 줄 전달 stub 은 건너뜀."""
    warn, todo = [], {}
    for mode in MODES:
        top = os.path.join(root, "shells", mode)
        for dp, _, fs in os.walk(top):
            for n in sorted(fs):
                if not n.endswith(".sh") or n.startswith("_"):
                    continue
                f = os.path.join(dp, n); rel = os.path.relpath(f, root)
                try:
                    txt = open(f, encoding="utf-8", errors="replace").read()
                except OSError:
                    continue
                if "전달 script" in txt.split("\n", 3)[1:3].__str__():
                    continue
                if OLD_NAME.search(rel):
                    warn.append((rel, "옛 꼴 이름 (TODO 번호·method 이름) — 보이고자 하는 바 이름으로"))
                elif not SHELL_NEW.match(rel):
                    warn.append((rel, "shells/<mode>/<exp_main|exp_add>/<묶음>/<보이고자 하는 바>.sh 자리가 아님"))
                m = re.search(r"^TODO_ID=([A-Za-z0-9_]+)", txt, re.M)
                if m:
                    todo.setdefault(m.group(1), {}).setdefault(mode, set()).add(rel.split("/", 2)[2])
    for idn, d in sorted(todo.items()):
        if len(d) == 2 and not (d["online"] & d["offline"]):
            warn.append((idn, f"online·offline 자리가 다름: {sorted(d['online'])} ≠ {sorted(d['offline'])}"))
    return warn


def top_violations(root):
    """shells/ 맨 위는 online/·offline/·others/·README.md 만 (사용자 2026-11-20) — 위반."""
    top = os.path.join(root, "shells")
    return [("top", f"shells/{n}", "shells/ 맨 위는 online·offline·others·README.md 만") for n in (sorted(os.listdir(top)) if os.path.isdir(top) else [])
            if n not in ("online", "offline", "others", "README.md")]


def paths_in(text):
    return sorted({m.group(1) for line in text.splitlines() for m in PATH_RE.finditer(line)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="."); ap.add_argument("--logs", nargs="*", default=[]); ap.add_argument("--shell_glob", default="_wan21.sh", help="이 글로 끝나는 shell 만 자리 검사")
    a = ap.parse_args(argv)
    bad = []
    for f in a.logs:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for p in paths_in(fh.read()):
                why = check_path(p) or check_log_mode(os.path.basename(f), p)
                if why:
                    bad.append((os.path.basename(f), p, why))
    n_sh = 0
    for mode in ("online", "offline"):
        for dp, _, fs in os.walk(os.path.join(a.root, "shells", mode, "exp_main")):
            for n in fs:
                if n.endswith(a.shell_glob):
                    n_sh += 1; rel = os.path.relpath(os.path.join(dp, n), a.root)
                    why = check_shell(rel)
                    if why:
                        bad.append(("shell", rel, why))
    bad += top_violations(a.root)
    for x in shell_warnings(a.root):
        print("[check_layout] 경고:", *x, sep=" | ")
    for x in bad:
        print("[check_layout] 위반:", *x, sep=" | ")
    print(f"[check_layout] log {len(a.logs)} 개 · shell {n_sh} 개 검사, 위반 {len(bad)} 건")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
