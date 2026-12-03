"""shell 이름 바꾸기 + third_party 자리 옮기기 (2026-11-20 사용자 지시) — 기본은 계획만, --apply 로 실제.

하는 것
  1. 실험 shell 옮기기: research_log/shell_rename_map_261120.tsv (old → new). 같은 new 로 가는 짝 (exp_add 한 줄 앞단 + 본체) 은
     본체를 옮기고 앞단은 지운다. 옛 자리에 전달 stub 을 남기지 않는다 (사용자 11-20).
  2. utils_local/third_party → third_party (ROOT 바로 아래, 통째로).
  3. 참조 고치기 (shells/, utils_local/ (third_party 제외), research_log 의 현재 문서 (review·refine-logs·이번 조사 문서 제외), CLAUDE.md, README.md, env/):
     a. 옛 shell 경로 문자열 `shells/<mode>/<옛 나머지>` → `shells/<mode>/<새 나머지>` (<mode> 는 online·offline 또는 ${VAR}/$VAR).
     b. 옮긴 shell 과 shells/{online,offline}·others/physical_aware 안에서 옛 이름 `run_<…>.sh` (경로 없이) → 새 이름 (새 이름이 하나로 정해질 때만).
     c. `$(dirname "${BASH_SOURCE[0]}")/<상대>`·`$(dirname "$0")/<상대>` 를 옮긴 자리 기준으로 다시 계산.
     d. 손으로 정한 동적 자리 (PATCHES 표).
     e. third_party: `utils_local/third_party/` → `third_party/`, python `"utils_local", "third_party"` → `"third_party"`.
  4. 옮긴 shell 의 둘째 줄을 `# <ID>: <짧은 이름>` 로 (옛 "새 자리:" 줄은 바꿈).
  기록: research_log/shell_rename_done_261120.tsv (옮김·지움·고친 파일). 여러 번 돌려도 안전 (끝난 것은 건너뜀).
  거부: shells/{online,offline}/ 아래 shell 이나 third_party 를 쓰는 process 가 돌고 있으면 --apply 를 하지 않음 (exit 3).
"""
import argparse
import csv
import os
import re
import subprocess
import sys

MAP = "research_log/shell_rename_map_261120.tsv"
DONE = "research_log/shell_rename_done_261120.tsv"
TP_OLD, TP_NEW = "utils_local/third_party", "third_party"
SKIP_DOCS = ("research_log/physical_aware/review/", "research_log/physical_aware/refine-logs/", "research_log/jepa_openvid/",
             "research_log/shell_rename_plan_261120.md", "research_log/shell_rename_map_261120.tsv", "research_log/shell_rename_done_261120.tsv",
             "research_log/cleanup_survey_261120.md", "research_log/utils_local_size_261120.md",
             "research_log/shell_split_spectral_vjs_261120.md", "research_log/shell_split_map_261120.tsv", "research_log/shell_split_done_261120.tsv",
             "research_log/third_party_move_plan_261120.md", "research_log/shell_flatten_done_261120.tsv", "research_log/todo_id_removal_261120.md",
             "research_log/shell_ids_map_261120.tsv", "research_log/shell_ids_done_261120.tsv",
             "research_log/shell_proxy_map_261120.tsv", "research_log/shell_proxy_done_261120.tsv")
SELF_PY = "utils_local/check/rename_shells_261120.py"
TEXT_EXT = (".sh", ".py", ".md", ".txt", ".json", ".tsv", ".new_layout", "Dockerfile")
MODE_RE = r"(online|offline|others|\{online,offline\}|\*|\{\}|\{[A-Za-z_]*\}|\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*)"

# 손으로 정한 동적 자리 (파일, 옛 글, 새 글): 이름을 변수로 조립하는 곳
PATCHES = [
    # 본 표 묶음: {baselines,ours}/run_<method>_<model>.sh → {baselines,ours}/<method>_<model>.sh
    ("*/exp_main/lora_phys_gain/*_rows_*.sh", '/run_${m}_', '/${m}_'),
    ("*/exp_main/lora_phys_gain/*_rows_*.sh", '/run_$1_', '/$1_'),
    ("*/exp_main/lora_phys_gain/*_rows_*.sh", 'n="${s##*/run_}"', 'n="${s##*/}"'),
    ("*/exp_main/lora_phys_gain/*_rows_*.sh", 'baselines/run_', 'baselines/'),
    ("*/exp_main/lora_phys_gain/*_rows_*.sh", 'ours/run_', 'ours/'),
    ("*/exp_main/lora_phys_gain/all_rows_official.sh", '"${D}/run_all_${m}.sh"', '"${D}/all_rows_${m}.sh"'),
    ("shells/others/physical_aware/_front_cogvideox.sh", "Wan 판 run_${FM}_wan.sh", "Wan 판 ${FM}_wan.sh"),
    ("shells/others/physical_aware/_todo.sh", "(먼저 bash ${SELF}/run_$1.sh)", "(먼저 shells/README.md 대응표의 $1 shell)"),
    ("utils_local/check/tests/physical_aware/test_main_table.py", 'os.path.basename(f)[len("run_"):-len("_cogvideox.sh")]', 'os.path.basename(f)[:-len("_cogvideox.sh")]'),
    ("shells/others/check/smoke.sh", 'for md in online offline; do for t in B1 B2 B3 B4 B5; do\n    DRY_RUN=1 B_PYTHON="${PY}" bash shells/${md}/physical_aware/run_${t}.sh > /dev/null 2>&1; e=$?\n    echo "[smoke] ${md}/physical_aware/run_${t}.sh DRY_RUN exit ${e}"',
     'for md in online offline; do for t in exp_add/vjs_phy/full_vjs_measurable_intphys exp_add/vjs_phy/full_vjs_separates_phys exp_main/vjs_lora/vjs_reward_lora_improves_phys exp_main/vjs_lora/contrastive_vjs_beats_single_vjs exp_main/vjs_lora/vjs_lora_improves_pgml_metrics; do   # B1 B2 B3 B4 B5\n    DRY_RUN=1 B_PYTHON="${PY}" bash shells/${md}/${t}.sh > /dev/null 2>&1; e=$?\n    echo "[smoke] ${md}/${t}.sh DRY_RUN exit ${e}"'),
    ("utils_local/check/tests/physical_aware/test_b20_b28.py", '@pytest.mark.parametrize("mode", ["online", "offline"])\n@pytest.mark.parametrize("tid", ["B20",',
     'B2X = {"B20": "exp_main/vjs_gen_rank/vjs_ranks_gen_videos.sh", "B21": "exp_main/vjs_gen_rank/vjs_rank_agrees_pc_wmreward.sh",   # 2026-11-20 이름 바꾸기\n'
     '       "B24": "exp_main/bon_reward/vjs_bon_matches_wmreward_bon.sh", "B26": "exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh", "B28": "exp_main/vjs_gen_rank/vjs_triplets_agree_pc.sh"}\n\n\n'
     '@pytest.mark.parametrize("mode", ["online", "offline"])\n@pytest.mark.parametrize("tid", ["B20",'),
    ("utils_local/check/tests/physical_aware/test_b20_b28.py", 'f"shells/{mode}/physical_aware/run_{tid}.sh"', 'f"shells/{mode}/{B2X[tid]}"'),
    ("shells/others/check/check_layout.sh", 'G="${TARGET_GLOB:-run_*_wan21.sh}"', 'G="${TARGET_GLOB:-*_wan21.sh}"'),
    ("shells/others/check/check_layout.sh", '[[ "$(basename "${s}")" == run_all_* ]] && continue', '[[ "$(basename "${s}")" == all_rows_* ]] && continue'),
    ("shells/others/check/check_layout.sh", 'find shells/online/main_results shells/offline/main_results -type f', 'find shells/online/exp_main/lora_phys_gain shells/offline/exp_main/lora_phys_gain -type f'),
    ("shells/others/check/check_layout.sh", "(기본 대상: shells/{online,offline}/main_results/**/run_*_wan21.sh)", "(기본 대상: shells/{online,offline}/exp_main/lora_phys_gain/**/*_wan21.sh)"),
    ("shells/others/check/check_layout.sh", "TARGET_GLOB='run_*_wan.sh'", "TARGET_GLOB='*_wan.sh'"),
    ("shells/others/check/check_bench_protocol.sh", 'P="shells/${m}/main_results/physical_aware"; for f in run_all_wan run_all_wan21 run_all_cogvideox run_main_wan21; do',
     'P="shells/${m}/exp_main/lora_phys_gain"; for f in all_rows_wan all_rows_wan21 all_rows_cogvideox main_rows_wan21; do'),
]


PATCHES_SPLIT = [   # 2026-11-20 2 차: exp_main 을 spectral·vjs·_rows·_all 로 (research_log/shell_split_spectral_vjs_261120.md)
    ("*/exp_main/_all/all_methods_wan22.sh", 'bash "${D}/${s}_wan.sh"', 'bash "${D}/../_rows/${s}_wan22.sh"'),
    ("*/exp_main/_all/all_methods_wan21.sh", 'bash "${D}/${s}_wan21.sh"', 'bash "${D}/../_rows/${s}_wan21.sh"'),
    ("*/exp_main/_all/all_methods_cogvideox.sh", 'bash "${D}/${s}_cogvideox.sh"', 'bash "${D}/../_rows/${s}_cogvideox.sh"'),
    ("*/exp_main/_all/all_methods_wan22.sh", '"${D}/${g}/$1_wan.sh"', '"${D}/../_rows/${g}/$1_wan22.sh"'),
    ("*/exp_main/_all/*.sh", '"${D}/${g}/$1_', '"${D}/../_rows/${g}/$1_'),
    ("*/exp_main/_all/*.sh", '"${D}/${g}/${m}_', '"${D}/../_rows/${g}/${m}_'),
    ("*/exp_main/_all/*.sh", '"${D}/ours/', '"${D}/../_rows/ours/'),
    ("*/exp_main/_all/*.sh", '"${D}/baselines/', '"${D}/../_rows/baselines/'),
    ("*/exp_main/_all/all_methods_*.sh", 'bash "${D}/make_full_table_', '[[ "${ALL_SKIP_TABLE:-0}" == 1 ]] || bash "${D}/make_full_table_'),
    ("*/exp_main/_all/official_all_models.sh", 'bash "${D}/all_rows_${m}.sh"', 'bash "${D}/all_methods_$([[ ${m} == wan ]] && echo wan22 || echo "${m}").sh"'),
    ("utils_local/check/tests/common/test_front_wan.py", '"exp_main", "lora_phys_gain", g, f"{m}_wan.sh"', '"exp_main", "_rows", g, f"{m}_wan22.sh"'),
    ("utils_local/check/tests/common/test_lora_data_layout_261119.py", 'shells/{mode}/exp_main/lora_phys_gain/{g}/{m}_wan.sh', 'shells/{mode}/exp_main/_rows/{g}/{m}_wan22.sh'),
    ("utils_local/check/tests/physical_aware/test_main_table.py", 'shells/*/exp_main/lora_phys_gain/*/*_cogvideox.sh', 'shells/*/exp_main/_rows/*/*_cogvideox.sh'),
    ("utils_local/check/tests/lora_train/test_closed_network_fixes.py", 'f"shells/offline/exp_main/lora_phys_gain/{entry}"', 'f"shells/offline/exp_main/_all/{entry}"'),
    ("shells/others/check/check_layout.sh", 'find shells/online/exp_main/lora_phys_gain shells/offline/exp_main/lora_phys_gain -type f', 'find shells/online/exp_main/_rows shells/offline/exp_main/_rows -type f'),
    ("shells/others/check/check_bench_protocol.sh", 'P="shells/${m}/exp_main/lora_phys_gain"; for f in all_rows_wan all_rows_wan21 all_rows_cogvideox main_rows_wan21; do',
     'P="shells/${m}/exp_main/_all"; for f in all_methods_wan22 all_methods_wan21 all_methods_cogvideox main_table_wan21; do'),
    ("shells/others/check/check_bench_protocol.sh", 'ls "${P}"/bench_rows_*.sh', 'ls "${P}"/extra_benches_*.sh'),
    ("shells/others/check/smoke.sh", "exp_main/vjs_lora/", "exp_main/phy_aware/vjs/ours/"),   # B3·B4·B5 목록 (확장자 없음)
    ("utils_local/check/tests/*", "exp_main/lora_phys_gain", "exp_main/_rows"),          # 시험은 모두 행 shell 을 부름 (묶음은 위 test_closed_network 하나)
    ("utils_local/check/tests/*", '"exp_main", "lora_phys_gain"', '"exp_main", "_rows"'),
    ("shells/*", "exp_main/lora_phys_gain/table_<model>", "exp_main/_all/make_full_table_<model>"),
    ("shells/*", "exp_main/lora_phys_gain/{all_rows_wan,all_rows_wan21,all_rows_cogvideox,main_rows_wan21,bench_rows_*}",
     "exp_main/_all/{all_methods_wan22,all_methods_wan21,all_methods_cogvideox,main_table_wan21,extra_benches_*}"),
    ("shells/*", "exp_main/lora_phys_gain/", "exp_main/_rows/"),                          # 남은 주석 (행 shell 을 말함)
]


PATCHES_IDS = [   # 2026-11-20 3 차: 몸통·옛 판 shell 이름에서 번호 빼기 (research_log/shell_ids_map_261120.tsv)
    ("shells/others/check/smoke.sh", 'for t in B1 B2 B3 B4; do\n    DRY_RUN=1 B_PYTHON="${PY}" bash shells/others/exp_main/physical_aware/run_${t}.sh > /dev/null 2>&1; e=$?\n    echo "[smoke] physical_aware/run_${t}.sh DRY_RUN exit ${e}"',
     'for t in full_vjs_measurable_intphys_v1 full_vjs_separates_phys_v1 vjs_reward_lora_improves_phys_v1 contrastive_vjs_beats_single_vjs_v1; do   # 옛 판 (노션 B1~B4)\n    DRY_RUN=1 B_PYTHON="${PY}" bash shells/others/exp_main/physical_aware/${t}.sh > /dev/null 2>&1; e=$?\n    echo "[smoke] others/exp_main/physical_aware/${t}.sh DRY_RUN exit ${e}"'),
    ("shells/others/exp_main/physical_aware/online/*", 'bash "${HERE}/../run_B1.sh"', 'bash "${HERE}/../full_vjs_measurable_intphys_v1.sh"'),
    ("shells/others/exp_main/physical_aware/online/*", 'bash "${HERE}/../run_B2.sh"', 'bash "${HERE}/../full_vjs_separates_phys_v1.sh"'),
]


def rel(p, root):
    return os.path.relpath(p, root)


def load_map(root):
    rows = list(csv.DictReader(open(os.path.join(root, MAP), encoding="utf-8"), delimiter="\t"))
    return [(r["old"], r["new"], r["id"], r["name"]) for r in rows]


def is_front(path):
    """exp_add 한 줄 앞단: 주석 말고 실행 줄이 exec bash 하나."""
    lines = [l for l in open(path, encoding="utf-8") if l.strip() and not l.lstrip().startswith("#")]
    return len(lines) == 1 and lines[0].lstrip().startswith("exec bash")


def text_files(root):
    out = []
    for top in ("shells", "utils_local", "research_log", "env"):
        for dp, dn, fn in os.walk(os.path.join(root, top)):
            r = rel(dp, root)
            dn[:] = [d for d in dn if d not in ("__pycache__", ".git", "third_party", "h100_full", "ddiff")]
            for n in fn:
                p = os.path.join(r, n)
                if any(p.startswith(s) or p == s.rstrip("/") for s in SKIP_DOCS) or p == SELF_PY:
                    continue
                if p.startswith("utils_local/") and not p.startswith("utils_local/check/") and n.endswith((".py", ".json", ".yaml")):
                    continue   # 실험 code 는 고치지 않음: code 지문 (vrepa_gen wrapper_sha, B19 code_fp …) 이 바뀌면 resume 이 멈춤 (Codex 261120 r2)
                if n.endswith(TEXT_EXT) and os.path.getsize(os.path.join(root, p)) < 2_000_000:
                    out.append(p)
    for p in ("CLAUDE.md", "README.md"):
        out.append(p)
    return sorted(set(out))


def busy(root=None):
    """shells/{online,offline}/ shell·third_party 를 인자로 쓰거나, 작업 폴더가 ROOT 아래인 bash·python process (자기 자신·부모 제외)."""
    me = os.getpid(); root = os.path.realpath(root or os.getcwd())
    anc, q = set(), me   # 자기 조상 (이 도구를 부른 shell 들) 은 빼고
    while q > 1 and q not in anc:
        anc.add(q)
        try:
            q = int(open(f"/proc/{q}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    r = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines()
    hit = []
    for line in r:
        pid, _, args = line.strip().partition(" ")
        if not pid.isdigit() or int(pid) in anc or "rename_shells_261120" in args:
            continue
        try:
            cwd = os.path.realpath(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            cwd = ""
        exe = os.path.basename(args.split()[0]) if args.split() else ""
        in_root = (cwd == root or cwd.startswith(root + "/")) and re.match(r"(ba)?sh$|python[0-9.]*$|torchrun$|flock$|timeout$", exe)
        if re.search(r"shells/(online|offline)/|third_party/(VideoREPA|WMReward|PhysVid|PhyGenBench)|utils_local\.", args) or in_root:
            hit.append(line.strip()[:160])
    return hit


def plan_moves(root, rows):
    """→ moves [(old, new)], drops [old] (앞단), heads {new: (id, name)}."""
    by_new = {}
    for old, new, idn, name in rows:
        by_new.setdefault(new, []).append((old, idn, name))
    moves, drops, heads = [], [], {}
    for new, olds in by_new.items():
        exist = [o for o, _, _ in olds if os.path.exists(os.path.join(root, o))]
        heads[new] = (olds[0][1], olds[0][2])
        if not exist:
            continue
        bodies = [o for o in exist if not is_front(os.path.join(root, o))]
        if not bodies and os.path.exists(os.path.join(root, new)):   # 본체는 이미 옮겨졌고 앞단만 남음 (지난 실행이 끊김)
            drops += exist; continue
        if len(exist) == 1:
            moves.append((exist[0], new)); continue
        if len(bodies) != 1:
            sys.exit(f"[rename] {new}: 본체가 하나가 아님 {exist}")
        moves.append((bodies[0], new)); drops += [o for o in exist if o != bodies[0]]
    return moves, drops, heads


def suffix_rules(rows):
    """a. shells/<mode>/<옛 나머지> → shells/<mode>/<새 나머지> (mode 무관하게 같은 나머지)."""
    sub = {}
    for old, new, _, _ in rows:
        if old.split("/")[1] != new.split("/")[1]:   # mode 가 바뀌는 항목 (예 offline → others/check) 은 아래 full 규칙으로
            continue
        so, sn = old.split("/", 2)[2], new.split("/", 2)[2]
        sub[so] = sn
    keys = sorted(sub, key=len, reverse=True)
    pat = re.compile(r"shells/" + MODE_RE + r"/(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9_.])")
    return pat, sub


def base_rules(rows, any_name=False):
    """b. 옛 이름 → 새 이름 (하나로 정해질 때만)."""
    m = {}
    for old, new, _, _ in rows:
        m.setdefault(os.path.basename(old), set()).add(os.path.basename(new))
    return {k: next(iter(v)) for k, v in m.items() if len(v) == 1 and k != next(iter(v)) and (any_name or k.startswith(("run_", "make_table_")))}


DIRNAME_RE = re.compile(r'\$\(dirname "(\$\{BASH_SOURCE\[0\]\}|\$0)"\)/([A-Za-z0-9_./-]+)')


def fix_relative(text, old_path, new_path, moved_to, root):
    """c. 옛 자리 기준 상대 경로 → 새 자리 기준 (가리키는 것도 옮겼으면 그 새 자리)."""
    od, nd = os.path.dirname(old_path), os.path.dirname(new_path)

    def r(mo):
        tgt = os.path.normpath(os.path.join(od, mo.group(2)))
        tgt = moved_to.get(tgt, tgt)
        if not tgt.startswith(("shells", "utils_local", "third_party")) and tgt not in (".", ""):
            pass
        nr = os.path.relpath(tgt, nd) if tgt not in (".", "") else os.path.relpath(".", nd)
        return f'$(dirname "{mo.group(1)}")/{nr}'
    return DIRNAME_RE.sub(r, text)


def fnmatch_path(pat, p):
    import fnmatch
    return fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p, "shells/" + pat.lstrip("*/")) or fnmatch.fnmatch(p, pat.replace("*/", "shells/*/", 1))


def main(argv=None):
    global MAP, DONE, PATCHES
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no_third_party", action="store_true", help="(기본) third_party 는 옮기지 않음 — 남겨 둔 인자")
    ap.add_argument("--third_party", action="store_true", help="utils_local/third_party → third_party 도 옮김. 실험 python (vrepa_gen·videophy_eval·physvid_gen …) 의 경로와 code 지문이 바뀌므로 사용자 확인 뒤에만")
    ap.add_argument("--diff_dir", default="", help="계획 모드에서 바뀔 파일의 새 내용을 이 폴더에 씀 (검토용)")
    ap.add_argument("--map", default=MAP, help="대응표 tsv (old new id name …)")
    ap.add_argument("--done", default=DONE, help="옮긴 기록 tsv")
    ap.add_argument("--patchset", default="first", choices=("first", "split", "ids"), help="손으로 정한 동적 자리 묶음 (first = 11-20 1 차, split = spectral·vjs 2 차)")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    os.chdir(root)
    MAP, DONE = a.map, a.done
    if a.patchset == "split":
        PATCHES = PATCHES_SPLIT
    elif a.patchset == "ids":
        PATCHES = PATCHES_IDS
    rows = load_map(root)
    moves, drops, heads = plan_moves(root, rows)
    moved_to = {o: n for o, n, _, _ in rows}   # 표 전체 (지난 실행에서 이미 옮긴 것도: 끊긴 뒤 다시 할 때 상대 경로를 맞게; Codex split r1)
    if a.third_party:   # 실험 python 을 고치지 않는 이번 묶음에서는 third_party 를 옮기면 옛 경로를 읽게 됨 (Codex 261120 r4) → 거부
        print("[rename] 거부: --third_party 는 이번 정리에서 지원하지 않음 (지문 호환 처리 뒤 따로; research_log/third_party_move_plan_261120.md)", file=sys.stderr); return 2
    tp = False
    if a.diff_dir:   # 미리보기는 ROOT 밖이나 workdir/_tmp 아래만 (원본을 덮어쓰지 않게)
        dd = os.path.realpath(a.diff_dir)
        if not dd.startswith(os.path.join(root, "workdir", "_tmp") + "/"):
            print(f"[rename] 거부: --diff_dir 는 workdir/_tmp/ 아래여야 함 ({a.diff_dir})", file=sys.stderr); return 2
    if a.apply:
        b = [] if os.environ.get("RENAME_SIM") == "1" else busy(root)   # RENAME_SIM=1: 시험용 사본에서만 (돌고 있는 실행 검사 건너뜀)
        if b:
            print("[rename] 거부: 돌고 있는 실행이 있음 (끝난 뒤 같은 명령)", *b, sep="\n  ", file=sys.stderr); return 3
    pat, sub = suffix_rules(rows)
    full = {o: n for o, n, _, _ in rows if o.split("/")[1] != n.split("/")[1]}
    pat2 = re.compile(r"(?<![A-Za-z0-9_/.])(" + "|".join(re.escape(k) for k in sorted(sub, key=len, reverse=True) if k.startswith("exp_main/")) + r")(?![A-Za-z0-9_.])") if (sub and a.patchset == "split") else None
    bases = base_rules(rows, any_name=(a.patchset in ("split", "ids")))
    lb = r"(?<=physical_aware/)|(?<=\)/)|(?<=check/)|" if a.patchset == "ids" else ""   # ids: 몸통·helper 이름 (wd_shell common/physical_aware/B6.sh, $(dirname …)/_b9_dirs.sh)
    base_pat = re.compile(r"(?:" + lb + r"(?<=\}/)|(?<=baselines/)|(?<=ours/)|(?<![A-Za-z0-9_/.$]))(" + "|".join(re.escape(k) for k in sorted(bases, key=len, reverse=True)) + r")(?![A-Za-z0-9_.])")
    files = text_files(root)
    # 옮길 파일은 옛 자리 내용을 새 자리 이름으로 다룸
    new_text, hits = {}, {"a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0, "head": 0}
    srcs = {o: n for o, n in moves}
    for p in files:
        if p in drops:
            continue
        dest = srcs.get(p, p)
        if dest.endswith(".new_layout") and p not in srcs:
            pass
        try:
            t0 = open(p, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        t = t0
        for fo, fn_ in full.items():
            t, n = re.subn(re.escape(fo) + r"(?![A-Za-z0-9_.])", fn_, t); hits["a"] += n
        t, n = pat.subn(lambda m: f"shells/{m.group(1)}/{sub[m.group(2)]}", t); hits["a"] += n
        if a.patchset == "split":   # shells/<mode>/ 없이 쓴 exp_main/<옛 묶음>/<이름>.sh (README·smoke 의 목록 등)
            t, n = pat2.subn(lambda m: sub[m.group(1)], t); hits["a"] += n
        t, n = MR_DIR.subn(_main_line, t); hits["f"] += n
        t, n = PY_JOIN.subn(_join_line, t); hits["f"] += n
        if dest.startswith(("shells/online/", "shells/offline/", "shells/others/physical_aware/", "shells/others/check/", "utils_local/", "research_log/")) or dest in ("CLAUDE.md", "README.md") or p in srcs:
            t, n = base_pat.subn(lambda m: bases[m.group(1)], t); hits["b"] += n
        if p.endswith((".sh", ".new_layout")) and (p in srcs or DIRNAME_RE.search(t)):   # (몸통 이름 바꾸기 ids 도 같은 규칙)
            t2 = fix_relative(t, p, dest, moved_to, root) if p in srcs else _fix_targets(t, p, moved_to)
            hits["c"] += t2 != t; t = t2
        for fp, o, nw in PATCHES:
            if fnmatch_path(fp, dest) and o in t and not (o in nw and nw in t):   # 새 글이 옛 글을 품는 patch 는 한 번만
                t = t.replace(o, nw); hits["d"] += 1
        if tp:
            t, n1 = re.subn(r"utils_local/third_party/", "third_party/", t)
            t, n2 = re.subn(r'"utils_local",\s*"third_party"', '"third_party"', t)
            t, n3 = re.subn(r"utils_local/third_party(?=[\s`'\")]|$)", "third_party", t, flags=re.M)
            hits["e"] += n1 + n2 + n3
        if p in srcs and dest.endswith(".sh"):
            idn, name = heads[dest]
            t2 = _set_head(t, idn, name); hits["head"] += t2 != t; t = t2
        if t != t0 or p in srcs:
            new_text[p] = (dest, t)
    changed = [p for p, (d, t) in new_text.items() if p not in srcs]
    print(f"[rename] 옮김 {len(moves)} · 앞단 지움 {len(drops)} · 참조 고친 파일 {len(changed)} · third_party {'옮김' if tp else '안 함'} · 규칙 {hits}")
    if a.diff_dir:
        for p, (d, t) in new_text.items():
            q = os.path.join(a.diff_dir, d); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, "w", encoding="utf-8").write(t)
        print(f"[rename] 새 내용 → {a.diff_dir}")
    if not a.apply:
        for o, n in moves[:5]:
            print(f"  mv {o} → {n}")
        print("[rename] 계획만 (--apply 로 실제)"); return 0
    for o, n in moves:   # 새 자리에 이미 있으면 (지난 실행이 새 파일을 쓰고 옛 것을 지우기 전에 끊김): 같은 내용일 때만 이어 함
        if os.path.exists(n) and open(n, encoding="utf-8").read() != new_text[o][1]:
            print(f"[rename] 거부: 새 자리에 다른 내용의 파일이 있음 {n}", file=sys.stderr); return 2
    n_log = [0]
    logf = open(DONE, "a", encoding="utf-8")

    def log(*r):   # 단위마다 바로 기록
        logf.write("\t".join(r) + "\n"); logf.flush(); n_log[0] += 1

    def write(path, text, mode_from):
        tmp = path + ".tmp_rename"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, os.stat(mode_from).st_mode); os.replace(tmp, path)
    for o, n in moves:   # 1) 새 자리에 새 내용 (tmp → rename) → 2) 옛 것 지움. 옛 자리 내용은 바꾸지 않으므로 끊겨도 다시 계산이 같음
        os.makedirs(os.path.dirname(n), exist_ok=True)
        if not os.path.exists(n):
            write(n, new_text[o][1], o)
        os.remove(o); log("move", o, n)
    for d in drops:
        os.remove(d); log("drop_front", d, moved_to[d])
    for p, (d, t) in new_text.items():   # 3) 옮기지 않는 파일의 참조 (규칙이 멱등이라 끊겨도 같은 결과)
        if p not in srcs:
            write(p, t, p); log("edit", p, "")
    if tp:
        os.rename(TP_OLD, TP_NEW); log("move", TP_OLD, TP_NEW)
    for dp, dn, fn in sorted(os.walk("shells"), reverse=True):   # 빈 옛 폴더 (안쪽부터; 지금 비었는지 다시 봄)
        if dp.startswith(("shells/online/", "shells/offline/")) and not os.listdir(dp):
            os.rmdir(dp); log("rmdir", dp, "")
    logf.close()
    print(f"[rename] 끝: 기록 {n_log[0]} 줄 → {DONE}"); return 0


MR_DIR = re.compile(r"^.*shells/" + MODE_RE + r"/main_results/physical_aware.*$", re.M)
MR_TOK = [(re.compile(r"shells/" + MODE_RE + r"/main_results/physical_aware"), r"shells/\1/exp_main/lora_phys_gain"),
          (re.compile(r"(?<![A-Za-z0-9_])run_(\*|\{[a-z_]*\}|<method>|\$\{?[a-z_0-9]+\}?)_"), r"\1_"),
          (re.compile(r"(?<![A-Za-z0-9_])make_table_"), "table_"), (re.compile(r"(?<![A-Za-z0-9_])run_all_"), "all_rows_"),
          (re.compile(r"(?<![A-Za-z0-9_])run_bench_"), "bench_rows_"), (re.compile(r"(?<![A-Za-z0-9_])run_main_"), "main_rows_"),
          (re.compile(r"(?<![A-Za-z0-9_])run_rest_"), "rest_rows_")]


PY_JOIN = re.compile(r'^.*"shells",\s*(?:"online"|"offline"|[a-z_]+),\s*"main_results"(?:,\s*"physical_aware")?.*$', re.M)


def _join_line(mo):
    """g. python os.path.join(…, "shells", <mode>, "main_results", "physical_aware", …) 꼴 줄."""
    line = re.sub(r'("shells",\s*(?:"online"|"offline"|[a-z_]+),\s*)"main_results",\s*"physical_aware"', r'\1"exp_main", "lora_phys_gain"', mo.group(0))
    line = re.sub(r'("shells",\s*(?:"online"|"offline"|[a-z_]+),\s*)"main_results"\)', r'\1"exp_main")', line)
    line = re.sub(r'f"run_\{([a-z_]+)\}_', r'f"{\1}_', line)
    return line


def _main_line(mo):
    """f. 옛 본 표 폴더 (shells/<mode>/main_results/physical_aware) 를 말하는 줄: 폴더 + 그 줄의 run_<method>_·make_table_·run_all_ 꼴."""
    line = mo.group(0)
    for r, n in MR_TOK:
        line = r.sub(n, line)
    return line


def _fix_targets(t, p, moved_to):
    """옮기지 않는 shell 안의 상대 경로가 옮긴 shell 을 가리키면 고침."""
    od = os.path.dirname(p)

    def r(mo):
        tgt = os.path.normpath(os.path.join(od, mo.group(2)))
        if tgt in moved_to:
            return f'$(dirname "{mo.group(1)}")/{os.path.relpath(moved_to[tgt], od)}'
        return mo.group(0)
    return DIRNAME_RE.sub(r, t)


def _set_head(t, idn, name):
    lines = t.split("\n")
    if not lines or not lines[0].startswith("#!"):
        return t
    if idn == "keep":
        return t
    want = f"# {idn}: {name}" if idn not in ("main", "–") else f"# {name}"
    if len(lines) > 1 and lines[1].startswith("# 새 자리:"):
        lines[1] = want
    elif len(lines) > 1 and lines[1].startswith(f"# {idn}:"):
        return t
    else:
        lines.insert(1, want)
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
