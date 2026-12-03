"""shells/<mode>/exp_main/phy_aware/{spectral,vjs}/ 만들기 (2026-11-20 사용자 확정 구조):

  exp_main/phy_aware/spectral/baselines/{base,base_lora,pgml,pgml_trans}.sh   ours/lpmc.sh
  exp_main/phy_aware/vjs/baselines/{base,base_lora,videorepa,videorepa_released,physvid,wmreward}.sh
  exp_main/phy_aware/vjs/ours/{aprx_vjs,vjs_rw,vjs_rw_temporal,vjs_infonce,vjs_infonce_temporal,vjs_draft,vjs_guidance}.sh
  exp_main/phy_aware/<area>/make_table.sh · run_all.sh
  - <method>.sh = method 하나 (학습 → 생성 → physical aware 평가). 바탕 모델은 MODEL env (wan22 기본 · wan21 · cogvideox) 로 고르고,
    실제 일은 지금의 행 shell `exp_main/_rows/<g>/<code 이름>_<MODEL>.sh` 가 함 (workdir·ckpt 경로 그대로 = resume 유지).
    base = Wan·CogVideoX 원본 (학습 없음, code 이름 baseline), base_lora = flow matching (L_FM) 만 LoRA (code 이름 base), lpmc = lpmc_trans.
  - make_table.sh = 그 영역 행만의 표 (`_all/make_full_table_<MODEL>.sh` 에 ROWS·TBL_TAG=<area>; 전체 표를 덮지 않음)
  - run_all.sh = 그 영역 행 전부 (`_all/all_methods_<MODEL>.sh` 에 ONLY + ALL_SKIP_TABLE=1, 그 목록 밖 행은 _rows 직접) → make_table.sh

  python -m utils_local.check.split_vs_shells_261120 [--apply]   (기본: 계획만). 이 도구가 쓴 파일은 마지막 줄에 내용 sha 가 있고,
  손으로 고친 파일 (sha 가 안 맞음) 은 덮지 않음.
"""
import argparse
import hashlib
import os
import sys

MARK = "# 생성: utils_local/check/split_vs_shells_261120.py"
SHA_TAG = "# 생성 내용 sha256: "
MODELS = {"wan22": "Wan2.2-TI2V-5B", "wan21": "Wan2.1-T2V-1.3B", "cogvideox": "CogVideoX-5B"}
AREAS = {   # (파일 이름, code 이름, 설명)
    "spectral": {"desc": "주파수·위상 기반 motion loss",
                 "baselines": [("base", "baseline", "Wan·CogVideoX 원본 (학습 없음)"), ("base_lora", "base", "flow matching (L_FM) 만 LoRA"),
                               ("pgml", "pgml", "PGML full motion loss LoRA"), ("pgml_trans", "pgml_trans", "PGML translation loss LoRA")],
                 "ours": [("lpmc", "lpmc_trans", "LPMC translation loss LoRA")]},
    "vjs": {"desc": "V-JEPA score (VJS) 기반 loss·reward",
            "baselines": [("base", "baseline", "Wan·CogVideoX 원본 (학습 없음)"), ("base_lora", "base", "flow matching (L_FM) 만 LoRA"),
                          ("videorepa", "videorepa", "VideoREPA (우리가 다시 학습)"), ("videorepa_released", "videorepa_released", "VideoREPA 공개 LoRA"),
                          ("physvid", "physvid", "PhysVid 공개 가중치"), ("wmreward", "wmreward", "WMReward Best-of-N (base 생성 뒤)")],
            "ours": [("aprx_vjs", "aprx_vjs", "근사 VJS 보조 loss LoRA"), ("vjs_rw", "vjs_rw", "VJS reward-weighted LoRA"),
                     ("vjs_rw_temporal", "vjs_rw_temporal", "VJS reward-weighted (temporal) LoRA"), ("vjs_infonce", "vjs_infonce", "VJS InfoNCE LoRA"),
                     ("vjs_infonce_temporal", "vjs_infonce_temporal", "VJS InfoNCE (temporal) LoRA"), ("vjs_draft", "vjs_draft", "VJS 미분 (DRaFT) LoRA"),
                     ("vjs_guidance", "vjs_guidance", "VJS guidance (학습 없음; 생성 설정이 따로라 표·run_all 에는 안 넣음)")]},
}
NO_TABLE = {"vjs_guidance"}            # 생성 설정 (EVAL_SET·GEN_*·NFE) 을 따로 정해 같은 조건 비교가 안 됨 (Codex split r2)
IN_LIST = {"wan22": set("baseline base videorepa pgml pgml_trans aprx_vjs vjs_rw vjs_rw_temporal lpmc_trans vjs_infonce vjs_infonce_temporal vjs_draft wmreward".split()),
           "wan21": set("baseline physvid base videorepa pgml pgml_trans aprx_vjs vjs_rw vjs_rw_temporal lpmc_trans vjs_infonce vjs_infonce_temporal".split()),
           "cogvideox": set("baseline videorepa_released base videorepa pgml pgml_trans aprx_vjs vjs_rw vjs_rw_temporal lpmc_trans vjs_infonce vjs_infonce_temporal".split())}


def avail(root, mode, g, code):
    d = os.path.join(root, "shells", mode, "exp_main", "_rows", g)
    return [m for m in MODELS if os.path.isfile(os.path.join(d, f"{code}_{m}.sh"))]


def header(title, purpose, rel, extra):
    return (f"#!/bin/bash\n# {title}\n# {'=' * 101}\n# 목적: {purpose}\n{extra}"
            f"# Run:  bash {rel}            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)\n"
            f"{MARK} (손으로 고치면 다음 생성에서 덮지 않음)\n# {'=' * 101}\n")


def method_shell(mode, area, g, name, code, desc, models):
    rel = f"shells/{mode}/exp_main/phy_aware/{area}/{g}/{name}.sh"
    h = header(f"phy_aware/{area} {'baseline' if g == 'baselines' else 'ours'}: {name} — {desc}",
               f"{desc} 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)", rel,
               f"# 몸통: exp_main/_rows/{g}/{code}_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: {' · '.join(models)}\n")
    dflt = "wan22" if "wan22" in models else models[0]   # 그 method 가 있는 바탕 모델이 하나면 그것이 기본
    return h + (f'M="${{MODEL:-{dflt}}}"; case " {" ".join(models)} " in *" ${{M}} "*) ;; *) echo "[{area}/{name}] MODEL=${{M}} 는 없음 (있는 것: {" ".join(models)})" >&2; exit 2;; esac\n'
                f'exec bash "$(cd "$(dirname "${{BASH_SOURCE[0]}}")/../../../_rows/{g}" && pwd -P)/{code}_${{M}}.sh" "$@"\n')


def area_rows(root, mode, area):
    out = []
    for g in ("baselines", "ours"):
        for name, code, desc in AREAS[area][g]:
            ms = avail(root, mode, g, code)
            if ms:
                out.append((g, name, code, desc, ms))
    return out


def table_shell(mode, area, rows):
    rel = f"shells/{mode}/exp_main/phy_aware/{area}/make_table.sh"
    case = "\n".join(f"  {m}) ROWS_={','.join(c for _, _, c, _, ms in rows if m in ms and c not in NO_TABLE)};;" for m in MODELS
                     if any(m in ms and c not in NO_TABLE for _, _, c, _, ms in rows))
    h = header(f"phy_aware/{area}: 표 — {AREAS[area]['desc']}", f"{area} 영역 baseline·ours 행만 한 표로 (끝난 행만; CPU)", rel,
               f"# 표:   _all/make_full_table_<MODEL>.sh 에 ROWS·TBL_TAG={area} (workdir/…/_tables/physical_aware/videophy/<setting>/main/{area}/)\n")
    return h + (f'M="${{MODEL:-wan22}}"\ncase "${{M}}" in\n{case}\n  *) echo "[{area}/make_table] MODEL=${{M}} 는 없음" >&2; exit 2;;\nesac\n'
                f'ROWS="${{ROWS:-${{ROWS_}}}}" TBL_TAG="{area}" exec bash "$(cd "$(dirname "${{BASH_SOURCE[0]}}")/../../_all" && pwd -P)/make_full_table_${{M}}.sh" "$@"\n')


def runall_shell(mode, area, rows):
    rel = f"shells/{mode}/exp_main/phy_aware/{area}/run_all.sh"
    lines = []
    for m in MODELS:
        sel = [(g, c) for g, _, c, _, ms in rows if m in ms and c not in NO_TABLE]
        if sel:
            only = " ".join(c for _, c in sel if c in IN_LIST[m]); direct = " ".join(f"{g}/{c}" for g, c in sel if c not in IN_LIST[m])
            lines.append(f"  {m}) ONLY_='{only}'; DIRECT_='{direct}';;")
    h = header(f"phy_aware/{area}: 영역 전체 — {AREAS[area]['desc']}", f"{area} 영역 baseline·ours 행을 같은 조건으로 학습 → 생성 → 평가하고 영역 표를 만듦", rel,
               "# 행:   _all/all_methods_<MODEL>.sh (ONLY, ALL_SKIP_TABLE=1; 학습 설정·GPU pool 을 같이 씀) + 그 목록 밖 행은 _rows 직접 → make_table.sh\n")
    return h + (f'set -o pipefail\nM="${{MODEL:-wan22}}"; D="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd -P)"; rc=0\n'
                f'case "${{M}}" in\n' + "\n".join(lines) + f'\n  *) echo "[{area}/run_all] MODEL=${{M}} 는 없음" >&2; exit 2;;\nesac\n'
                f'if [[ -n "${{ONLY_}}" ]]; then ONLY="${{ONLY_}}" ALL_SKIP_TABLE=1 bash "${{D}}/../../_all/all_methods_${{M}}.sh" || {{ r=$?; [[ ${{r}} == 130 ]] && exit 130; rc=1; }}; fi\n'
                f'for x in ${{DIRECT_}}; do bash "${{D}}/../../_rows/${{x}}_${{M}}.sh" || {{ r=$?; [[ ${{r}} == 130 ]] && exit 130; rc=1; }}; done\n'
                f'MODEL="${{M}}" bash "${{D}}/make_table.sh" || rc=1\n'
                f'(( rc == 0 )) && echo "[Done] phy_aware/{area}/run_all (${{M}})" || echo "[phy_aware/{area}/run_all] 일부 실패 (같은 명령으로 다시)"\nexit "${{rc}}"\n')


def plan(root):
    out = []
    for mode in ("online", "offline"):
        if not os.path.isdir(os.path.join(root, "shells", mode, "exp_main", "_rows")):
            continue
        for area in AREAS:
            rows = area_rows(root, mode, area)
            for g, name, code, desc, ms in rows:
                out.append((f"shells/{mode}/exp_main/phy_aware/{area}/{g}/{name}.sh", method_shell(mode, area, g, name, code, desc, ms)))
            out.append((f"shells/{mode}/exp_main/phy_aware/{area}/make_table.sh", table_shell(mode, area, rows)))
            out.append((f"shells/{mode}/exp_main/phy_aware/{area}/run_all.sh", runall_shell(mode, area, rows)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    todo, same, hand = [], 0, []
    for p, t in plan(root):
        t = t + SHA_TAG + hashlib.sha256(t.encode()).hexdigest() + "\n"
        f = os.path.join(root, p)
        if os.path.exists(f):
            old = open(f, encoding="utf-8").read()
            if old == t:
                same += 1; continue
            body, _, tag = old.rpartition(SHA_TAG)
            if not tag.strip() or hashlib.sha256(body.encode()).hexdigest() != tag.strip():
                hand.append(p); continue
        todo.append((p, t))
    print(f"[phy_aware] 새로 쓸 {len(todo)} · 같음 {same} · 손으로 고친 것 (건드리지 않음) {len(hand)}")
    for p in hand:
        print("  손으로 고친 것:", p)
    if not a.apply:
        print("[phy_aware] 계획만 (--apply 로 실제)"); return 0
    from utils_local.check import rename_shells_261120 as RN
    b = [] if os.environ.get("RENAME_SIM") == "1" else RN.busy(root)
    if b:
        print("[phy_aware] 거부: 돌고 있는 실행이 있음", *b, sep="\n  ", file=sys.stderr); return 3
    for p, t in todo:
        f = os.path.join(root, p); os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(t)
        os.chmod(f + ".tmp", 0o755); os.replace(f + ".tmp", f)
    print(f"[phy_aware] 끝: {len(todo)} 개"); return 0


if __name__ == "__main__":
    sys.exit(main())
