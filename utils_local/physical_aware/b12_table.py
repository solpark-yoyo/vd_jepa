"""B12 arm 표 (CPU): b9_table (B2c 와 같은 계산·판정 정의) 를 B12 폴더에 그대로 돌리고 이름만 B12_* 로.

  python -m utils_local.physical_aware.b12_table --cond_dir workdir/_analysis/physical_aware/B12 --arms baseline,base,videorepa,vjs_dpo \
      [--arm_dir <arm>=<B12>/arms/<arm> … --setting <eval setting>] --metrics_name <pgml_…/metrics.jsonl> [--jepa_sign 1] [--min_pairs 6]
  --arm_dir·--setting (2026-11-19 workdir 규칙, B12.sh): arm 마다 method 폴더 꼴 (results/<prompt_name>, record/<prompt_name>/<N>, eval/physical_aware/<bench>/<N>)
    를 b9_table --arm_dir 로 읽음. 없으면 옛 꼴 <cond_dir>/{record,eval}/<arm>.
판정 arm = vjs_dpo (− base): b9_table.verdict 그대로 (PC 원점수 짝 차이 평균 > 0·오른 짝 > 내린 짝·부호 p<0.05, SA 짝 차이 평균 ≥ 0,
  u_mag 보정 PC 효과 > 0; PC·SA 공통 짝 < min_pairs 또는 보정 식별 불가 → 판단 불가). 기준 arm = base, baseline, videorepa
  (vjs_dpo − videorepa 짝 비교도 표에 남김; 판정에는 쓰지 않음).
쓰는 것 (<cond_dir>/eval/): B12_table.{csv,json,png}, B12_pairs.csv (b9_table 의 B9_* 를 tmp 폴더에서 만든 뒤 rename)."""
import argparse
import json
import os
import shutil

from utils_local.physical_aware import b9_table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond_dir", required=True); ap.add_argument("--arms", required=True)
    ap.add_argument("--refs", default="base,baseline,videorepa"); ap.add_argument("--metrics_name", default="metrics.jsonl")
    ap.add_argument("--jepa_sign", type=float, default=1.0); ap.add_argument("--min_pairs", type=int, default=6)
    ap.add_argument("--proxy_arm", default="vjs_dpo")
    ap.add_argument("--verdict_ref", default="base", help="판정 기준 arm (머리말대로 vjs_dpo − base)"); ap.add_argument("--verdict_arms", default="vjs_dpo")
    ap.add_argument("--arm_dir", action="append", default=[], help="<arm>=<arm 폴더> (새 workdir 규칙; --setting 과 같이)")
    ap.add_argument("--setting", default="", help="평가 설정 이름 (--arm_dir 와 같이)")
    a = ap.parse_args(argv)
    if bool(a.arm_dir) != bool(a.setting):
        raise SystemExit("[b12_table] --arm_dir 와 --setting 은 같이")
    ev = os.path.join(a.cond_dir, "eval"); tmp = os.path.join(ev, ".b12_table.tmp")
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    arms = a.arms.split(",")
    refs = ",".join(r for r in a.refs.split(",") if r in arms)
    src = ([x for d in a.arm_dir for x in ("--arm_dir", d)] + ["--setting", a.setting]) if a.arm_dir else ["--cond_dir", a.cond_dir]
    rc = b9_table.main(src + ["--arms", a.arms, "--refs", refs, "--out_dir", tmp, "--verdict_ref", a.verdict_ref, "--verdict_arms", a.verdict_arms, "--metrics_name", a.metrics_name,
                        "--jepa_sign", str(a.jepa_sign), "--proxy_arm", a.proxy_arm, "--min_pairs", str(a.min_pairs)])
    if rc not in (0, None):
        return rc
    for ext in ("table.csv", "table.json", "table.png", "pairs.csv"):
        s, d = os.path.join(tmp, f"B9_{ext}"), os.path.join(ev, f"B12_{ext}")
        if os.path.exists(s):
            os.replace(s, d)
        elif os.path.exists(d):                  # 이번에 못 만든 것 (예: 그림) 은 옛 것을 남기지 않음 (Codex r1)
            os.remove(d); print(f"[b12_table] {ext} 를 이번에 만들지 못해 옛 파일을 지움", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    r = json.load(open(os.path.join(ev, "B12_table.json")))
    print(f"[b12_table] 판정 {r['verdict']['verdict']}: {r['verdict'].get('reason')} → {ev}/B12_table.*", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
