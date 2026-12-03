"""벤치마크 protocol 점검기: 벤치마크마다 자기 공식 prompt 로 영상을 따로 생성해 그 평가기로만 채점하는지 본다.

입력: shell 을 DRY_RUN=1 로 돌린 log (명령 줄은 `+ ` 로 시작).  출력: 위반 (파일:줄 + 이유), 있으면 exit 1.
  python -m utils_local.check.check_bench_protocol --root ROOT --logs "라벨=log 경로" ...   (라벨 = shell 경로, offline/online 은 라벨의 /offline/ 로 판단)
벤치마크는 2026-11-19 workdir 자리에서 읽음: results/<prompt_name>, record/<prompt_name>/<N>, eval/physical_aware/<bench>/<N>
(prompt_name = videophy · videophy2 · phygenbench). 평가 명령의 --setting 접두: videophy = vp10_·vp344_·vp10first1_·vpfirst<N>_ / videophy2 = vp2_<N>_ / phygenbench = pgb<N>_
어느 벤치마크인지 못 정하는 생성·평가 명령은 통과시키지 않고 위반으로 적음. 점검할 명령이 하나도 없으면 실패 (빈 검사로 통과하지 않음).
"""
import argparse
import os
import re
import shlex
import sys

from utils_local.common import wd_layout as W

OFFLINE_N = {"videophy": 344, "videophy2": 590, "phygenbench": 160}
ASSET_DIR = {"videophy2": "videophy2", "phygenbench": "phygenbench"}
GEN_MODS = ("jepa_reward.gen", "physbench.vrepa_gen", "physical_aware.physvid_gen", "physical_aware.vjs_guidance_gen")
SET_RE = [("videophy2", re.compile(r"^vp2_(\d+)_")), ("phygenbench", re.compile(r"^pgb(\d+)_")),
          ("videophy", re.compile(r"^vp(?:first(\d+)|(\d+)first\d+|(\d+))_"))]
GEN_OUT = ("--out", "--record_dir", "--out_videos", "--results")
EVAL_PATHS = ("--videos", "--captions", "--eval_dir", "--record_dir")
N_RE = re.compile(r"^(first)?\d+$")


def classify(setting):
    """setting 폴더 이름 -> (벤치마크, 이름 안의 숫자 N 또는 None). 모르는 접두면 (None, None)."""
    for bench, rx in SET_RE:
        m = rx.match(setting)
        if m:
            n = next((g for g in m.groups() if g), None)
            return bench, int(n) if (n and bench != "videophy") else None
    return None, None


def key_of(path):
    """workdir 경로 -> (벤치마크, N 또는 None). results/<p>, record/<p>/<N>, eval/physical_aware/<p>/<N> 이 아니면 None."""
    q = [x for x in re.split(r"[/\\]", path) if x]
    for i in range(len(q) - 1, -1, -1):
        rest = q[i + 1:]
        if q[i] == "eval" and rest[:1] == ["physical_aware"]:
            rest = rest[1:]
        elif q[i] not in ("results", "record"):
            continue
        if rest and rest[0] in OFFLINE_N:
            return rest[0], rest[1] if q[i] != "results" and len(rest) > 1 and N_RE.match(rest[1]) else None
    return None


def keys_of(opts, names):
    """옵션 값들의 벤치마크 자리 목록."""
    return [k for n in names for k in (key_of(v) for v in opts.get(n, [])) if k]


def merged(keys):
    """같은 벤치마크·같은 N 을 가리키면 (벤치마크, N), 아니면 None."""
    names, ns = {k[0] for k in keys}, {k[1] for k in keys if k[1] is not None}
    return (names.pop(), ns.pop() if ns else None) if len(names) == 1 and len(ns) <= 1 else None


def parse(line):
    """`+ ... python -m MOD args` 줄 -> (모듈, 하위명령, {옵션: [값들]}) 또는 None."""
    if not line.startswith("+ "):
        return None
    try:
        tk = shlex.split(line[2:])
    except ValueError:
        return None
    if "-m" not in tk:
        return None
    i = tk.index("-m")
    if i + 1 >= len(tk):
        return None
    mod, rest = tk[i + 1], tk[i + 2:]
    sub = rest[0] if rest and not rest[0].startswith("--") else None
    opts, cur = {}, None
    for t in rest:
        if t.startswith("--"):
            cur = t
            opts.setdefault(cur, [])
        elif cur:
            opts[cur].append(t)
    return mod, sub, opts


def first(opts, k):
    v = opts.get(k)
    return v[0] if v else None


def prompt_ok(bench, key, prompts):
    """gen 의 --prompts 가 그 벤치마크의 prompt 인가. 틀리면 이유."""
    p = prompts.replace("\\", "/"); where = f"{key[0]}/{key[1]}"
    if bench == "videophy":
        if "videophy2" in p or "phygenbench" in p or p.endswith("/prompts.csv"):
            return f"VideoPhy {where} 영상인데 --prompts 가 다른 벤치마크 prompt ({prompts})"
        if not re.search(r"videophy|prompts_vp10", p):
            return f"VideoPhy {where} 의 --prompts 가 VideoPhy prompt 로 안 보임 ({prompts})"
        return None
    n = re.escape(key[1]) if key[1] else r"[^/]+"
    if not re.search(rf"/record/{re.escape(bench)}/{n}/prompts\.csv$", "/" + p.lstrip("/")):
        return f"{bench} {where} 영상인데 --prompts 가 record/{bench}/<N>/prompts.csv 가 아님 ({prompts})"
    return None


def check_log(label, path, root, offline=None, stats=None):
    """log 한 개 점검 -> [(위반 위치, 이유)]. stats 를 주면 본 명령 수 (gen, eval) 를 더함."""
    off = ("/offline/" in label.replace("\\", "/")) if offline is None else offline
    out, gens, plans, evals = [], [], {}, []
    for no, line in enumerate(open(path, errors="replace").read().splitlines(), 1):
        r = parse(line)
        if not r:
            continue
        mod, sub, o = r
        loc = f"{label}:{no}"
        if mod.endswith("bench_plan") and sub == "prompts":
            k = key_of(first(o, "--out") or "")
            if k:
                plans.setdefault(k, []).append((loc, o))        # method 마다 같은 자리의 plan 이 여럿: 모두 검사
            else:
                out.append((loc, f"bench_plan prompts 의 --out 이 record/<prompt_name>/<N> 이 아님 ({first(o, '--out')})"))
        elif mod.endswith("videophy_eval") or mod.endswith("physical_aware_eval"):
            benches = [first(o, "--bench")] if "--bench" in o else [b for v in o.get("--benches", []) for b in v.split(",")]
            evals.append((loc, [b for b in benches if b], o))
        elif any(mod.endswith(g) for g in GEN_MODS) and sub != "finish" and sub != "prompts" and "--prompts" in o:
            gens.append((loc, mod, o))
    if stats is not None:
        stats["gen"] = stats.get("gen", 0) + len(gens); stats["eval"] = stats.get("eval", 0) + len(evals)
    gen_set = {}
    for loc, mod, o in gens:
        ks = keys_of(o, GEN_OUT) or keys_of(o, ["--prompts"])
        k = merged(ks)
        if k is None:
            out.append((loc, f"생성 명령의 벤치마크를 하나로 못 정함 ({sorted(set(ks), key=str) or '없음'}): 출력은 results/<prompt_name>·record/<prompt_name>/<N> 이어야 함"))
            continue
        gen_set.setdefault(k, []).append((loc, o))
    for loc, benches, o in evals:
        ks = keys_of(o, EVAL_PATHS)
        s = first(o, "--setting")
        if s:
            ks.append((classify(s)[0] or f"접두 불명 {s}", W.prompt_n(s) if N_RE.match(W.prompt_n(s)) else None))
        k = merged(ks)
        if k is None:
            out.append((loc, f"평가 명령의 setting 을 하나로 못 정함 ({sorted(set(ks), key=str) or '없음'})"))
            continue
        for b in benches:
            if k[0] != b:
                out.append((loc, f"{b} 평가기로 {k[0]}/{k[1]} 영상을 채점함: 영상 자리가 벤치마크와 안 맞음"))
        if len(benches) == 1 and benches[0] != k[0]:
            continue
        for gk, glist in gen_set.items():
            if gk[0] == k[0] and (k[1] is None or gk[1] is None or gk[1] == k[1]):
                for gloc, go in glist:
                    for b in benches:
                        bad = prompt_ok(b, gk, first(go, "--prompts") or "")
                        if bad:
                            out.append((gloc, bad + f" -> {b} 평가 ({loc})"))
    for k, glist in gen_set.items():
        b, n = k
        for gloc, go in glist:                                  # 평가 명령이 없는 생성도 자기 prompt 인지 봄
            bad = prompt_ok(b, k, first(go, "--prompts") or "")
            if bad:
                out.append((gloc, bad))
        if b in ASSET_DIR and any(re.search(r"/prompts\.csv$", first(go, "--prompts") or "") for _, go in glist) and k not in plans:
            out.append((glist[0][0], f"{b}/{n} 의 prompts.csv 를 만든 bench_plan prompts 가 log 에 없음"))
        if off and b == "videophy" and n != str(OFFLINE_N["videophy"]):
            out.append((glist[0][0], f"offline 인데 VideoPhy {n} (prompt {OFFLINE_N['videophy']} 개여야 함: vp344_)"))
        if off and b == "videophy":
            for gloc, go in glist:
                pf = first(go, "--prompts") or ""
                f = pf if os.path.isabs(pf) else os.path.join(root, pf)
                if os.path.isfile(f):
                    cnt = sum(1 for x in open(f, errors="replace") if x.strip())
                    if cnt != OFFLINE_N["videophy"]:
                        out.append((gloc, f"offline VideoPhy prompt {cnt} 개 (기대 {OFFLINE_N['videophy']}): {pf}"))
    for k, plist in plans.items():
        b, n = k
        if b not in ASSET_DIR:
            continue
        for loc, o in plist:
            a = (first(o, "--asset") or "").replace("\\", "/")
            if f"examples/assets/physical_aware/{ASSET_DIR[b]}/" not in a:
                out.append((loc, f"{b}/{n} 의 --asset 이 examples/assets/physical_aware/{ASSET_DIR[b]}/ 가 아님 ({a})"))
            nn = first(o, "--n")
            if nn and n is not None and nn != n:
                out.append((loc, f"폴더 {b}/{n} 의 N={n} 과 --n {nn} 이 다름"))
            if off and (nn is None or int(nn) != OFFLINE_N[b]):
                out.append((loc, f"offline {b} prompt 수 {nn} (기대 {OFFLINE_N[b]})"))
    return sorted(set(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--logs", nargs="+", required=True, help="라벨=경로 (= 없으면 경로가 라벨)")
    a = ap.parse_args(argv)
    bad, stats = [], {}
    for item in a.logs:
        label, _, path = item.partition("=") if "=" in item else (item, "", item)
        bad += check_log(label, path, a.root, stats=stats)
    for loc, why in bad:
        print(f"[bench_protocol] 위반 {loc}: {why}")
    n_cmd = stats.get("gen", 0) + stats.get("eval", 0)
    print(f"[bench_protocol] log {len(a.logs)} 개, 생성 {stats.get('gen', 0)} · 평가 {stats.get('eval', 0)} 명령, 위반 {len(bad)} 건")
    if not n_cmd:
        print("[bench_protocol] 점검할 생성·평가 명령이 하나도 없음 (log 를 확인)")
    return 1 if bad or not n_cmd else 0


if __name__ == "__main__":
    sys.exit(main())
